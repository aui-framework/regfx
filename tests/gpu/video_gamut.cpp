// The gamut mapping of the video renderer (shaders/video/video_output.frag.hlsl): linear
// BT.2020 patches rendered to an sRGB target, one patch per pixel, and read back.
//
//   in gamut     Relative leaves every BT.709 colour alone; Perceptual leaves alone the neutral
//                ones, those of low chroma, and those with a channel at the target peak (which
//                only the peak limits: there is nothing to compress them from)
//   near blue    a blue just outside BT.709 keeps its blue: the constant hue line runs almost
//                tangent to the gamut there
//   ramps        neighbouring colours map to neighbouring colours, across the hue of the blue
//                primary and across the edge of the LMS cone (colours of negative luminance,
//                as a scaler's undershoot makes them, are black)
//   tone curve   a 1000 nit source on the SDR target: neutral colours do not depend on
//                ColorMapParams::highlight_saturation; at 1 a bright red stays red, at 0 it
//                fades towards white and a dim red comes out brighter
//
// Runs on OpenGL 3.3 and OpenGL ES 3.0 contexts made with EGL, no window. Exits 0 with a SKIP
// line where EGL gives none.

#include <EGL/egl.h>
#include <EGL/eglext.h>

#include <regfx/backend_gl.hpp>
#include <regfx/context.hpp>
#include <regfx/video.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "../support/check.hpp"

using namespace regfx;

namespace {

auto loadFile(const std::filesystem::path& p) -> std::vector<uint8_t> {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) return {};
  std::vector<uint8_t> data(static_cast<size_t>(f.tellg()));
  f.seekg(0);
  f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
  return data;
}

auto shaderLoader(void*, std::string_view name, uint8_t* buffer) -> size_t {
  static std::unordered_map<std::string, std::vector<uint8_t>> cache;
  std::string key(name);
  auto it = cache.find(key);
  if (it == cache.end()) {
    it = cache.emplace(key, loadFile(std::filesystem::path(REGFX_PREBUILT_DIR) / key)).first;
  }
  if (buffer) std::memcpy(buffer, it->second.data(), it->second.size());
  return it->second.size();
}

int g_errors = 0;

void errorCallback(void*, std::string_view s) {
  std::printf("  (reported) %.*s\n", static_cast<int>(s.size()), s.data());
  g_errors++;
}

struct Rgb {
  double r, g, b;
};

struct Pixel {
  int r, g, b;
};

// Linear BT.709 -> linear BT.2020
auto toBt2020(Rgb c) -> Rgb {
  return {0.6274038959346989 * c.r + 0.3292830383778838 * c.g + 0.04331306568741727 * c.b,
          0.06909728935823194 * c.r + 0.9195403950754587 * c.g + 0.01136231556630917 * c.b,
          0.01639143887515022 * c.r + 0.08801330787722578 * c.g + 0.895595253247624 * c.b};
}

auto srgbCode(double linear) -> int {
  linear = std::min(std::max(linear, 0.0), 1.0);
  const double v = linear <= 0.0031308 ? linear * 12.92 : 1.055 * std::pow(linear, 1.0 / 2.4) - 0.055;
  return static_cast<int>(std::lround(v * 255.0));
}

constexpr uint32_t ROWS = 4; // every row holds the same patches

/// `patches` (linear BT.709, possibly outside of it) through the renderer: BT.2020 in, sRGB out.
/// With `source_peak_nits` the source is HDR of that peak (1.0 is still 203 nits) and is tone
/// mapped, with the given ColorMapParams::highlight_saturation.
auto render(GLDevice& device, Context& context, video::Renderer& renderer, const std::vector<Rgb>& patches, video::GamutMapping mapping,
            std::vector<Pixel>& out, float source_peak_nits = 0.0f, float highlight_saturation = 1.0f) -> bool {
  const uint32_t n = static_cast<uint32_t>(patches.size());
  std::vector<float> texels(size_t(n) * ROWS * 4);
  for (uint32_t y = 0; y < ROWS; y++) {
    for (uint32_t x = 0; x < n; x++) {
      const Rgb c = toBt2020(patches[x]);
      float* p = &texels[(size_t(y) * n + x) * 4];
      p[0] = static_cast<float>(c.r);
      p[1] = static_cast<float>(c.g);
      p[2] = static_cast<float>(c.b);
      p[3] = 1.0f;
    }
  }

  TextureDesc desc;
  desc.size = {n, ROWS};
  desc.pixel_format = PixelFormat::R32G32B32A32Float;
  desc.usage = RG_TEXTURE_USAGE_SHADER_READ;
  const Arc<Texture> source = device.createTexture(desc);
  desc.pixel_format = PixelFormat::R8G8B8A8Unorm;
  desc.usage = RG_TEXTURE_USAGE_SHADER_READ | RG_TEXTURE_USAGE_RENDER_TARGET;
  const Arc<Texture> surface = device.createTexture(desc);
  BufferDesc buffer_desc;
  buffer_desc.size = texels.size() * sizeof(float);
  buffer_desc.usage = RG_BUFFER_USAGE_TRANSFER_SRC;
  const Arc<Buffer> buffer = device.createBuffer(buffer_desc);
  if (!source || !surface || !buffer) return false;
  buffer->copyHostBuffer(0, ByteView(reinterpret_cast<const uint8_t*>(texels.data()), buffer_desc.size));

  video::Frame frame;
  video::layout::packedRGBA(frame, source, false);
  frame.color = {video::Primaries::BT2020, video::Transfer::Linear};
  frame.color.hdr.max_luma = source_peak_nits;

  video::Target target;
  target.texture = surface;
  target.color = video::ColorSpace::SRGB();

  video::RenderParams params;
  params.dithering = false;
  params.color_map.gamut_mapping = mapping;
  params.color_map.highlight_saturation = highlight_saturation;
  params.color_map.peak_detect.enabled = false; // the curve of the metadata, the same every frame

  auto cmd = device.createCommandBuffer();
  cmd->begin();
  BlitPassEncoder* blit = cmd->beginBlitPass();
  blit->copyBufferToTexture(BufferView {buffer, Range {0, buffer_desc.size}}, source, 0, 0, {n, ROWS});
  cmd->endBlitPass(blit);
  const bool rendered = renderer.render(cmd.get(), frame, target, params);
  cmd->end();
  device.getGraphicsQueue()->submit(cmd.get());
  device.getGraphicsQueue()->waitIdle();
  context.resetTransientsBuffers();
  context.processEvents();
  if (!rendered) return false;

  using GenFramebuffers = void (*)(GLsizei, GLuint*);
  using BindFramebuffer = void (*)(GLenum, GLuint);
  using FramebufferTexture2D = void (*)(GLenum, GLenum, GLenum, GLuint, GLint);
  using ReadPixels = void (*)(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void*);
  using DeleteFramebuffers = void (*)(GLsizei, const GLuint*);
  const auto gen = reinterpret_cast<GenFramebuffers>(eglGetProcAddress("glGenFramebuffers"));
  const auto bind = reinterpret_cast<BindFramebuffer>(eglGetProcAddress("glBindFramebuffer"));
  const auto attach = reinterpret_cast<FramebufferTexture2D>(eglGetProcAddress("glFramebufferTexture2D"));
  const auto read = reinterpret_cast<ReadPixels>(eglGetProcAddress("glReadPixels"));
  const auto del = reinterpret_cast<DeleteFramebuffers>(eglGetProcAddress("glDeleteFramebuffers"));
  std::vector<uint8_t> rgba(size_t(n) * ROWS * 4);
  GLuint fbo = 0;
  gen(1, &fbo);
  bind(GL_FRAMEBUFFER, fbo);
  attach(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, device.getNativeHandle(surface.get()), 0);
  read(0, 0, static_cast<GLsizei>(n), ROWS, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
  bind(GL_FRAMEBUFFER, 0);
  del(1, &fbo);

  out.resize(n);
  for (uint32_t x = 0; x < n; x++) {
    const uint8_t* p = &rgba[(size_t(1) * n + x) * 4];
    out[x] = {p[0], p[1], p[2]};
  }
  return true;
}

auto maxDelta(Pixel a, Pixel b) -> int {
  return std::max(std::max(std::abs(a.r - b.r), std::abs(a.g - b.g)), std::abs(a.b - b.b));
}

auto ramp(Rgb from, Rgb to, int steps) -> std::vector<Rgb> {
  std::vector<Rgb> out;
  for (int i = 0; i < steps; i++) {
    const double t = static_cast<double>(i) / (steps - 1);
    out.push_back({from.r + (to.r - from.r) * t, from.g + (to.g - from.g) * t, from.b + (to.b - from.b) * t});
  }
  return out;
}

/// The largest step between neighbouring patches of `patches`.
auto largestStep(const std::vector<Pixel>& pixels) -> int {
  int worst = 0;
  for (size_t i = 1; i < pixels.size(); i++) worst = std::max(worst, maxDelta(pixels[i - 1], pixels[i]));
  return worst;
}

auto modeName(video::GamutMapping m) -> const char* {
  return m == video::GamutMapping::Relative ? "relative" : "perceptual";
}

auto runScenes(GLDevice& device, Context& context, video::Renderer& renderer) -> bool {
  std::vector<Pixel> got;

  // The intermediate textures are half floats: a channel of an in-gamut colour comes back a
  // code or two off, more next to black, where sRGB is steep.
  constexpr int SAME = 3;

  // Colours with a channel at the peak, neutral ones, and ones of low chroma.
  const std::vector<Rgb> at_peak = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 0}, {0, 1, 1}, {1, 0, 1}, {1, 1, 1}, {1, 0.5, 0.25}};
  const std::vector<Rgb> mild = {{0.5, 0.4, 0.4}, {0.2, 0.2, 0.2}, {0.3, 0.6, 0.1}, {0.02, 0.02, 0.02}};
  // Inside BT.709, on its faces and edges, away from the peak.
  const std::vector<Rgb> in_gamut = {{0.5, 0, 0}, {0, 0.5, 0}, {0, 0, 0.5}, {0.25, 0.25, 0}, {0, 0.1, 0.4}, {0.7, 0, 0.2}};

  for (const video::GamutMapping mode : {video::GamutMapping::Relative, video::GamutMapping::Perceptual}) {
    const char* name = modeName(mode);
    std::vector<Rgb> patches = at_peak;
    patches.insert(patches.end(), mild.begin(), mild.end());
    if (mode == video::GamutMapping::Relative) patches.insert(patches.end(), in_gamut.begin(), in_gamut.end());
    if (!render(device, context, renderer, patches, mode, got)) return false;
    for (size_t i = 0; i < patches.size(); i++) {
      const Pixel want {srgbCode(patches[i].r), srgbCode(patches[i].g), srgbCode(patches[i].b)};
      CHECK_MSG(maxDelta(got[i], want) <= SAME, "%s: in-gamut %.2f, %.2f, %.2f came back as %d, %d, %d, expected %d, %d, %d", name, patches[i].r,
                patches[i].g, patches[i].b, got[i].r, got[i].g, got[i].b, want.r, want.g, want.b);
    }

    // 1% and 3% outside of BT.709 next to its blue primary: sRGB 0, 0, 247 and 0, 0, 242 when
    // clipped. The mapping may trade some blue for the hue, not half of it.
    if (!render(device, context, renderer, {{-0.0093, 0.0001, 0.9322}, {-0.0266, 0.0008, 0.8882}}, mode, got)) return false;
    CHECK_MSG(got[0].b >= 222 && got[0].g <= 48, "%s: a blue 1%% out of gamut came back as %d, %d, %d", name, got[0].r, got[0].g, got[0].b);
    CHECK_MSG(got[1].b >= 198 && got[1].g <= 64, "%s: a blue 3%% out of gamut came back as %d, %d, %d", name, got[1].r, got[1].g, got[1].b);

    // 64 steps across the hue of the blue primary, each a tenth of a code apart on the way in.
    if (!render(device, context, renderer, ramp({0.0019, -0.00945, 0.7568}, {0.0001, -0.00945, 0.7568}, 64), mode, got)) return false;
    CHECK_MSG(largestStep(got) <= 20, "%s: neighbouring blues are %d codes apart", name, largestStep(got));

    // Out of the LMS cone: from a dark red of positive luminance to one of negative luminance.
    if (!render(device, context, renderer, ramp({0.17, -0.02, -0.01}, {0.17, -0.09, -0.06}, 64), mode, got)) return false;
    CHECK_MSG(largestStep(got) <= 24, "%s: neighbouring colours at the edge of the LMS cone are %d codes apart", name, largestStep(got));
    CHECK_MSG(got.front().r >= 60, "%s: a red of positive luminance came back as %d, %d, %d", name, got.front().r, got.front().g, got.front().b);
    CHECK_MSG(maxDelta(got.back(), Pixel {0, 0, 0}) <= 2, "%s: a colour of negative luminance came back as %d, %d, %d", name, got.back().r,
              got.back().g, got.back().b);
  }

  // The primaries of BT.2020 are far outside: whatever they map to is a colour of BT.709 with
  // the hue's channel on top, and both modes agree on a colour that sits on the source boundary.
  const std::vector<Rgb> wide = {{1.6605, -0.1246, -0.0182}, {-0.5876, 1.1329, -0.1006}, {-0.0728, -0.0083, 1.1187}};
  std::vector<Pixel> relative;
  if (!render(device, context, renderer, wide, video::GamutMapping::Relative, relative)) return false;
  if (!render(device, context, renderer, wide, video::GamutMapping::Perceptual, got)) return false;
  for (size_t i = 0; i < wide.size(); i++) {
    const int top = i == 0 ? got[i].r : (i == 1 ? got[i].g : got[i].b);
    CHECK_MSG(top >= 200 && top >= std::max(std::max(got[i].r, got[i].g), got[i].b), "BT.2020 primary %zu came back as %d, %d, %d", i, got[i].r,
              got[i].g, got[i].b);
    CHECK_MSG(maxDelta(got[i], relative[i]) <= 6, "BT.2020 primary %zu: perceptual %d, %d, %d, relative %d, %d, %d", i, got[i].r, got[i].g,
              got[i].b, relative[i].r, relative[i].g, relative[i].b);
  }

  // The tone curve: a red and a grey at 1000 and at 50 nits (of the brightest channel).
  const auto nits = [](double r, double g, double b) { return Rgb {r / 203.0, g / 203.0, b / 203.0}; };
  const std::vector<Rgb> lights = {nits(1000, 0, 0), nits(50, 0, 0), nits(400, 400, 400), nits(50, 50, 50)};
  std::vector<Pixel> by_channel, by_intensity, by_default;
  if (!render(device, context, renderer, lights, video::GamutMapping::Perceptual, by_channel, 1000.0f, 1.0f)) return false;
  if (!render(device, context, renderer, lights, video::GamutMapping::Perceptual, by_intensity, 1000.0f, 0.0f)) return false;
  if (!render(device, context, renderer, lights, video::GamutMapping::Perceptual, by_default, 1000.0f)) return false;
  for (size_t i = 0; i < lights.size(); i++) {
    CHECK_MSG(maxDelta(by_default[i], by_channel[i]) == 0, "tone curve: patch %zu differs between the default and highlight_saturation 1", i);
  }
  for (size_t i = 2; i < lights.size(); i++) {
    CHECK_MSG(maxDelta(by_channel[i], by_intensity[i]) <= 1 && std::abs(by_channel[i].r - by_channel[i].b) <= 1,
              "tone curve: a grey came back as %d, %d, %d by channel and %d, %d, %d by intensity", by_channel[i].r, by_channel[i].g, by_channel[i].b,
              by_intensity[i].r, by_intensity[i].g, by_intensity[i].b);
  }
  CHECK_MSG(by_channel[2].r > by_channel[3].r && by_channel[2].r < 250, "tone curve: greys of 400 and 50 nits came back as %d and %d",
            by_channel[2].r, by_channel[3].r);
  CHECK_MSG(by_channel[0].r >= 250 && by_channel[0].g <= 8 && by_channel[0].b <= 8, "tone curve, by channel: a 1000 nit red came back as %d, %d, %d",
            by_channel[0].r, by_channel[0].g, by_channel[0].b);
  CHECK_MSG(by_intensity[0].r >= 250 && by_intensity[0].g >= 120 && by_intensity[0].b >= 100,
            "tone curve, by intensity: a 1000 nit red came back as %d, %d, %d", by_intensity[0].r, by_intensity[0].g, by_intensity[0].b);
  CHECK_MSG(by_intensity[1].r >= by_channel[1].r + 8, "tone curve: a 50 nit red is %d by channel and %d by intensity", by_channel[1].r,
            by_intensity[1].r);
  return true;
}

auto runContext(GLDevice& device, const char* name) -> bool {
  std::unique_ptr<Context> context(Context::Create(&device));
  CHECK(context != nullptr);
  if (!context || !context->createObjects({nullptr, shaderLoader}, {nullptr, errorCallback})) {
    CHECK_MSG(false, "createObjects failed (shaders in %s?)", REGFX_PREBUILT_DIR);
    return true;
  }
  std::unique_ptr<video::Renderer> renderer(video::Renderer::Create(context.get(), {nullptr, shaderLoader}, {nullptr, errorCallback}));
  CHECK_MSG(renderer != nullptr, "no video renderer (video_*.rgsh in %s?)", REGFX_PREBUILT_DIR);
  if (!renderer) return true;
  g_errors = 0;
  if (!runScenes(device, *context, *renderer)) {
    // The renderer needs half float render targets, which OpenGL ES 3.0 has by extension only.
    std::printf("%s: SKIP, the renderer did not draw\n", name);
    return false;
  }
  std::printf("%s\n", name);
  return true;
}

auto run(EGLDisplay display, EGLenum api, const char* name) -> bool {
  if (!eglBindAPI(api)) return false;
  const bool es = api == EGL_OPENGL_ES_API;
  const EGLint config_attribs[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, es ? EGL_OPENGL_ES3_BIT : EGL_OPENGL_BIT, EGL_RED_SIZE, 8,
                                   EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8, EGL_NONE};
  EGLConfig config = nullptr;
  EGLint count = 0;
  if (!eglChooseConfig(display, config_attribs, &config, 1, &count) || count == 0) return false;
  const EGLint es_attribs[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 0, EGL_NONE};
  const EGLint gl_attribs[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 3, EGL_CONTEXT_OPENGL_PROFILE_MASK,
                               EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE};
  EGLContext context = eglCreateContext(display, config, EGL_NO_CONTEXT, es ? es_attribs : gl_attribs);
  if (context == EGL_NO_CONTEXT) return false;
  const EGLint surface_attribs[] = {EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE};
  EGLSurface surface = eglCreatePbufferSurface(display, config, surface_attribs);
  bool ran = false;
  if (surface != EGL_NO_SURFACE && eglMakeCurrent(display, surface, surface, context)) {
    std::unique_ptr<GLDevice> device(GLDevice::Create([](const char* n) { return reinterpret_cast<void*>(eglGetProcAddress(n)); }));
    CHECK(device != nullptr);
    if (device) ran = runContext(*device, name);
    eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
  }
  if (surface != EGL_NO_SURFACE) eglDestroySurface(display, surface);
  eglDestroyContext(display, context);
  return ran;
}

} // namespace

int main() {
  EGLDisplay display = EGL_NO_DISPLAY;
  const char* client_extensions = eglQueryString(EGL_NO_DISPLAY, EGL_EXTENSIONS);
  if (client_extensions && std::strstr(client_extensions, "EGL_MESA_platform_surfaceless")) {
    display = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr);
  }
  if (display == EGL_NO_DISPLAY) display = eglGetDisplay(EGL_DEFAULT_DISPLAY);
  if (display == EGL_NO_DISPLAY || !eglInitialize(display, nullptr, nullptr)) {
    std::printf("SKIP: no EGL display\n");
    return 0;
  }
  bool ran = run(display, EGL_OPENGL_API, "gl 3.3 core");
  ran = run(display, EGL_OPENGL_ES_API, "gles 3.0") || ran;
  eglTerminate(display);
  if (!ran) {
    std::printf("SKIP: EGL gives no OpenGL context the video renderer draws on\n");
    return 0;
  }
  return regfx_test::finish();
}
