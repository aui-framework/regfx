// HDR output: what the canvas puts on surfaces of an HDR display and on SDR ones it fits HDR
// pictures into.
//
//   gain       scRGB (linear half float, 1.0 = 80 nits): SDR white lands at sdr_white_nits / 80
//   pq         HDR10's curve on the output: SDR white lands at PQ(sdr_white_nits)
//   headroom   a float picture brighter than the output's headroom is tone mapped into it, on an
//              SDR surface and on an scRGB one, by SurfaceProps::hdr_headroom and by
//              Canvas::limitHeadroom, hue kept; a picture known to fit, and SDR pictures, are
//              drawn as they are; without a headroom nothing changes
//
// The tone mapped pixels are checked against regfx::ToneMapHeadroom, the CPU form of the curve.
// Runs on OpenGL 3.3 and OpenGL ES 3.0 contexts made with EGL, no window. Exits 0 with a SKIP
// line where EGL gives none.

#include <EGL/egl.h>
#include <EGL/eglext.h>

#include <regfx/backend_gl.hpp>
#include <regfx/canvas.hpp>
#include <regfx/color_space.hpp>
#include <regfx/context.hpp>
#include <regfx/effects.hpp>
#include <regfx/image.hpp>

#include <algorithm>
#include <array>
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
  if (it == cache.end()) it = cache.emplace(key, loadFile(std::filesystem::path(REGFX_PREBUILT_DIR) / key)).first;
  if (buffer) std::memcpy(buffer, it->second.data(), it->second.size());
  return it->second.size();
}

int g_errors = 0;

void errorCallback(void*, std::string_view s) {
  std::printf("  (reported) %.*s\n", static_cast<int>(s.size()), s.data());
  g_errors++;
}

constexpr uint32_t W = 32, H = 32;

using GenFramebuffers = void (*)(GLsizei, GLuint*);
using BindFramebuffer = void (*)(GLenum, GLuint);
using FramebufferTexture2D = void (*)(GLenum, GLenum, GLenum, GLuint, GLint);
using ReadPixels = void (*)(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void*);
using DeleteFramebuffers = void (*)(GLsizei, const GLuint*);

/// The pixel at the middle of the surface, as floats: 0..1 for a unorm surface, as stored for a
/// float one. The middle is the same pixel either way up.
auto readCenter(GLDevice& device, const Arc<Texture>& surface) -> std::array<float, 4> {
  const auto gen = reinterpret_cast<GenFramebuffers>(eglGetProcAddress("glGenFramebuffers"));
  const auto bind = reinterpret_cast<BindFramebuffer>(eglGetProcAddress("glBindFramebuffer"));
  const auto attach = reinterpret_cast<FramebufferTexture2D>(eglGetProcAddress("glFramebufferTexture2D"));
  const auto read = reinterpret_cast<ReadPixels>(eglGetProcAddress("glReadPixels"));
  const auto del = reinterpret_cast<DeleteFramebuffers>(eglGetProcAddress("glDeleteFramebuffers"));
  GLuint fbo = 0;
  gen(1, &fbo);
  bind(GL_FRAMEBUFFER, fbo);
  attach(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, device.getNativeHandle(surface.get()), 0);
  std::array<float, 4> out {};
  if (surface->getDesc().pixel_format == PixelFormat::R16G16B16A16Float) {
    read(W / 2, H / 2, 1, 1, GL_RGBA, GL_FLOAT, out.data());
  } else {
    std::array<uint8_t, 4> bytes {};
    read(W / 2, H / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, bytes.data());
    for (size_t i = 0; i < 4; i++) out[i] = static_cast<float>(bytes[i]) / 255.0f;
  }
  bind(GL_FRAMEBUFFER, 0);
  del(1, &fbo);
  return out;
}

template<class DRAW>
auto render(GLDevice& device, Context& context, const Arc<Texture>& surface, const SurfaceProps& props, DRAW&& draw)
    -> std::array<float, 4> {
  Canvas canvas;
  canvas.setContext(&context);
  canvas.setSurface(surface, props);
  canvas.clearColor(Color {0, 0, 0, 1});
  draw(canvas);
  auto cmd = device.createCommandBuffer();
  auto fence = device.createFence();
  cmd->begin();
  canvas.encodeCommands(cmd.get());
  cmd->end();
  device.getGraphicsQueue()->submit(cmd.get(), fence.get());
  device.getGraphicsQueue()->waitIdle();
  canvas.reset();
  context.resetTransientsBuffers();
  context.processEvents();
  return readCenter(device, surface);
}

auto makeSurface(GLDevice& device, PixelFormat format) -> Arc<Texture> {
  TextureDesc desc;
  desc.size = {W, H};
  desc.pixel_format = format;
  desc.usage = RG_TEXTURE_USAGE_SHADER_READ | RG_TEXTURE_USAGE_RENDER_TARGET;
  return device.createTexture(desc);
}

auto toHalf(float f) -> uint16_t {
  uint32_t x = 0;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int32_t exponent = static_cast<int32_t>((x >> 23) & 0xffu) - 127 + 15;
  const uint32_t mantissa = x & 0x7fffffu;
  if (exponent <= 0) return static_cast<uint16_t>(sign);
  if (exponent >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13));
}

/// A picture of one colour, linear light with 1.0 at SDR white, in half floats.
auto floatPicture(float r, float g, float b, bool mipmaps = false) -> Arc<Image> {
  std::vector<uint16_t> pixels(4 * 4 * 4);
  for (size_t i = 0; i < pixels.size(); i += 4) {
    pixels[i + 0] = toHalf(r);
    pixels[i + 1] = toHalf(g);
    pixels[i + 2] = toHalf(b);
    pixels[i + 3] = toHalf(1.0f);
  }
  const ImageInfo info = ImageInfo::Make(4, 4, ColorType::RGBA_F16, AlphaType::Premul, ColorSpace::SRGBLinear());
  ImageOptions options;
  options.mipmaps = mipmaps;
  return Image::MakeRaster(info, pixels.data(), 0, options);
}

auto srgbPicture(uint8_t r, uint8_t g, uint8_t b) -> Arc<Image> {
  std::vector<uint8_t> pixels(4 * 4 * 4);
  for (size_t i = 0; i < pixels.size(); i += 4) {
    pixels[i + 0] = r;
    pixels[i + 1] = g;
    pixels[i + 2] = b;
    pixels[i + 3] = 255;
  }
  return Image::MakeRaster(ImageInfo::Make(4, 4, ColorType::RGBA8888, AlphaType::Premul), pixels.data());
}

void drawPicture(Canvas& c, const Arc<Image>& image, SamplingOptions sampling = SamplingOptions::Nearest(),
                 Rect dst = Rect {0, 0, W, H}) {
  c.drawImageRect(image, Rect {0, 0, 4, 4}, dst, sampling);
}

/// What the curve makes of linear `rgb`, encoded as sRGB (`srgb`) or times `gain` (scRGB).
auto expected(std::array<float, 3> rgb, float content, float target, bool srgb, float gain) -> std::array<float, 3> {
  ToneMapHeadroom(rgb.data(), content, target);
  const TransferFunction tf = TransferFunction::SRGB();
  for (float& v : rgb) v = srgb ? tf.fromLinear(std::min(v, 1.0f)) : v * gain;
  return rgb;
}

#define CHECK_RGB(scene, got, want, eps)                                                                              \
  do {                                                                                                                \
    const auto g_ = (got);                                                                                            \
    const auto w_ = (want);                                                                                           \
    const bool ok_ = std::abs(g_[0] - w_[0]) <= (eps) && std::abs(g_[1] - w_[1]) <= (eps) && std::abs(g_[2] - w_[2]) <= (eps); \
    CHECK_MSG(ok_, "%s: %.4f,%.4f,%.4f, expected %.4f,%.4f,%.4f", scene, g_[0], g_[1], g_[2], w_[0], w_[1], w_[2]);    \
  } while (0)

void runScenes(GLDevice& device, Context& context) {
  const Arc<Texture> sdr = makeSurface(device, PixelFormat::R8G8B8A8Unorm);
  const Arc<Texture> f16 = makeSurface(device, PixelFormat::R16G16B16A16Float);
  CHECK(sdr != nullptr && f16 != nullptr);
  if (!sdr || !f16) return;
  constexpr float BYTE = 2.5f / 255.0f;
  const Arc<Image> bright = floatPicture(4.0f, 2.0f, 1.0f);

  {
    // Without a headroom the picture reaches the surface as it is: the unorm surface clips it.
    const auto got = render(device, context, sdr, SurfaceProps {}, [&](Canvas& c) { drawPicture(c, bright); });
    CHECK_RGB("sdr, no headroom", got, (std::array<float, 3> {1.0f, 1.0f, 1.0f}), BYTE);
  }
  {
    SurfaceProps props;
    props.hdr_headroom = 1.0f;
    const auto got = render(device, context, sdr, props, [&](Canvas& c) { drawPicture(c, bright); });
    const auto want = expected({4.0f, 2.0f, 1.0f}, 0.0f, 1.0f, true, 1.0f);
    CHECK_RGB("sdr, headroom 1", got, want, BYTE);
    // Hue kept: red stays above green above blue, nothing clipped to white.
    CHECK(got[0] > got[1] && got[1] > got[2] && got[0] < 1.0f);
  }
  {
    // The same from the state, on a surface with no limit of its own, and only until restore().
    const auto got = render(device, context, sdr, SurfaceProps {}, [&](Canvas& c) {
      c.save();
      c.limitHeadroom(1.0f);
      CHECK_NEAR(c.getHeadroomLimit(), 1.0f, 0.0);
      c.limitHeadroom(3.0f); // only ever narrows
      CHECK_NEAR(c.getHeadroomLimit(), 1.0f, 0.0);
      drawPicture(c, bright);
      c.restore();
      CHECK_NEAR(c.getHeadroomLimit(), 0.0f, 0.0);
    });
    CHECK_RGB("sdr, limitHeadroom 1", got, expected({4.0f, 2.0f, 1.0f}, 0.0f, 1.0f, true, 1.0f), BYTE);
  }
  {
    // A picture that says how bright it goes is fitted from there: 4 lands on 1 exactly.
    SurfaceProps props;
    props.hdr_headroom = 1.0f;
    const auto got = render(device, context, sdr, props, [&](Canvas& c) { drawPicture(c, bright->withHeadroom(4.0f)); });
    CHECK_RGB("sdr, picture of known headroom", got, expected({4.0f, 2.0f, 1.0f}, 4.0f, 1.0f, true, 1.0f), BYTE);
    CHECK_NEAR(got[0], 1.0f, BYTE);
  }
  {
    // SDR pictures are what the headroom is measured from: nothing of them changes.
    SurfaceProps props;
    props.hdr_headroom = 1.0f;
    const auto got = render(device, context, sdr, props, [&](Canvas& c) { drawPicture(c, srgbPicture(250, 128, 10)); });
    CHECK_RGB("sdr picture under headroom 1", got, (std::array<float, 3> {250 / 255.0f, 128 / 255.0f, 10 / 255.0f}), 0.5f / 255.0f);
  }

  // scRGB: linear half float with 1.0 at 80 nits, SDR white at 203.
  constexpr float GAIN = 203.0f / 80.0f;
  SurfaceProps scrgb;
  scrgb.color_space = ColorSpace::SRGBLinear();
  scrgb.sdr_white_nits = 203.0f;
  {
    const auto got = render(device, context, f16, scrgb, [&](Canvas& c) {
      Paint white;
      white.color = Color {1, 1, 1, 1};
      c.drawRect(white, Rect {0, 0, W, H});
    });
    CHECK_RGB("scrgb gain", got, (std::array<float, 3> {GAIN, GAIN, GAIN}), 0.01f);
  }
  {
    SurfaceProps props = scrgb;
    props.hdr_headroom = 2.0f;
    const auto got = render(device, context, f16, props, [&](Canvas& c) { drawPicture(c, bright); });
    CHECK_RGB("scrgb, headroom 2", got, expected({4.0f, 2.0f, 1.0f}, 0.0f, 2.0f, false, GAIN), 0.02f);
  }
  {
    // Within the headroom, and known to be: as it is, times the gain.
    SurfaceProps props = scrgb;
    props.hdr_headroom = 2.0f;
    const auto got = render(device, context, f16, props, [&](Canvas& c) {
      drawPicture(c, floatPicture(1.5f, 1.0f, 0.5f)->withHeadroom(1.5f));
    });
    CHECK_RGB("scrgb, picture that fits", got, (std::array<float, 3> {1.5f * GAIN, GAIN, 0.5f * GAIN}), 0.02f);
  }
  {
    // The cubic filter and the reducing one keep a float picture's light above SDR white: their
    // overshoot clamp is the texture's range, not 1. Up and down, a flat picture stays flat.
    SurfaceProps props = scrgb;
    const Arc<Image> flat = floatPicture(1.5f, 1.0f, 0.5f, true);
    const std::array<float, 3> want {1.5f * GAIN, GAIN, 0.5f * GAIN};
    CHECK_RGB("scrgb, cubic", render(device, context, f16, props, [&](Canvas& c) { drawPicture(c, flat, SamplingOptions::Cubic()); }),
              want, 0.02f);
    const Arc<Image> large = floatPicture(1.5f, 1.0f, 0.5f, true);
    CHECK_RGB("scrgb, reduced", render(device, context, f16, props, [&](Canvas& c) {
      c.drawImageRect(large, Rect {0, 0, 4, 4}, Rect {W / 2 - 1, H / 2 - 1, W / 2 + 1, H / 2 + 1}, SamplingOptions::Mipmap());
    }), want, 0.02f);
  }
  {
    // A part of the interface held at SDR on an HDR output.
    SurfaceProps props = scrgb;
    props.hdr_headroom = 4.0f;
    const auto got = render(device, context, f16, props, [&](Canvas& c) {
      c.save();
      c.limitHeadroom(1.0f);
      drawPicture(c, bright);
      c.restore();
    });
    CHECK_RGB("scrgb, held at SDR", got, expected({4.0f, 2.0f, 1.0f}, 0.0f, 1.0f, false, GAIN), 0.02f);
  }
  {
    // HDR10's curve, encoded into a float surface so that the signal can be read as it is.
    SurfaceProps props;
    props.color_space = ColorSpace::Rec2020PQ();
    props.sdr_white_nits = 203.0f;
    const auto got = render(device, context, f16, props, [&](Canvas& c) {
      Paint white;
      white.color = Color {1, 1, 1, 1};
      c.drawRect(white, Rect {0, 0, W, H});
    });
    // PQ(203 nits) = 0.5807 (BT.2408).
    CHECK_RGB("pq reference white", got, (std::array<float, 3> {0.5807f, 0.5807f, 0.5807f}), 0.003f);
  }
}

void runContext(GLDevice& device) {
  std::unique_ptr<Context> context(Context::Create(&device));
  CHECK(context != nullptr);
  if (!context || !context->createObjects({nullptr, shaderLoader}, {nullptr, errorCallback})) {
    CHECK_MSG(false, "createObjects failed (shaders in %s?)", REGFX_PREBUILT_DIR);
    return;
  }
  runScenes(device, *context);
  CHECK_MSG(g_errors == 0, "the scenes reported %d errors", g_errors);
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
    if (device) {
      std::printf("%s\n", name);
      runContext(*device);
      ran = true;
    }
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
    std::printf("SKIP: EGL gives no OpenGL context\n");
    return 0;
  }
  return regfx_test::finish();
}
