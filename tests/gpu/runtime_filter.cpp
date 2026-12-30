// ImageFilter::Runtime: filters whose fragment stage is the application's, written with
// include/regfx/shaders/filter.hlsl and compiled with rgshader (tests/gpu/shaders).
//
// Each scene draws into a layer with a runtime filter over a transparent surface, and reads
// pixels of the result back:
//   tint         a pointwise filter and its parameters
//   shift        a filter that reads away from its pixel (read_radius): the layer grows by it,
//                under a scale of the canvas
//   region       a generator (transparent_stays_transparent = false) in a region, with what is
//                outside the region kept or dropped, and in a rotated region
//   two inputs   the source and an offset copy of it
//   checks       a shader with bindings of its own is refused; parameters past the shader's
//                leave the input as it is
//
// Runs on OpenGL 3.3 and OpenGL ES 3.0 contexts made with EGL, no window. Exits 0 with a SKIP
// line where EGL gives none.

#include <EGL/egl.h>
#include <EGL/eglext.h>

#include <regfx/backend_gl.hpp>
#include <regfx/canvas.hpp>
#include <regfx/context.hpp>
#include <regfx/effects.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numbers>
#include <optional>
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

/// regfx's shaders, then those of the test.
auto shaderLoader(void*, std::string_view name, uint8_t* buffer) -> size_t {
  static std::unordered_map<std::string, std::vector<uint8_t>> cache;
  std::string key(name);
  auto it = cache.find(key);
  if (it == cache.end()) {
    std::vector<uint8_t> data = loadFile(std::filesystem::path(REGFX_PREBUILT_DIR) / key);
    if (data.empty()) data = loadFile(std::filesystem::path(REGFX_TEST_SHADER_DIR) / key);
    it = cache.emplace(key, std::move(data)).first;
  }
  if (buffer) std::memcpy(buffer, it->second.data(), it->second.size());
  return it->second.size();
}

int g_errors = 0;

void errorCallback(void*, std::string_view s) {
  std::printf("  (reported) %.*s\n", static_cast<int>(s.size()), s.data());
  g_errors++;
}

constexpr uint32_t W = 64, H = 64;

struct Pixel {
  int r, g, b, a;
};

struct Frame {
  std::vector<uint8_t> rgba; // as glReadPixels gives it
  bool bottom_up = true;

  auto at(int x, int y) const -> Pixel {
    const int row = bottom_up ? static_cast<int>(H) - 1 - y : y;
    const uint8_t* p = &rgba[(static_cast<size_t>(row) * W + static_cast<size_t>(x)) * 4];
    return {p[0], p[1], p[2], p[3]};
  }
};

bool g_bottom_up = true;

template<class DRAW>
auto render(GLDevice& device, Context& context, const Arc<Texture>& surface, DRAW&& draw) -> Frame {
  Canvas canvas;
  canvas.setContext(&context);
  canvas.setSurface(surface);
  canvas.clearColor(Color {0, 0, 0, 0});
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
  Frame frame;
  frame.rgba.resize(W * H * 4);
  frame.bottom_up = g_bottom_up;
  GLuint fbo = 0;
  gen(1, &fbo);
  bind(GL_FRAMEBUFFER, fbo);
  attach(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, device.getNativeHandle(surface.get()), 0);
  read(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, frame.rgba.data());
  bind(GL_FRAMEBUFFER, 0);
  del(1, &fbo);
  return frame;
}

auto near(Pixel p, Pixel q, int tolerance = 2) -> bool {
  return std::abs(p.r - q.r) <= tolerance && std::abs(p.g - q.g) <= tolerance && std::abs(p.b - q.b) <= tolerance &&
         std::abs(p.a - q.a) <= tolerance;
}

#define CHECK_PIXEL(frame, x, y, ...)                                                                                       \
  do {                                                                                                                      \
    const Pixel got_ = (frame).at(x, y);                                                                                    \
    const Pixel want_ {__VA_ARGS__};                                                                                        \
    CHECK_MSG(near(got_, want_), "%s: pixel %d,%d is %d,%d,%d,%d, expected %d,%d,%d,%d", scene, x, y, got_.r, got_.g, got_.b, \
              got_.a, want_.r, want_.g, want_.b, want_.a);                                                                  \
  } while (0)

constexpr Pixel CLEAR {0, 0, 0, 0};
constexpr Pixel RED {255, 0, 0, 255};
constexpr Pixel GREEN {0, 255, 0, 255};
constexpr Pixel BLUE {0, 0, 255, 255};

void fill(Canvas& c, Color color, Rect r) {
  Paint paint;
  paint.color = color;
  c.drawRect(paint, r);
}

/// Draws `content` into a layer filtered by `filter`, the layer no larger than `bounds` (local)
/// when given.
template<class CONTENT>
void filtered(Canvas& c, Arc<ImageFilter> filter, CONTENT&& content, std::optional<Rect> bounds = std::nullopt) {
  LayerRec rec;
  rec.bounds = bounds;
  rec.image_filter = std::move(filter);
  c.saveLayer(rec);
  content(c);
  c.restore();
}

struct Programs {
  Arc<FilterProgram> tint, shift, fill, mask, data;
};

void runScenes(GLDevice& device, Context& context, const Arc<Texture>& surface, const Programs& p) {
  // Which way round glReadPixels gives the surface.
  {
    g_bottom_up = true;
    const Frame f = render(device, context, surface, [](Canvas& c) { fill(c, Color {1, 0, 0, 1}, Rect {0, 0, W, 8}); });
    g_bottom_up = f.at(0, 0).r > 128;
  }

  {
    const char* scene = "tint";
    struct {
      float color[4] = {0, 0, 1, 1};
      float amount[4] = {1, 0, 0, 0};
    } params;
    RuntimeFilter rf;
    rf.program = p.tint;
    rf.setUniforms(params);
    Frame f = render(device, context, surface, [&](Canvas& c) {
      filtered(c, ImageFilter::Runtime(rf), [](Canvas& c) { fill(c, Color {1, 0, 0, 1}, Rect {16, 16, 48, 48}); });
    });
    CHECK_PIXEL(f, 32, 32, BLUE);
    CHECK_PIXEL(f, 17, 46, BLUE);
    CHECK_PIXEL(f, 8, 8, CLEAR);
    CHECK_PIXEL(f, 50, 32, CLEAR);

    params.amount[0] = 0.5f;
    rf.setUniforms(params);
    f = render(device, context, surface, [&](Canvas& c) {
      filtered(c, ImageFilter::Runtime(rf), [](Canvas& c) { fill(c, Color {1, 0, 0, 1}, Rect {16, 16, 48, 48}); });
    });
    CHECK_PIXEL(f, 32, 32, 128, 0, 128, 255);
  }

  {
    const char* scene = "shift";
    struct {
      float offset[4] = {8, 0, 0, 0}; // local units: 16 device pixels under a scale of 2
    } params;
    RuntimeFilter rf;
    rf.program = p.shift;
    rf.setUniforms(params);
    rf.read_radius = {8, 0};
    const Frame f = render(device, context, surface, [&](Canvas& c) {
      c.scale(2, 2);
      // The layer holds no more than the rect: what the filter puts out right of it is there
      // because read_radius says so.
      filtered(c, ImageFilter::Runtime(rf), [](Canvas& c) { fill(c, Color {1, 0, 0, 1}, Rect {8, 8, 24, 24}); }, Rect {8, 8, 24, 24});
    });
    CHECK_PIXEL(f, 20, 32, CLEAR); // where it was
    CHECK_PIXEL(f, 34, 32, RED);
    CHECK_PIXEL(f, 60, 32, RED); // past the layer: what read_radius grew it by
    CHECK_PIXEL(f, 40, 10, CLEAR);
  }

  {
    struct {
      float color[4] = {0, 0, 1, 1};
    } params;
    RuntimeFilter rf;
    rf.program = p.fill;
    rf.setUniforms(params);
    rf.transparent_stays_transparent = false;
    rf.region = RuntimeFilter::Region {{4, 4}, {20, 20}};
    const auto content = [](Canvas& c) { fill(c, Color {0, 1, 0, 1}, Rect {25, 25, 30, 30}); }; // device 50..60

    {
      const char* scene = "region, outside transparent";
      rf.outside = RuntimeFilter::Outside::Transparent;
      const Frame f = render(device, context, surface, [&](Canvas& c) {
        c.scale(2, 2);
        filtered(c, ImageFilter::Runtime(rf), content);
      });
      CHECK_PIXEL(f, 9, 9, BLUE);
      CHECK_PIXEL(f, 24, 24, BLUE);
      CHECK_PIXEL(f, 39, 39, BLUE);
      CHECK_PIXEL(f, 4, 4, CLEAR);
      CHECK_PIXEL(f, 44, 20, CLEAR);
      CHECK_PIXEL(f, 55, 55, CLEAR);
    }
    {
      const char* scene = "region, outside the input";
      rf.outside = RuntimeFilter::Outside::Input;
      const Frame f = render(device, context, surface, [&](Canvas& c) {
        c.scale(2, 2);
        filtered(c, ImageFilter::Runtime(rf), content);
      });
      CHECK_PIXEL(f, 24, 24, BLUE);
      CHECK_PIXEL(f, 4, 4, CLEAR);
      CHECK_PIXEL(f, 55, 55, GREEN);
    }
    {
      const char* scene = "rotated region";
      rf.outside = RuntimeFilter::Outside::Transparent;
      rf.region = RuntimeFilter::Region {{-10, -10}, {10, 10}};
      const Frame f = render(device, context, surface, [&](Canvas& c) {
        c.translate(32, 32);
        c.rotate(std::numbers::pi_v<float> / 4);
        filtered(c, ImageFilter::Runtime(rf), [](Canvas& c) { fill(c, Color {0, 1, 0, 1}, Rect {-2, -2, 2, 2}); });
      });
      // A diamond of radius 14.1 around 32,32.
      CHECK_PIXEL(f, 32, 32, BLUE);
      CHECK_PIXEL(f, 44, 32, BLUE);
      CHECK_PIXEL(f, 32, 21, BLUE);
      CHECK_PIXEL(f, 42, 42, CLEAR); // inside the box around the diamond, outside the diamond
      CHECK_PIXEL(f, 22, 22, CLEAR);
    }
  }

  {
    const char* scene = "two inputs";
    RuntimeFilter rf;
    rf.program = p.mask;
    Frame f = render(device, context, surface, [&](Canvas& c) {
      filtered(c, ImageFilter::Runtime(rf, {nullptr, ImageFilter::Offset(16, 0)}),
               [](Canvas& c) { fill(c, Color {1, 0, 0, 1}, Rect {8, 16, 40, 48}); });
    });
    CHECK_PIXEL(f, 30, 30, RED);
    CHECK_PIXEL(f, 12, 30, CLEAR);
    CHECK_PIXEL(f, 50, 30, CLEAR);

    scene = "an input not given";
    f = render(device, context, surface, [&](Canvas& c) {
      filtered(c, ImageFilter::Runtime(rf), [](Canvas& c) { fill(c, Color {1, 0, 0, 1}, Rect {8, 16, 40, 48}); });
    });
    CHECK_PIXEL(f, 30, 30, CLEAR);
  }

  {
    const char* scene = "data image";
    // Four RGBA_F32 texels in a linear colour space: read as stored, past 1 and all.
    const float texels[16] = {0.5f, 0, 0.2f, 1, 1.0f, 0, 0.4f, 1, 1.5f, 0, 0.6f, 1, 2.0f, 0, 0.8f, 1};
    ColorSpace linear = ColorSpace::SRGB();
    linear.transfer = TransferFunction::Linear();
    const Arc<Image> data = Image::MakeRaster(ImageInfo::Make(4, 1, ColorType::RGBA_F32, AlphaType::Premul, linear), texels);
    CHECK(data != nullptr);
    struct {
      float scale[4] = {0.5f, 0, 0, 0};
    } params;
    RuntimeFilter rf;
    rf.program = p.data;
    rf.setUniforms(params);
    rf.textures[1] = data;
    // The first frame that draws it: the image goes up before the pass reads it.
    const Frame f = render(device, context, surface, [&](Canvas& c) {
      filtered(c, ImageFilter::Runtime(rf), [](Canvas& c) { fill(c, Color {1, 1, 1, 1}, Rect {0, 0, W, H}); });
    });
    CHECK_PIXEL(f, 8, 32, 64, 128, 51, 255);
    CHECK_PIXEL(f, 24, 32, 128, 128, 102, 255);
    CHECK_PIXEL(f, 40, 32, 191, 128, 153, 255);
    CHECK_PIXEL(f, 56, 32, 255, 128, 204, 255);
  }

  {
    const char* scene = "parameters past the shader's";
    RuntimeFilter rf;
    rf.program = p.tint;
    rf.uniforms.assign(p.tint->getUniformSize() + 16, 0);
    CHECK(ImageFilter::Runtime(rf) == nullptr);
    const Frame f = render(device, context, surface, [&](Canvas& c) {
      filtered(c, ImageFilter::Runtime(rf), [](Canvas& c) { fill(c, Color {1, 0, 0, 1}, Rect {16, 16, 48, 48}); });
    });
    CHECK_PIXEL(f, 32, 32, RED);
  }
}

void runContext(GLDevice& device) {
  std::unique_ptr<Context> context(Context::Create(&device));
  CHECK(context != nullptr);
  if (!context || !context->createObjects({nullptr, shaderLoader}, {nullptr, errorCallback})) {
    CHECK_MSG(false, "createObjects failed (shaders in %s?)", REGFX_PREBUILT_DIR);
    return;
  }
  CHECK_MSG(g_errors == 0, "createObjects reported %d errors", g_errors);

  const Resources resources {nullptr, shaderLoader};
  const ErrorCallback errors {nullptr, errorCallback};
  Programs p;
  p.tint = context->createFilterProgram(resources, errors, "runtime_tint.frag.rgsh");
  p.shift = context->createFilterProgram(resources, errors, "runtime_shift.frag.rgsh");
  p.fill = context->createFilterProgram(resources, errors, "runtime_fill.frag.rgsh");
  p.mask = context->createFilterProgram(resources, errors, "runtime_mask.frag.rgsh");
  p.data = context->createFilterProgram(resources, errors, "runtime_data.frag.rgsh");
  CHECK_MSG(g_errors == 0, "making the filter programs reported %d errors", g_errors);
  if (!p.tint || !p.shift || !p.fill || !p.mask || !p.data) {
    CHECK_MSG(false, "a filter program was not made");
    return;
  }
  CHECK(p.tint->getUniformSize() == 32);
  CHECK(p.tint->getInputMask() == 1);
  CHECK(p.fill->getInputMask() == 0);
  CHECK(p.mask->getUniformSize() == 0);
  CHECK(p.mask->getInputMask() == 3);
  CHECK(p.data->getInputMask() == 3);

  g_errors = 0;
  CHECK(context->createFilterProgram(resources, errors, "runtime_bad.frag.rgsh") == nullptr);
  CHECK_MSG(g_errors == 1, "a shader with a binding of its own: %d errors reported, 1 expected", g_errors);
  g_errors = 0;
  CHECK(context->createFilterProgram(resources, errors, "runtime_none.frag.rgsh") == nullptr);
  CHECK_MSG(g_errors == 0, "a missing shader is reported");

  TextureDesc desc;
  desc.size = {W, H};
  desc.pixel_format = PixelFormat::R8G8B8A8Unorm;
  desc.usage = RG_TEXTURE_USAGE_SHADER_READ | RG_TEXTURE_USAGE_RENDER_TARGET;
  const Arc<Texture> surface = device.createTexture(desc);
  CHECK(surface != nullptr);
  if (!surface) return;
  runScenes(device, *context, surface, p);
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
