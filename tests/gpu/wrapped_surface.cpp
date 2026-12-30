// Pictures drawn into a wrapped framebuffer (GLDevice::wrapFramebuffer) with the blend modes that
// coverage breaks (isCoverageUnsafeBlendMode): Src, SrcIn, DstIn...
//
//   whole pixels   a picture on pixel boundaries, under no clip or one a scissor does, is one
//                  draw into the surface, and gives what the way through a copy of the
//                  destination gives
//   soft edges     a picture off the pixel grid, or under a clip with soft edges, still blends by
//                  its coverage
//   float surface  a layer over an F16 framebuffer keeps what is brighter than white
//
// Runs on OpenGL 3.3 and OpenGL ES 3.0 contexts made with EGL, no window. Exits 0 with a SKIP
// line where EGL gives none.

#include <EGL/egl.h>
#include <EGL/eglext.h>

#include <regfx/backend_gl.hpp>
#include <regfx/canvas.hpp>
#include <regfx/context.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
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

// The draw calls regfx makes, counted on their way to GL.
int g_draws = 0;
void (*g_draw_arrays)(GLenum, GLint, GLsizei) = nullptr;
void (*g_draw_arrays_instanced)(GLenum, GLint, GLsizei, GLsizei) = nullptr;
void (*g_draw_elements)(GLenum, GLsizei, GLenum, const void*) = nullptr;
void (*g_draw_elements_instanced)(GLenum, GLsizei, GLenum, const void*, GLsizei) = nullptr;

auto resolve(const char* name) -> void* {
  void* proc = reinterpret_cast<void*>(eglGetProcAddress(name));
  if (!proc) return nullptr;
  const std::string_view n(name);
  if (n == "glDrawArrays") {
    g_draw_arrays = reinterpret_cast<decltype(g_draw_arrays)>(proc);
    return reinterpret_cast<void*>(+[](GLenum mode, GLint first, GLsizei count) { g_draws++; g_draw_arrays(mode, first, count); });
  }
  if (n == "glDrawArraysInstanced") {
    g_draw_arrays_instanced = reinterpret_cast<decltype(g_draw_arrays_instanced)>(proc);
    return reinterpret_cast<void*>(+[](GLenum mode, GLint first, GLsizei count, GLsizei instances) {
      g_draws++;
      g_draw_arrays_instanced(mode, first, count, instances);
    });
  }
  if (n == "glDrawElements") {
    g_draw_elements = reinterpret_cast<decltype(g_draw_elements)>(proc);
    return reinterpret_cast<void*>(+[](GLenum mode, GLsizei count, GLenum type, const void* at) { g_draws++; g_draw_elements(mode, count, type, at); });
  }
  if (n == "glDrawElementsInstanced") {
    g_draw_elements_instanced = reinterpret_cast<decltype(g_draw_elements_instanced)>(proc);
    return reinterpret_cast<void*>(+[](GLenum mode, GLsizei count, GLenum type, const void* at, GLsizei instances) {
      g_draws++;
      g_draw_elements_instanced(mode, count, type, at, instances);
    });
  }
  return proc;
}

constexpr int W = 64, H = 64;

/// A texture in a framebuffer of the application's, and that framebuffer wrapped.
struct Target {
  Arc<Texture> texture;
  Arc<Texture> wrapped;
  GLuint fbo = 0;

  Target(GLDevice& device, PixelFormat format) {
    TextureDesc desc;
    desc.size = {W, H};
    desc.pixel_format = format;
    desc.usage = RG_TEXTURE_USAGE_SHADER_READ | RG_TEXTURE_USAGE_RENDER_TARGET;
    texture = device.createTexture(desc);
    if (!texture) return;
    reinterpret_cast<void (*)(GLsizei, GLuint*)>(eglGetProcAddress("glGenFramebuffers"))(1, &fbo);
    bind(fbo);
    reinterpret_cast<void (*)(GLenum, GLenum, GLenum, GLuint, GLint)>(eglGetProcAddress("glFramebufferTexture2D"))(
        GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, device.getNativeHandle(texture.get()), 0);
    bind(0);
    wrapped = device.wrapFramebuffer(fbo, Ownership::Borrowed, {W, H});
  }
  Target(const Target&) = delete;
  auto operator=(const Target&) -> Target& = delete;
  ~Target() {
    if (fbo) reinterpret_cast<void (*)(GLsizei, const GLuint*)>(eglGetProcAddress("glDeleteFramebuffers"))(1, &fbo);
  }

  static void bind(GLuint name) {
    reinterpret_cast<void (*)(GLenum, GLuint)>(eglGetProcAddress("glBindFramebuffer"))(GL_FRAMEBUFFER, name);
  }

  void read(GLenum type, void* pixels) const {
    bind(fbo);
    reinterpret_cast<void (*)(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void*)>(eglGetProcAddress("glReadPixels"))(0, 0, W, H, GL_RGBA, type,
                                                                                                                 pixels);
    bind(0);
  }
};

template<class DRAW>
void render(GLDevice& device, Context& context, const Arc<Texture>& surface, DRAW&& draw) {
  SurfaceProps props;
  props.dither = false;
  Canvas canvas;
  canvas.setContext(&context);
  canvas.setSurface(surface, props);
  canvas.clearColor(Color {0, 0, 0, 0});
  draw(canvas);
  auto cmd = device.createCommandBuffer();
  auto fence = device.createFence();
  cmd->begin();
  canvas.encodeCommands(cmd.get());
  cmd->end();
  g_draws = 0;
  device.getGraphicsQueue()->submit(cmd.get(), fence.get());
  device.getGraphicsQueue()->waitIdle();
  canvas.reset();
  context.resetTransientsBuffers();
  context.processEvents();
}

struct Frame {
  std::vector<uint8_t> rgba = std::vector<uint8_t>(static_cast<size_t>(W) * H * 4);
  int draws = 0;

  /// (Rows as GL has them, bottom up: the test looks at what is the same either way.)
  auto at(int x, int y) const -> std::array<int, 4> {
    const uint8_t* p = &rgba[(static_cast<size_t>(y) * W + static_cast<size_t>(x)) * 4];
    return {p[0], p[1], p[2], p[3]};
  }
};

auto makeImage(uint32_t seed) -> Arc<Image> {
  std::vector<uint8_t> px(static_cast<size_t>(W) * H * 4);
  for (uint32_t i = 0; i < W * H; i++) {
    const uint32_t a = (i * seed + i / W * 5) & 255;
    px[i * 4] = static_cast<uint8_t>(a * (i % 5) / 4);
    px[i * 4 + 1] = static_cast<uint8_t>(a * (i % 3) / 2);
    px[i * 4 + 2] = static_cast<uint8_t>(a);
    px[i * 4 + 3] = static_cast<uint8_t>(a);
  }
  return Image::MakeRaster(ImageInfo::Make(W, H, ColorType::RGBA8888, AlphaType::Premul, ColorSpace::SRGB()), px.data());
}

auto solidImage(uint8_t r, uint8_t g, uint8_t b) -> Arc<Image> {
  std::vector<uint8_t> px(static_cast<size_t>(W) * H * 4);
  for (size_t i = 0; i < px.size(); i += 4) {
    px[i] = r;
    px[i + 1] = g;
    px[i + 2] = b;
    px[i + 3] = 255;
  }
  return Image::MakeRaster(ImageInfo::Make(W, H, ColorType::RGBA8888, AlphaType::Premul, ColorSpace::SRGB()), px.data());
}

void drawWith(Canvas& c, const Arc<Image>& image, Point at, BlendMode mode) {
  Paint paint;
  paint.blend_mode = mode;
  c.drawImage(image, at, {}, &paint);
}

void checkWholePixels(GLDevice& device, Context& context, const Target& target) {
  const Arc<Image> under = makeImage(7), over = makeImage(11);
  const struct {
    BlendMode mode;
    const char* name;
  } modes[] = {{BlendMode::Clear, "Clear"},   {BlendMode::Src, "Src"},         {BlendMode::SrcIn, "SrcIn"},      {BlendMode::DstIn, "DstIn"},
               {BlendMode::SrcOut, "SrcOut"}, {BlendMode::DstATop, "DstATop"}, {BlendMode::Modulate, "Modulate"}};
  for (const auto& m : modes) {
    for (const bool clipped : {false, true}) {
      const auto frame = [&](bool copied) {
        render(device, context, target.wrapped, [&](Canvas& c) {
          c.drawImage(under, Point {0, 0});
          if (clipped) c.clipRect(Rect {8, 8, 56, 56});
          // A hole in the leftmost columns, which no scissor makes: the draw goes through a copy.
          if (copied) c.clipRect(Rect {-10, -10, 9.5f, 80}, ClipOp::Difference);
          drawWith(c, over, {0, 0}, m.mode);
        });
        Frame f;
        f.draws = g_draws;
        target.read(GL_UNSIGNED_BYTE, f.rgba.data());
        return f;
      };
      const Frame direct = frame(false), copied = frame(true);
      CHECK_MSG(direct.draws == 2, "%s%s: %d draws, 2 expected", m.name, clipped ? ", clipped" : "", direct.draws);
      CHECK_MSG(copied.draws > 2, "%s: the frame to compare with was not drawn through a copy", m.name);
      int worst = 0;
      for (int y = 0; y < H; y++) {
        for (int x = 11; x < W; x++) {
          const auto a = direct.at(x, y), b = copied.at(x, y);
          for (size_t i = 0; i < 4; i++) worst = std::max(worst, std::abs(a[i] - b[i]));
        }
      }
      CHECK_MSG(worst <= 2, "%s%s: differs by %d from the draw through a copy", m.name, clipped ? ", clipped" : "", worst);
    }
  }
}

void checkSoftEdges(GLDevice& device, Context& context, const Target& target) {
  const Arc<Image> red = solidImage(255, 0, 0), blue = solidImage(0, 0, 255);
  const auto check = [&](const char* scene, const Frame& f, int x, int y, std::array<int, 4> want) {
    const auto got = f.at(x, y);
    bool same = true;
    for (size_t i = 0; i < 4; i++) same = same && std::abs(got[i] - want[i]) <= 3;
    CHECK_MSG(same, "%s: pixel %d,%d is %d,%d,%d,%d, expected %d,%d,%d,%d", scene, x, y, got[0], got[1], got[2], got[3], want[0], want[1], want[2],
              want[3]);
  };
  const auto frame = [&](auto&& draw) {
    render(device, context, target.wrapped, [&](Canvas& c) {
      c.drawImage(red, Point {0, 0});
      draw(c);
    });
    Frame f;
    target.read(GL_UNSIGNED_BYTE, f.rgba.data());
    return f;
  };
  constexpr std::array<int, 4> RED {255, 0, 0, 255}, HALF {128, 0, 128, 255}, BLUE {0, 0, 255, 255};

  Frame f = frame([&](Canvas& c) { drawWith(c, blue, {10.5f, 0}, BlendMode::Src); });
  check("half a pixel off", f, 9, 32, RED);
  check("half a pixel off", f, 10, 32, HALF);
  check("half a pixel off", f, 12, 32, BLUE);

  f = frame([&](Canvas& c) {
    c.clipRect(Rect {10.5f, 0, 64, 64});
    drawWith(c, blue, {0, 0}, BlendMode::Src);
  });
  check("clip off the grid", f, 9, 32, RED);
  check("clip off the grid", f, 10, 32, HALF);
  check("clip off the grid", f, 12, 32, BLUE);

  f = frame([&](Canvas& c) {
    c.clipRoundedRect(RRect {Rect {0, 0, 64, 64}, Rounding {24, 24, 24, 24}});
    drawWith(c, blue, {0, 0}, BlendMode::Src);
  });
  check("rounded clip", f, 1, 1, RED);
  check("rounded clip", f, 62, 62, RED);
  check("rounded clip", f, 32, 32, BLUE);
}

void checkFloatSurface(GLDevice& device, Context& context) {
  const Target target(device, PixelFormat::R16G16B16A16Float);
  if (!target.wrapped) {
    std::printf("  (no F16 render target: not checked)\n");
    return;
  }
  render(device, context, target.wrapped, [](Canvas& c) {
    c.saveLayer(LayerRec {});
    Paint paint;
    paint.color = Color {2, 2, 2, 1};
    c.drawRect(paint, Rect {0, 0, W, H});
    c.restore();
  });
  std::vector<float> px(static_cast<size_t>(W) * H * 4);
  target.read(GL_FLOAT, px.data());
  CHECK_NEAR(px[(static_cast<size_t>(H / 2) * W + W / 2) * 4], 2.0, 0.01);
}

void runContext(GLDevice& device) {
  std::unique_ptr<Context> context(Context::Create(&device));
  CHECK(context != nullptr);
  if (!context || !context->createObjects({nullptr, shaderLoader}, {nullptr, errorCallback})) {
    CHECK_MSG(false, "createObjects failed (shaders in %s?)", REGFX_PREBUILT_DIR);
    return;
  }
  CHECK_MSG(g_errors == 0, "createObjects reported %d errors", g_errors);
  const Target target(device, PixelFormat::R8G8B8A8Unorm);
  CHECK(target.wrapped != nullptr);
  if (!target.wrapped) return;
  checkWholePixels(device, *context, target);
  checkSoftEdges(device, *context, target);
  checkFloatSurface(device, *context);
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
    std::unique_ptr<GLDevice> device(GLDevice::Create(resolve));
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
