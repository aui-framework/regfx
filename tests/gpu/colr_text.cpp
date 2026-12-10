// COLR color glyphs through the whole text path: Canvas::drawGlyphs rasterizes them into the
// color glyph atlas (src/colr_paint.cpp) and draws them as images on OpenGL.
//
//   reference    glyphs of the COLRv1 test font at 100 px against the pixels of HarfBuzz's
//                cairo renderer (support/colr_reference.hpp): every composite mode, gradients
//                and their extend modes, transforms, clips, COLRv0 layers, the text color
//   text color   glyphs that paint with the text color take the paint's color, the others
//                keep theirs whatever it is; the paint's alpha fades the whole glyph
//
// Runs on OpenGL 3.3 and OpenGL ES 3.0 contexts made with EGL, no window. Exits 0 with a SKIP
// line where EGL gives none.

#include <EGL/egl.h>
#include <EGL/eglext.h>

#include <regfx/backend_gl.hpp>
#include <regfx/canvas.hpp>
#include <regfx/context.hpp>
#include <regfx/ftmgr.hpp>

#include <hb.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "../support/check.hpp"
#include "../support/colr_reference.hpp"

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

void errorCallback(void*, std::string_view s) { std::printf("  (reported) %.*s\n", static_cast<int>(s.size()), s.data()); }

constexpr uint32_t W = 256, H = 256;
/// Pen position of the glyph drawn: the reference samples reach 120 px right of and above it.
constexpr int PEN_X = 40, PEN_Y = 180;

struct Pixel {
  int r, g, b, a;
};

struct Frame {
  std::vector<uint8_t> rgba;
  bool bottom_up = true;

  auto at(int x, int y) const -> Pixel {
    const int row = bottom_up ? static_cast<int>(H) - 1 - y : y;
    const uint8_t* p = &rgba[(static_cast<size_t>(row) * W + static_cast<size_t>(x)) * 4];
    return {p[0], p[1], p[2], p[3]};
  }
  /// The pixel of a reference sample: font units from the pen, y up, 0.1 px a unit.
  auto atUnits(int ux, int uy) const -> Pixel { return at(PEN_X + ux / 10, PEN_Y - uy / 10 - 1); }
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

auto near(Pixel p, Pixel q, int tolerance) -> bool {
  return std::abs(p.r - q.r) <= tolerance && std::abs(p.g - q.g) <= tolerance && std::abs(p.b - q.b) <= tolerance &&
         std::abs(p.a - q.a) <= tolerance;
}

struct Glyphs {
  hb_face_t* face;
  hb_font_t* font;

  explicit Glyphs(const std::vector<uint8_t>& bytes) {
    hb_blob_t* blob = hb_blob_create(reinterpret_cast<const char*>(bytes.data()), static_cast<unsigned>(bytes.size()),
                                     HB_MEMORY_MODE_READONLY, nullptr, nullptr);
    face = hb_face_create(blob, 0);
    hb_blob_destroy(blob);
    font = hb_font_create(face);
  }
  ~Glyphs() {
    hb_font_destroy(font);
    hb_face_destroy(face);
  }
  auto operator()(const char* name) const -> uint32_t {
    hb_codepoint_t g = 0;
    hb_font_get_glyph_from_name(font, name, -1, &g);
    return g;
  }
};

auto drawGlyph(Canvas& c, const Font& font, uint32_t glyph, Color color) {
  Paint paint;
  paint.color = color;
  const Point position {0, 0};
  c.drawGlyphs(paint, font, {static_cast<float>(PEN_X), static_cast<float>(PEN_Y)}, {&glyph, 1}, {&position, 1});
}

void runScenes(GLDevice& device, Context& context, const Arc<Texture>& surface, const Font& font, const Glyphs& glyphs) {
  {
    g_bottom_up = true;
    const Frame f = render(device, context, surface, [](Canvas& c) {
      Paint p;
      p.color = Color {1, 0, 0, 1};
      c.drawRect(p, Rect {0, 0, W, 8});
    });
    g_bottom_up = f.at(0, 0).r > 128;
  }

  const Color text {colr_reference::FOREGROUND[0] / 255.0f, colr_reference::FOREGROUND[1] / 255.0f,
                    colr_reference::FOREGROUND[2] / 255.0f, 1.0f};
  {
    std::string last;
    Frame f;
    int glyph_count = 0;
    for (const colr_reference::Sample& s : colr_reference::SAMPLES) {
      if (last != s.glyph) {
        last = s.glyph;
        const uint32_t g = glyphs(s.glyph);
        CHECK_MSG(g != 0, "no glyph %s", s.glyph);
        f = render(device, context, surface, [&](Canvas& c) { drawGlyph(c, font, g, text); });
        ++glyph_count;
      }
      const Pixel got = f.atUnits(s.x, s.y);
      const Pixel want {s.rgba[0], s.rgba[1], s.rgba[2], s.rgba[3]};
      // 4 as on the CPU (hb-cairo's sweeps are approximated), 1 more for the GPU's blending.
      CHECK_MSG(near(got, want, 5), "reference: %s at (%d, %d) is %d,%d,%d,%d, expected %d,%d,%d,%d", s.glyph, s.x, s.y,
                got.r, got.g, got.b, got.a, want.r, want.g, want.b, want.a);
    }
    std::printf("  reference: %d glyphs\n", glyph_count);
  }

  {
    // foreground_color_solid_alpha_1 is a square in the text color, composite_SRC_OVER has
    // colors of its own (its sample at (350, 200) is opaque in the reference).
    const uint32_t fg = glyphs("foreground_color_solid_alpha_1");
    const uint32_t own = glyphs("composite_SRC_OVER");
    Pixel own_black {};
    for (const Color color : {Color {0, 0, 0, 1}, Color {0, 0, 1, 1}, Color {0, 1, 0, 1}}) {
      const Frame f = render(device, context, surface, [&](Canvas& c) {
        drawGlyph(c, font, fg, color);
      });
      const Pixel want {static_cast<int>(color.r * 255), static_cast<int>(color.g * 255), static_cast<int>(color.b * 255), 255};
      const Pixel got = f.atUnits(500, 500);
      CHECK_MSG(near(got, want, 1), "text color: is %d,%d,%d,%d, expected %d,%d,%d,%d", got.r, got.g, got.b, got.a,
                want.r, want.g, want.b, want.a);
      const Frame g = render(device, context, surface, [&](Canvas& c) { drawGlyph(c, font, own, color); });
      const Pixel own_pixel = g.atUnits(350, 200);
      if (color.b == 0 && color.g == 0) own_black = own_pixel;
      CHECK_MSG(own_pixel.a == 255 && near(own_pixel, own_black, 0), "a glyph of its own colors changed with the text color");
    }
    // The paint's alpha fades the glyph, colors and all.
    const Frame half = render(device, context, surface, [&](Canvas& c) { drawGlyph(c, font, own, Color {0, 0, 0, 0.5f}); });
    const Pixel p = half.atUnits(350, 200);
    CHECK_MSG(std::abs(p.a - 128) <= 2 && near(Pixel {p.r * 2, p.g * 2, p.b * 2, 255}, Pixel {own_black.r, own_black.g, own_black.b, 255}, 4),
              "half alpha: %d,%d,%d,%d from %d,%d,%d", p.r, p.g, p.b, p.a, own_black.r, own_black.g, own_black.b);
  }
}

void runContext(GLDevice& device, const std::vector<uint8_t>& bytes) {
  std::unique_ptr<Context> context(Context::Create(&device));
  if (!context || !context->createObjects({nullptr, shaderLoader}, {nullptr, errorCallback})) {
    CHECK_MSG(false, "createObjects failed (shaders in %s?)", REGFX_PREBUILT_DIR);
    return;
  }
  FtLibrary ft;
  FontManager fonts(&ft, &device);
  context->setFontManager(&fonts);
  Font font(fonts.loadTypeface(bytes), colr_reference::SIZE);
  CHECK(font.face != nullptr);
  if (!font.face) return;
  font.mode = FontMode::Color;
  const Glyphs glyphs(bytes);

  TextureDesc desc;
  desc.size = {W, H};
  desc.pixel_format = PixelFormat::R8G8B8A8Unorm;
  desc.usage = RG_TEXTURE_USAGE_SHADER_READ | RG_TEXTURE_USAGE_RENDER_TARGET;
  const Arc<Texture> surface = device.createTexture(desc);
  CHECK(surface != nullptr);
  if (surface) runScenes(device, *context, surface, font, glyphs);
  context->setFontManager(nullptr);
}

auto run(EGLDisplay display, EGLenum api, const char* name, const std::vector<uint8_t>& bytes) -> bool {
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
      runContext(*device, bytes);
      ran = true;
    }
    eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
  }
  if (surface != EGL_NO_SURFACE) eglDestroySurface(display, surface);
  eglDestroyContext(display, context);
  return ran;
}

} // namespace

int main(int argc, char** argv) {
  const std::filesystem::path assets = argc > 1 ? argv[1] : "tests/assets";
  const std::vector<uint8_t> bytes = loadFile(assets / "test_glyphs-glyf_colr_1.ttf");
  if (bytes.empty()) {
    std::printf("cannot read %s\n", (assets / "test_glyphs-glyf_colr_1.ttf").string().c_str());
    return 1;
  }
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
  bool ran = run(display, EGL_OPENGL_API, "gl 3.3 core", bytes);
  ran = run(display, EGL_OPENGL_ES_API, "gles 3.0", bytes) || ran;
  eglTerminate(display);
  if (!ran) {
    std::printf("SKIP: EGL gives no OpenGL context\n");
    return 0;
  }
  return regfx_test::finish();
}
