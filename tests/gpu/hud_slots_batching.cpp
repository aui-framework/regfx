// The hotbar of a game HUD, call for call as a UI toolkit (AUI) puts it on a canvas, taken
// from a recording of a real frame: two rows of 9 skill slots, a key badge over each column,
// the page switcher on the left, over the gradient at the bottom of the screen.
//
// Every slot is, in this order:
//   a background picture, 67x67, the same for all slots, at 70% alpha (a Modulate color filter)
//   a frame: a stroked rounded rect
//   the cooldown overlay: under a rounded clip (54x54, radius 9) and a clip of no width, a
//   rect of no width - it is 0% done, so nothing of it is visible
//   a picture of a plus, 15x15, the same for all slots
// A key badge is a circle, its outline, the digit's shadow and the digit.
//
// Under the HUD there is the world: another player's name plate, and the shade at the bottom
// of the screen over it. The lower row of slots reaches 11 pixels into the shade.
//
// The slots are drawn after all of that and do not overlap each other, so the frame takes the
// draws of what is under the HUD plus the draws of the HUD alone. It takes more: the two rows
// of slots end up in draws of their own. Anything at all drawn under the shade is enough,
// one small disc far from the slots too.
//
// Why (CanvasPrivate::assignBatches): the disc is on level 0, so the shade over it opens on
// level 1. The upper row is drawn on bare ground: its backgrounds, frames and pluses open
// batches on levels 0, 1 and 2. The lower row lies over the shade, so it may not join the
// batch of backgrounds on level 0, and opens another above - and so on for every layer.
// With nothing under the shade it is on level 0 as well, opened before the backgrounds, and
// they are one batch.
//
//   regfx_hud_slots_batching [picture.ppm]   also writes what is drawn
//
// Draws are counted with OpenGL (EGL, no window). Exits 0 with a SKIP line where EGL gives
// no context.

#include <EGL/egl.h>
#include <EGL/eglext.h>

#include <regfx/backend_gl.hpp>
#include <regfx/canvas.hpp>
#include <regfx/context.hpp>
#include <regfx/image.hpp>
#include <regfx/text.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "../support/check.hpp"

using namespace regfx;

namespace {

// ---------------------------------------------------------------------------------------------
// Draw counting
// ---------------------------------------------------------------------------------------------

unsigned g_draws = 0;
std::map<unsigned, std::vector<unsigned>> g_by_program; // instances of every draw
unsigned g_program = 0;

PFNGLUSEPROGRAMPROC real_use_program = nullptr;
PFNGLDRAWARRAYSPROC real_draw_arrays = nullptr;
PFNGLDRAWARRAYSINSTANCEDPROC real_draw_arrays_instanced = nullptr;
PFNGLDRAWELEMENTSPROC real_draw_elements = nullptr;
PFNGLDRAWELEMENTSINSTANCEDPROC real_draw_elements_instanced = nullptr;

void count(unsigned instances) {
  ++g_draws;
  g_by_program[g_program].push_back(instances);
}

void APIENTRY useProgram(GLuint program) {
  g_program = program;
  real_use_program(program);
}
void APIENTRY countDrawArrays(GLenum mode, GLint first, GLsizei n) {
  count(1);
  real_draw_arrays(mode, first, n);
}
void APIENTRY countDrawArraysInstanced(GLenum mode, GLint first, GLsizei n, GLsizei instances) {
  count(static_cast<unsigned>(instances));
  real_draw_arrays_instanced(mode, first, n, instances);
}
void APIENTRY countDrawElements(GLenum mode, GLsizei n, GLenum type, const void* indices) {
  count(1);
  real_draw_elements(mode, n, type, indices);
}
void APIENTRY countDrawElementsInstanced(GLenum mode, GLsizei n, GLenum type, const void* indices, GLsizei instances) {
  count(static_cast<unsigned>(instances));
  real_draw_elements_instanced(mode, n, type, indices, instances);
}

auto resolve(const char* name) -> void* {
  void* fn = reinterpret_cast<void*>(eglGetProcAddress(name));
  if (!fn) return nullptr;
  const std::string_view n(name);
  const auto wrap = [fn](auto& real, auto* wrapper) {
    real = reinterpret_cast<std::remove_reference_t<decltype(real)>>(fn);
    return reinterpret_cast<void*>(wrapper);
  };
  if (n == "glUseProgram") return wrap(real_use_program, &useProgram);
  if (n == "glDrawArrays") return wrap(real_draw_arrays, &countDrawArrays);
  if (n == "glDrawArraysInstanced") return wrap(real_draw_arrays_instanced, &countDrawArraysInstanced);
  if (n == "glDrawElements") return wrap(real_draw_elements, &countDrawElements);
  if (n == "glDrawElementsInstanced") return wrap(real_draw_elements_instanced, &countDrawElementsInstanced);
  return fn;
}

// ---------------------------------------------------------------------------------------------
// Shaders, pictures, text
// ---------------------------------------------------------------------------------------------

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
  std::fprintf(stderr, "regfx error: %.*s\n", static_cast<int>(s.size()), s.data());
  g_errors++;
}

/// A size x size picture of premultiplied RGBA; `alpha(x, y)` of a pixel from its centre.
template <typename ALPHA>
auto makePicture(uint32_t size, uint8_t r, uint8_t g, uint8_t b, ALPHA&& alpha) -> Arc<Image> {
  std::vector<uint8_t> px(size * size * 4);
  for (uint32_t y = 0; y < size; y++) {
    for (uint32_t x = 0; x < size; x++) {
      const float a = alpha(static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f);
      uint8_t* at = &px[(y * size + x) * 4];
      at[0] = static_cast<uint8_t>(static_cast<float>(r) * a);
      at[1] = static_cast<uint8_t>(static_cast<float>(g) * a);
      at[2] = static_cast<uint8_t>(static_cast<float>(b) * a);
      at[3] = static_cast<uint8_t>(255.0f * a);
    }
  }
  return Image::MakeRaster(ImageInfo::Make(size, size, ColorType::RGBA8888), std::move(px));
}

struct Pictures {
  Arc<Image> slot;         // 67x67, the background of a slot
  Arc<Image> plus;         // 15x15, over every slot
  Arc<Image> page_current; // 36x36, the page switcher
  Arc<Image> page;
};

auto makePictures() -> Pictures {
  const auto disc = [](float x, float y) { return std::hypot(x - 18.0f, y - 18.0f) < 18.0f ? 1.0f : 0.0f; };
  return {
      makePicture(67, 22, 32, 50,
                  [](float x, float y) {
                    const float dx = std::max(std::abs(x - 33.5f) - (33.5f - 11.25f), 0.0f);
                    const float dy = std::max(std::abs(y - 33.5f) - (33.5f - 11.25f), 0.0f);
                    return std::hypot(dx, dy) < 11.25f ? 1.0f : 0.0f;
                  }),
      makePicture(15, 154, 174, 199,
                  [](float x, float y) { return std::abs(x - 7.5f) < 1.0f || std::abs(y - 7.5f) < 1.0f ? 1.0f : 0.0f; }),
      makePicture(36, 100, 122, 150, disc),
      makePicture(36, 34, 52, 80, disc),
  };
}

/// Shaped once, painted every frame.
struct Text {
  FtLibrary library;
  FontManager manager;
  Arc<FontCollection> collection;
  std::map<std::pair<std::string, int>, std::shared_ptr<Paragraph>> cache;

  explicit Text(Device& device) : manager(&library, &device), collection(FontCollection::Create(&manager)) {
    collection->addSystemFonts();
  }

  void draw(Canvas& c, const std::string& s, int size, Point at, Color color) {
    auto& paragraph = cache[{s, size}];
    if (!paragraph) {
      ParagraphStyle style;
      style.text_style.font_families = {"Noto Sans", "DejaVu Sans", "Liberation Sans", "Roboto", "Cantarell"};
      style.text_style.font_size = static_cast<float>(size);
      style.text_style.font_hinting = FontHinting::Slight;
      ParagraphBuilder builder(collection, std::move(style));
      builder.addText(s);
      paragraph = std::move(builder).build();
      paragraph->layout(1000.0f);
    }
    Paint paint;
    paint.color = color;
    paragraph->updateForeground(0, paint);
    paragraph->paint(c, at);
  }
};

// ---------------------------------------------------------------------------------------------
// The scene
// ---------------------------------------------------------------------------------------------

constexpr uint32_t W = 1708, H = 1000;
constexpr int SLOTS = 9;
constexpr float SLOT = 67.0f, STEP = 73.0f, SLOT_X = 527.0f, ROW_1 = 741.0f, ROW_2 = 821.0f;

/// What of the frame is drawn; as the game does it by default.
struct Parts {
  bool hud = true;       // the slots, their badges and the page switcher
  bool nameplate = true; // another player's plate in the world
  bool speck = false;    // one small disc in its place
  bool shade = true;     // the gradient at the bottom of the screen
  bool cooldown = true;  // the clips and the empty rect of every slot
};

/// The canvas as the toolkit drives it: a view draws at its own origin, so the matrix is
/// changed before a draw, and a clip is a save() with a restore() after what it clips.
struct View {
  Canvas& c;
  Point at {0, 0};

  void moveTo(float x, float y) {
    c.translate(x - at.x, y - at.y);
    at = {x, y};
  }
};

constexpr Color FRAME {0.203922f, 0.388235f, 0.54902f, 1.0f};
constexpr Color BADGE {0.086275f, 0.12549f, 0.196078f, 1.0f};

void fill(View& v, Color color, float w, float h, float radius) {
  Paint paint;
  paint.color = color;
  const Rect r = Rect::MakeXYWH(0, 0, w, h);
  if (radius > 0) {
    v.c.drawRoundedRect(paint, RRect {r, Rounding(radius)});
  } else {
    v.c.drawRect(paint, r);
  }
}

void stroke(View& v, float w, float h, float radius) {
  Paint paint;
  paint.color = FRAME;
  paint.style = PaintStyle::Stroke;
  paint.stroke.width = 2.0f;
  v.c.drawRoundedRect(paint, RRect {Rect::MakeXYWH(0, 0, w, h), Rounding(radius)});
}

void picture(View& v, const Arc<Image>& image, float alpha) {
  const float w = static_cast<float>(image->width()), h = static_cast<float>(image->height());
  Paint paint;
  if (alpha != 1.0f) {
    paint.color = Color {1, 1, 1, 1};
    paint.color_filter = ColorFilter::Blend(Color {1, 1, 1, alpha}, BlendMode::Modulate);
  }
  v.c.drawImageRect(image, Rect::MakeXYWH(0, 0, w, h), Rect::MakeXYWH(0, 0, w, h), SamplingOptions::Nearest(), &paint);
}

/// A label with its shadow, 2 pixels down and to the right.
void label(View& v, Text& text, const std::string& s, int size, float x, float y, Color color, Color shadow) {
  v.moveTo(x + 2, y + 2);
  text.draw(v.c, s, size, {0, 0}, shadow);
  v.moveTo(x, y);
  text.draw(v.c, s, size, {0, 0}, color);
}

/// A rounded label of a key, as over a column of slots.
void badge(View& v, Text& text, const std::string& s, float x, float y, float w, float h, float text_x, float text_y) {
  v.moveTo(x, y);
  fill(v, BADGE, w, h, h * 0.5f);
  stroke(v, w, h, h * 0.5f);
  label(v, text, s, 15, x + text_x, y + text_y, Color {1, 1, 1, 1}, Color {0, 0, 0, 0});
}

void slot(View& v, const Pictures& p, const Parts& parts, float x, float y) {
  v.moveTo(x, y);
  picture(v, p.slot, 0.701961f);
  stroke(v, SLOT, SLOT, 11.25f);

  if (parts.cooldown) {
    v.moveTo(x + 6, y + 6);
    const uint32_t outer = v.c.save();
    v.c.clipRoundedRect(RRect {Rect::MakeXYWH(0, 0, 54, 54), Rounding(9.0f)});
    v.c.save();
    v.c.clipRoundedRect(RRect {Rect::MakeXYWH(0, 0, 0, 54), Rounding(0.001f)});
    fill(v, Color {0, 0, 0, 0.439216f}, 0, 54, 0);
    v.c.restore(outer);
  }

  v.moveTo(x + 26, y + 26);
  picture(v, p.plus, 1.0f);
}

/// Another player's name plate: it is of the world, so it is drawn before all of the HUD.
void nameplate(View& v, const Pictures& p, Text& text) {
  const Color gold {0.909804f, 0.678431f, 0.243137f, 1}, white {0.968627f, 0.964706f, 0.94902f, 1}, black {0, 0, 0, 1};
  v.moveTo(1117, 885);
  fill(v, Color {0.047059f, 0.066667f, 0.098039f, 1}, 36, 36, 18);
  Paint ring;
  ring.color = gold;
  ring.style = PaintStyle::Stroke;
  ring.stroke.width = 3.0f;
  v.c.drawRoundedRect(ring, RRect {Rect::MakeXYWH(0, 0, 36, 36), Rounding(18.0f)});
  label(v, text, "65", 18, 1124, 892, white, black);
  v.moveTo(1157, 882);
  const uint32_t saved = v.c.save();
  v.c.clipRoundedRect(RRect {Rect::MakeXYWH(0, 0, 142, 50), Rounding(0.001f)});
  const Point origin = v.at;
  label(v, text, "BlackSoul", 18, 1185, 882, gold, black);
  label(v, text, "RyzhiyBogatyr", 20, 1157, 901, white, black);
  v.c.restore(saved);
  v.at = origin;
  const float at[][2] = {{1296, 885}, {1300, 885}, {1298, 882}, {1298, 887}, {1298, 885}};
  for (int i = 0; i < 5; i++) {
    v.moveTo(at[i][0], at[i][1]);
    Paint paint;
    if (i < 4) paint.color_filter = ColorFilter::Blend(black, BlendMode::Modulate); // its outline
    paint.color = Color {1, 1, 1, 1};
    v.c.drawImageRect(p.page_current, Rect::MakeXYWH(0, 0, 36, 36), Rect::MakeXYWH(0, 0, 36, 36), SamplingOptions::Linear(), &paint);
  }
}

void drawHud(Canvas& c, const Pictures& p, Text& text, const Parts& parts) {
  c.clearColor(Color {0.55f, 0.6f, 0.5f, 1.0f}); // the world of the game
  View v {c};

  if (parts.nameplate) nameplate(v, p, text);
  if (parts.speck) {
    v.moveTo(1500, 885);
    fill(v, BADGE, 36, 36, 18);
  }

  // the shade at the bottom of the screen, under the lower row
  if (parts.shade) {
    v.moveTo(0, 877);
    const Color colors[] = {Color {0, 0, 0, 0}, Color {0, 0, 0, 0.933333f}};
    const float offsets[] = {0, 1};
    Gradient gradient;
    gradient.start = {854, 0};
    gradient.end = {854, 123};
    gradient.stop_colors = colors;
    gradient.stop_offsets = offsets;
    Paint paint;
    paint.color = Color {1, 1, 1, 1};
    paint.color_source.fill = gradient;
    c.drawRect(paint, Rect::MakeXYWH(0, 0, static_cast<float>(W), 123));
  }

  if (!parts.hud) return;

  // the page switcher
  const char* pages[] = {"I", "II", "III"};
  for (int i = 0; i < 3; i++) {
    const float y = 751.0f + 45.0f * static_cast<float>(i);
    v.moveTo(464, y);
    picture(v, i == 0 ? p.page_current : p.page, 1.0f);
    label(v, text, pages[i], 15, 479.0f - static_cast<float>(i), y + 12, Color {0.6f, 0.68f, 0.78f, 1}, Color {0, 0, 0, 0});
  }
  badge(v, text, "Tab", 455, 710, 54, 31, 13, 5);

  for (int i = 0; i < SLOTS; i++) {
    const float x = SLOT_X + STEP * static_cast<float>(i);
    slot(v, p, parts, x, ROW_1);
    badge(v, text, std::to_string(i + 1), x + 15, 700, 36, 36, 13, 7);
  }
  for (int i = 0; i < SLOTS; i++) {
    slot(v, p, parts, SLOT_X + STEP * static_cast<float>(i), ROW_2);
  }
  badge(v, text, "Shift", 822, 897, 61, 31, 13, 5);
}

// ---------------------------------------------------------------------------------------------
// Running it
// ---------------------------------------------------------------------------------------------

void writePicture(GLDevice& device, const Arc<Texture>& surface, const char* path) {
  const auto gen = reinterpret_cast<void (*)(GLsizei, GLuint*)>(eglGetProcAddress("glGenFramebuffers"));
  const auto bind = reinterpret_cast<void (*)(GLenum, GLuint)>(eglGetProcAddress("glBindFramebuffer"));
  const auto attach =
      reinterpret_cast<void (*)(GLenum, GLenum, GLenum, GLuint, GLint)>(eglGetProcAddress("glFramebufferTexture2D"));
  const auto read =
      reinterpret_cast<void (*)(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void*)>(eglGetProcAddress("glReadPixels"));
  const auto del = reinterpret_cast<void (*)(GLsizei, const GLuint*)>(eglGetProcAddress("glDeleteFramebuffers"));
  std::vector<uint8_t> pixels(W * H * 4);
  GLuint fbo = 0;
  gen(1, &fbo);
  bind(GL_FRAMEBUFFER, fbo);
  attach(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, device.getNativeHandle(surface.get()), 0);
  read(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
  bind(GL_FRAMEBUFFER, 0);
  del(1, &fbo);

  std::ofstream f(path, std::ios::binary);
  f << "P6\n" << W << " " << H << "\n255\n";
  for (uint32_t y = H; y-- > 0;) { // glReadPixels: the rows from the bottom up
    for (uint32_t x = 0; x < W; x++) f.write(reinterpret_cast<const char*>(&pixels[(y * W + x) * 4]), 3);
  }
}

/// Draws of the third frame (the first ones also upload pictures and glyphs).
auto measure(Device& device, Context& context, const Arc<Texture>& surface, const Pictures& p, Text& text, const Parts& parts)
    -> unsigned {
  unsigned draws = 0;
  for (int frame = 0; frame < 3; frame++) {
    Canvas canvas;
    canvas.setContext(&context);
    canvas.setSurface(surface);
    drawHud(canvas, p, text, parts);
    auto cmd = device.createCommandBuffer();
    auto fence = device.createFence();
    cmd->begin();
    g_draws = 0;
    g_by_program.clear();
    canvas.encodeCommands(cmd.get());
    cmd->end();
    device.getGraphicsQueue()->submit(cmd.get(), fence.get());
    device.getGraphicsQueue()->waitIdle();
    draws = g_draws;
    canvas.reset();
    context.resetTransientsBuffers();
    context.processEvents();
  }
  return draws;
}

const char* g_picture = nullptr;

void runScene(GLDevice& device) {
  std::unique_ptr<Context> context(Context::Create(&device));
  CHECK(context != nullptr);
  if (!context || !context->createObjects({nullptr, shaderLoader}, {nullptr, errorCallback})) {
    CHECK_MSG(false, "createObjects failed (shaders in %s?)", REGFX_PREBUILT_DIR);
    return;
  }
  TextureDesc desc;
  desc.size = {W, H};
  desc.pixel_format = PixelFormat::R8G8B8A8Unorm;
  desc.usage = RG_TEXTURE_USAGE_SHADER_READ | RG_TEXTURE_USAGE_RENDER_TARGET;
  Arc<Texture> surface = device.createTexture(desc);
  CHECK(surface != nullptr);
  if (!surface) return;

  const Pictures p = makePictures();
  Text text(device);
  context->setFontManager(&text.manager);

  const auto draws = [&](const Parts& parts) { return measure(device, *context, surface, p, text, parts); };
  // what the HUD takes with nothing under it
  const unsigned hud = draws({.nameplate = false, .shade = false});
  std::printf("2 x %d slots, %d key badges: %u draws with nothing under them\n", SLOTS, SLOTS, hud);

  struct Variant {
    const char* name;
    Parts parts;
  };
  const Variant variants[] = {
      {"as the game does", {}},
      {"a disc under shade", {.nameplate = false, .speck = true}},
      {"shade alone", {.nameplate = false}},
      {"plate, no shade", {.shade = false}},
      {"no cooldown", {.cooldown = false}},
  };
  for (const Variant& v : variants) {
    Parts under = v.parts;
    under.hud = false;
    const unsigned most = draws(under) + hud;
    const unsigned taken = draws(v.parts);
    std::printf("  %-20s %3u draws (%u would do); instances by program:", v.name, taken, most);
    for (const auto& [program, instances] : g_by_program) {
      std::printf("  [");
      for (size_t i = 0; i < instances.size(); i++) std::printf(i ? " %u" : "%u", instances[i]);
      std::printf("]");
    }
    std::printf("\n");
    CHECK_MSG(taken <= most, "%s: %u draws, %u would do: the rows of slots are not batched together", v.name, taken, most);
    if (g_picture && &v == &variants[0]) writePicture(device, surface, g_picture);
  }
  CHECK(g_errors == 0);
}

auto run(EGLDisplay display, EGLenum api, const char* name) -> bool {
  if (!eglBindAPI(api)) return false;
  const EGLint config_attribs[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_RED_SIZE, 8,
                                   EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8, EGL_NONE};
  EGLConfig config = nullptr;
  EGLint count_ = 0;
  if (!eglChooseConfig(display, config_attribs, &config, 1, &count_) || count_ == 0) return false;
  const EGLint gl_attribs[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 3, EGL_CONTEXT_OPENGL_PROFILE_MASK,
                               EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE};
  EGLContext context = eglCreateContext(display, config, EGL_NO_CONTEXT, gl_attribs);
  if (context == EGL_NO_CONTEXT) return false;
  const EGLint surface_attribs[] = {EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE};
  EGLSurface surface = eglCreatePbufferSurface(display, config, surface_attribs);
  bool ran = false;
  if (surface != EGL_NO_SURFACE && eglMakeCurrent(display, surface, surface, context)) {
    std::unique_ptr<GLDevice> device(GLDevice::Create(resolve));
    CHECK(device != nullptr);
    if (device) {
      std::printf("%s\n", name);
      runScene(*device);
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
  g_picture = argc > 1 ? argv[1] : nullptr;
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
  const bool ran = run(display, EGL_OPENGL_API, "gl 3.3 core");
  eglTerminate(display);
  if (!ran) {
    std::printf("SKIP: EGL gives no OpenGL 3.3 context\n");
    return 0;
  }
  return regfx_test::finish();
}
