// A game inventory is as many draws as it has layers, however it is drawn.
//
// Every slot is, in this order: a background picture (the same for all slots), a frame (a
// stroked rounded rect), a picture on top (the same for all slots). Above the grid there is a
// header: a panel and a picture of its own. Nothing of one slot overlaps another slot, so the
// slots are one draw of backgrounds, one of frames and one of pictures (plus the header) - the
// order within a slot is all that has to be kept.
//
// The test draws it on OpenGL (EGL, no window) and counts the glDraw* calls of a frame by
// handing GLDevice::Create a resolver that wraps them. Variants:
//   per-layer     all backgrounds, then all frames, then all pictures: what there is to reach
//   per-slot      slot after slot, as a game draws it
//   per-slot/c4   the same with Canvas::setGridCellSize(4)
//   per-slot/g8   per-slot with 8 px between the slots instead of 4
//   per-slot/g0   per-slot with the slots edge to edge
//   loot          per-slot, every slot its own picture and a count badge (one picture) over it:
//                 a draw per picture, and the badges are still one
//
// Then that batching keeps what is drawn: scenes of random shapes, many of them edge to edge
// or on top of each other and some of them clipped, drawn by one canvas and drawn again shape
// by shape, each by a canvas of its own, give the same pixels - with the cells of the batch
// grid at their size, a few pixels small, of an odd size and larger than a rect in them is
// counted in.
//
// Exits 0 with a SKIP line where EGL gives no context.

#include <EGL/egl.h>
#include <EGL/eglext.h>

#include <regfx/backend_gl.hpp>
#include <regfx/canvas.hpp>
#include <regfx/context.hpp>
#include <regfx/image.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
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
unsigned g_instances = 0;

PFNGLDRAWARRAYSPROC real_draw_arrays = nullptr;
PFNGLDRAWARRAYSINSTANCEDPROC real_draw_arrays_instanced = nullptr;
PFNGLDRAWELEMENTSPROC real_draw_elements = nullptr;
PFNGLDRAWELEMENTSINSTANCEDPROC real_draw_elements_instanced = nullptr;

void APIENTRY countDrawArrays(GLenum mode, GLint first, GLsizei count) {
  ++g_draws;
  ++g_instances;
  real_draw_arrays(mode, first, count);
}
void APIENTRY countDrawArraysInstanced(GLenum mode, GLint first, GLsizei count, GLsizei instances) {
  ++g_draws;
  g_instances += static_cast<unsigned>(instances);
  real_draw_arrays_instanced(mode, first, count, instances);
}
void APIENTRY countDrawElements(GLenum mode, GLsizei count, GLenum type, const void* indices) {
  ++g_draws;
  ++g_instances;
  real_draw_elements(mode, count, type, indices);
}
void APIENTRY countDrawElementsInstanced(GLenum mode, GLsizei count, GLenum type, const void* indices, GLsizei instances) {
  ++g_draws;
  g_instances += static_cast<unsigned>(instances);
  real_draw_elements_instanced(mode, count, type, indices, instances);
}

auto resolve(const char* name) -> void* {
  void* fn = reinterpret_cast<void*>(eglGetProcAddress(name));
  if (!fn) return nullptr;
  const std::string_view n(name);
  if (n == "glDrawArrays") {
    real_draw_arrays = reinterpret_cast<PFNGLDRAWARRAYSPROC>(fn);
    return reinterpret_cast<void*>(&countDrawArrays);
  }
  if (n == "glDrawArraysInstanced") {
    real_draw_arrays_instanced = reinterpret_cast<PFNGLDRAWARRAYSINSTANCEDPROC>(fn);
    return reinterpret_cast<void*>(&countDrawArraysInstanced);
  }
  if (n == "glDrawElements") {
    real_draw_elements = reinterpret_cast<PFNGLDRAWELEMENTSPROC>(fn);
    return reinterpret_cast<void*>(&countDrawElements);
  }
  if (n == "glDrawElementsInstanced") {
    real_draw_elements_instanced = reinterpret_cast<PFNGLDRAWELEMENTSINSTANCEDPROC>(fn);
    return reinterpret_cast<void*>(&countDrawElementsInstanced);
  }
  return fn;
}

// ---------------------------------------------------------------------------------------------
// Shaders, pictures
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

/// A size x size picture: a checker of two colours, or a disc of one when `disc`.
auto makePicture(uint32_t size, uint32_t a, uint32_t b, bool disc) -> Arc<Image> {
  std::vector<uint8_t> px(size * size * 4);
  for (uint32_t y = 0; y < size; y++) {
    for (uint32_t x = 0; x < size; x++) {
      uint32_t c;
      if (disc) {
        const float dx = static_cast<float>(x) + 0.5f - static_cast<float>(size) / 2;
        const float dy = static_cast<float>(y) + 0.5f - static_cast<float>(size) / 2;
        c = dx * dx + dy * dy < static_cast<float>(size * size) / 4.5f ? a : 0;
      } else {
        c = ((x / 4 + y / 4) & 1) ? a : b;
      }
      std::memcpy(&px[(y * size + x) * 4], &c, 4);
    }
  }
  return Image::MakeRaster(ImageInfo::Make(size, size, ColorType::RGBA8888), std::move(px));
}

// ---------------------------------------------------------------------------------------------
// The scene
// ---------------------------------------------------------------------------------------------

constexpr uint32_t W = 480, H = 260;
constexpr int COLS = 9, ROWS = 4;
constexpr float SLOT = 40.0f;
float g_gap = 4.0f; // between slots
constexpr float GRID_X = 20.0f, GRID_Y = 60.0f;

struct Pictures {
  Arc<Image> slot_bg;  // background of every slot
  Arc<Image> item;     // the picture on top of every slot
  Arc<Image> header;   // the picture of the header
  Arc<Image> badge;    // loot: the count over a picture
  std::vector<Arc<Image>> loot; // loot: a picture per slot
  std::vector<Arc<Image>> wall; // a heap of pictures, each its own
};

auto slotRect(int i) -> Rect {
  return Rect::MakeXYWH(GRID_X + static_cast<float>(i % COLS) * (SLOT + g_gap),
                        GRID_Y + static_cast<float>(i / COLS) * (SLOT + g_gap), SLOT, SLOT);
}

void drawBackground(Canvas& c, const Pictures& p, int i) {
  c.drawImageRect(p.slot_bg, slotRect(i), SamplingOptions::Nearest());
}

void drawFrame(Canvas& c, int i) {
  Paint paint;
  paint.color = Color {0.85f, 0.75f, 0.4f, 1.0f};
  paint.style = PaintStyle::Stroke;
  paint.stroke.width = 2.0f;
  Rect r = slotRect(i);
  r = {r.min_x + 1, r.min_y + 1, r.max_x - 1, r.max_y - 1};
  c.drawRoundedRect(paint, RRect {r, Rounding(4.0f)});
}

void drawItem(Canvas& c, const Pictures& p, int i) {
  const Rect r = slotRect(i);
  c.drawImageRect(p.item, Rect {r.min_x + 6, r.min_y + 6, r.max_x - 6, r.max_y - 6}, SamplingOptions::Linear());
}

void drawHeader(Canvas& c, const Pictures& p) {
  Paint panel;
  panel.color = Color {0.2f, 0.22f, 0.3f, 1.0f};
  c.drawRoundedRect(panel, RRect {Rect::MakeXYWH(GRID_X, 10, COLS * (SLOT + 4.0f) - 4.0f, 36), Rounding(6.0f)});
  c.drawImageRect(p.header, Rect::MakeXYWH(GRID_X + 6, 14, 28, 28), SamplingOptions::Linear());
}

void drawLoot(Canvas& c, const Pictures& p, int i) {
  const Rect r = slotRect(i);
  c.drawImageRect(p.loot[static_cast<size_t>(i)], Rect {r.min_x + 6, r.min_y + 6, r.max_x - 6, r.max_y - 6}, SamplingOptions::Linear());
  c.drawImageRect(p.badge, Rect {r.max_x - 18, r.max_y - 18, r.max_x - 4, r.max_y - 4}, SamplingOptions::Linear());
}

enum class Order { PerSlot, PerLayer, Loot };

void drawScene(Canvas& c, const Pictures& p, Order order) {
  c.clearColor(Color {0.08f, 0.08f, 0.1f, 1.0f});
  drawHeader(c, p);
  constexpr int N = COLS * ROWS;
  if (order == Order::PerSlot) {
    for (int i = 0; i < N; i++) {
      drawBackground(c, p, i);
      drawFrame(c, i);
      drawItem(c, p, i);
    }
  } else if (order == Order::Loot) {
    for (int i = 0; i < N; i++) {
      drawBackground(c, p, i);
      drawFrame(c, i);
      drawLoot(c, p, i);
    }
  } else {
    for (int i = 0; i < N; i++) drawBackground(c, p, i);
    for (int i = 0; i < N; i++) drawFrame(c, i);
    for (int i = 0; i < N; i++) drawItem(c, p, i);
  }
}

struct Result {
  unsigned draws = 0;
  unsigned instances = 0;
};

/// Draws of the third frame (the first ones also upload the pictures).
auto measure(Device& device, Context& context, const Arc<Texture>& surface, const Pictures& p, Order order,
             uint32_t cell_size, float gap = 4.0f) -> Result {
  g_gap = gap;
  Result r;
  for (int frame = 0; frame < 3; frame++) {
    Canvas canvas;
    canvas.setContext(&context);
    if (cell_size) canvas.setGridCellSize(cell_size);
    canvas.setSurface(surface);
    drawScene(canvas, p, order);
    auto cmd = device.createCommandBuffer();
    auto fence = device.createFence();
    cmd->begin();
    g_draws = g_instances = 0;
    canvas.encodeCommands(cmd.get());
    cmd->end();
    device.getGraphicsQueue()->submit(cmd.get(), fence.get());
    device.getGraphicsQueue()->waitIdle();
    r = {g_draws, g_instances};
    canvas.reset();
    context.resetTransientsBuffers();
    context.processEvents();
  }
  return r;
}

// ---------------------------------------------------------------------------------------------
// The same pixels
// ---------------------------------------------------------------------------------------------

struct Random {
  uint32_t state;
  auto next() -> uint32_t {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
  }
  auto upTo(uint32_t n) -> uint32_t { return next() % n; }
  auto unit() -> float { return static_cast<float>(next() & 0xFFFF) / 65535.0f; }
};

constexpr int SHAPES = 160;
/// A heap: most shapes are pictures with a texture of their own, so that nearly every draw
/// is a batch - enough of them for the sorting to give up telling draws apart (it looks
/// every 256 commands), which must not cost the order either.
constexpr int HEAP_SHAPES = 420;

/// Shape `i` of scene `seed`: the same whenever it is asked for. Half of the shapes lie on a
/// lattice of 8 pixels, so that many touch along an edge and many cover each other exactly;
/// the others lie anywhere, on quarters of a pixel. Colours are translucent: the order of any
/// two that share a pixel shows.
void drawShape(Canvas& c, const Pictures& p, uint32_t seed, int i, bool heap = false) {
  Random rnd {seed * 2654435761u + static_cast<uint32_t>(i) * 40503u + 1u};
  for (int k = 0; k < 4; k++) rnd.next();
  const bool lattice = rnd.upTo(2) == 0;
  Rect r;
  if (lattice) {
    const float x = 8.0f * static_cast<float>(rnd.upTo(W / 8 - 4)), y = 8.0f * static_cast<float>(rnd.upTo(H / 8 - 4));
    r = Rect::MakeXYWH(x, y, 8.0f * static_cast<float>(1 + rnd.upTo(6)), 8.0f * static_cast<float>(1 + rnd.upTo(6)));
  } else {
    const float x = 0.25f * static_cast<float>(rnd.upTo(4 * (W - 60))), y = 0.25f * static_cast<float>(rnd.upTo(4 * (H - 60)));
    r = Rect::MakeXYWH(x, y, 4.0f + 0.25f * static_cast<float>(rnd.upTo(220)), 4.0f + 0.25f * static_cast<float>(rnd.upTo(220)));
  }
  if (heap && i % 6 != 0) {
    c.drawImageRect(p.wall[static_cast<size_t>(i) % p.wall.size()], r, rnd.upTo(2) ? SamplingOptions::Nearest() : SamplingOptions::Linear());
    return;
  }
  Paint paint;
  paint.color = Color {rnd.unit(), rnd.unit(), rnd.unit(), 0.35f + 0.65f * rnd.unit()};
  const float radius = static_cast<float>(1 + rnd.upTo(6));
  switch (rnd.upTo(12)) {
    case 0:
    case 1: c.drawRect(paint, r); break;
    case 2: c.drawRoundedRect(paint, RRect {r, Rounding(radius)}); break;
    case 3:
      paint.style = PaintStyle::Stroke;
      paint.stroke.width = static_cast<float>(1 + rnd.upTo(3));
      if (rnd.upTo(2)) {
        c.drawRect(paint, r);
      } else {
        c.drawRoundedRect(paint, RRect {r, Rounding(radius)});
      }
      break;
    case 4:
    case 5: c.drawImageRect(rnd.upTo(2) ? p.slot_bg : p.item, r, rnd.upTo(2) ? SamplingOptions::Nearest() : SamplingOptions::Linear()); break;
    case 6: c.drawImageRRect(p.header, Rect::MakeXYWH(0, 0, 32, 32), RRect {r, Rounding(radius)}, SamplingOptions::Linear()); break;
    case 7: c.drawCircle(paint, {r.min_x + r.width() * 0.5f, r.min_y + r.height() * 0.5f}, std::min(r.width(), r.height()) * 0.5f); break;
    case 8: {
      // Scaled: boundaries that are whole pixels only after the transform, or not at all.
      c.save();
      const float s = rnd.upTo(2) ? 1.25f : 0.5f;
      c.scale(s, s);
      if (rnd.upTo(2)) {
        c.drawRect(paint, r);
      } else {
        c.drawImageRect(p.item, r, SamplingOptions::Linear());
      }
      c.restore();
      break;
    }
    case 9:
    case 10: {
      // Clipped: a part of the shape, under a scissor of its own - on whole pixels, where
      // a clip is a scissor and nothing else (the edge of any other is anti-aliased, by a
      // mask that is not the same to the last bit in a frame of one draw and of many).
      c.save();
      const float left = std::floor(r.min_x + r.width() * 0.25f * static_cast<float>(rnd.upTo(3)));
      const float right = std::ceil(r.max_x - r.width() * 0.125f * static_cast<float>(rnd.upTo(3)));
      const float bottom = std::ceil(r.min_y + r.height() * (0.5f + 0.25f * static_cast<float>(rnd.upTo(3))));
      c.clipRect(Rect {left, std::floor(r.min_y), right, bottom});
      if (rnd.upTo(2)) {
        c.drawRoundedRect(paint, RRect {r, Rounding(radius)});
      } else {
        c.drawImageRect(p.item, r, SamplingOptions::Linear());
      }
      c.restore();
      break;
    }
    default: {
      c.save();
      c.translate(r.min_x + r.width() * 0.5f, r.min_y + r.height() * 0.5f);
      c.rotate(rnd.unit() * 3.0f);
      const Rect local {-r.width() * 0.5f, -r.height() * 0.5f, r.width() * 0.5f, r.height() * 0.5f};
      if (rnd.upTo(2)) {
        c.drawRect(paint, local);
      } else {
        c.drawImageRect(p.slot_bg, local, SamplingOptions::Linear());
      }
      c.restore();
      break;
    }
  }
}

/// What `draw` puts on the surface, as RGBA bytes, and the draws it took.
template <typename DRAW>
auto render(GLDevice& device, Context& context, const Arc<Texture>& surface, unsigned* draws, uint32_t cell_size, DRAW&& draw)
    -> std::vector<uint8_t> {
  Canvas canvas;
  canvas.setContext(&context);
  if (cell_size) canvas.setGridCellSize(cell_size);
  canvas.setSurface(surface);
  draw(canvas);
  auto cmd = device.createCommandBuffer();
  auto fence = device.createFence();
  cmd->begin();
  g_draws = 0;
  canvas.encodeCommands(cmd.get());
  cmd->end();
  device.getGraphicsQueue()->submit(cmd.get(), fence.get());
  device.getGraphicsQueue()->waitIdle();
  if (draws) *draws += g_draws;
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
  std::vector<uint8_t> pixels(W * H * 4);
  GLuint fbo = 0;
  gen(1, &fbo);
  bind(GL_FRAMEBUFFER, fbo);
  attach(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, device.getNativeHandle(surface.get()), 0);
  read(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
  bind(GL_FRAMEBUFFER, 0);
  del(1, &fbo);
  return pixels;
}

void checkSamePixels(GLDevice& device, Context& context, const Arc<Texture>& surface, const Pictures& p, bool heap) {
  const Color ground {0.08f, 0.08f, 0.1f, 1.0f};
  const uint32_t SCENES = heap ? 4 : 12;
  const int shapes = heap ? HEAP_SHAPES : SHAPES;
  const uint32_t cell_sizes[] = {0, 4, 20, 255}; // 0: as it is
  // The same frame drawn twice is not the same to the last pixel everywhere: on some drivers
  // a pixel or two of it differ now and then, batched or not. A draw out of order is no such
  // thing: it shows along the whole edge two shapes share, or over all they have in common.
  constexpr size_t STRAY_BYTES = 12;
  unsigned draws = 0;
  int worst = 0;
  size_t differing = 0, most = 0;
  bool keeps = true; // a canvas draws over what the surface holds
  for (uint32_t seed = 1; seed <= SCENES && keeps; seed++) {
    const uint32_t cell_size = cell_sizes[seed % std::size(cell_sizes)];
    const std::vector<uint8_t> batched = render(device, context, surface, &draws, cell_size, [&](Canvas& c) {
      c.clearColor(ground);
      for (int i = 0; i < shapes; i++) drawShape(c, p, seed, i, heap);
    });
    std::vector<uint8_t> one_by_one = render(device, context, surface, nullptr, 0, [&](Canvas& c) { c.clearColor(ground); });
    const std::vector<uint8_t> bare = one_by_one;
    for (int i = 0; i < shapes; i++) {
      one_by_one = render(device, context, surface, nullptr, 0, [&](Canvas& c) { drawShape(c, p, seed, i, heap); });
    }
    if (seed == 1) {
      // Of what the first shapes drew, some is still there under the last.
      const std::vector<uint8_t> last = render(device, context, surface, nullptr, 0, [&](Canvas& c) {
        c.clearColor(ground);
        drawShape(c, p, seed, shapes - 1, heap);
      });
      keeps = one_by_one != bare && one_by_one != last;
      if (!keeps) break;
    }
    size_t in_scene = 0;
    for (size_t k = 0; k < batched.size(); k++) {
      const int d = std::abs(static_cast<int>(batched[k]) - static_cast<int>(one_by_one[k]));
      if (d != 0 && in_scene < 4) {
        // (glReadPixels: the rows from the bottom up)
        std::printf("    scene %u, pixel %zu,%zu, channel %zu: %d batched, %d one by one\n", seed, (k / 4) % W, H - 1 - (k / 4) / W,
                    k % 4, batched[k], one_by_one[k]);
      }
      worst = std::max(worst, d);
      in_scene += d != 0;
    }
    differing += in_scene;
    most = std::max(most, in_scene);
  }
  if (!keeps) {
    std::printf("  same pixels%s: not checked (a canvas does not keep what its surface holds)\n", heap ? " (heap)" : "");
    return;
  }
  std::printf("  same pixels%s: %u scenes of %d shapes, %u draws a scene; %zu bytes differ, by %d at most\n", heap ? " (heap)" : "", SCENES,
              shapes, draws / SCENES, differing, worst);
  CHECK_MSG(most <= STRAY_BYTES, "batched and one by one differ in %zu bytes of a scene, by %d at most", most, worst);
}

/// Thumbnails: pictures drawn much smaller than they are, which the canvas reduces once into a
/// copy of its own (a pass before the frame's, with image contents no command recorded).
void checkThumbnails(GLDevice& device, Context& context, const Arc<Texture>& surface) {
  ImageOptions options;
  options.mipmaps = true;
  const Arc<Image> big = Image::MakeRaster(ImageInfo::Make(128, 128, ColorType::RGBA8888), std::vector<uint8_t>(128 * 128 * 4, 0xFF), options); // white
  const std::vector<uint8_t> px = render(device, context, surface, nullptr, 0, [&](Canvas& c) {
    c.clearColor(Color {0.0f, 0.0f, 0.0f, 1.0f});
    for (int i = 0; i < COLS; i++) c.drawImageRect(big, slotRect(i), SamplingOptions::Mipmap());
  });
  const Rect r = slotRect(COLS / 2);
  const size_t x = static_cast<size_t>((r.min_x + r.max_x) / 2), y = static_cast<size_t>((r.min_y + r.max_y) / 2);
  bool found = false; // top down or bottom up
  for (const size_t row : {y, H - 1 - y}) {
    const uint8_t* at = &px[(row * W + x) * 4];
    found = found || (at[0] >= 0xFD && at[1] >= 0xFD && at[2] >= 0xFD);
  }
  CHECK_MSG(found, "a thumbnail of a picture does not show the picture");
}

/// Buttons as a toolkit draws views that hide their overflow: each under a clip of its own
/// (its rect, rounded as it is), its background, its border and its picture inside. The clip
/// cuts nothing of them away, so a row of buttons is a draw per layer, not per button - and
/// where a picture does stick out of its button, it is cut all the same.
void checkClippedButtons(GLDevice& device, Context& context, const Arc<Texture>& surface, const Pictures& p) {
  struct Variant {
    const char* name;
    float radius;
    float offset;   // of the buttons from whole pixels
    bool filled;    // a background and a border on the clip's own outline
    float overflow; // how far the picture sticks out of the button
    unsigned most;  // draws
  };
  constexpr unsigned ANY = ~0u;
  const Variant variants[] = {
      {"rect", 0.0f, 0.0f, true, -10.0f, 2},           {"rect/off-grid", 0.0f, 0.5f, true, -10.0f, 2},
      {"rounded/inside", 6.0f, 0.0f, false, -10.0f, 1}, {"rounded", 6.0f, 0.0f, true, -10.0f, 2},
      {"rounded/off-grid", 6.0f, 0.5f, true, -10.0f, 2}, {"circle", SLOT / 2, 0.0f, true, -10.0f, 2},
      {"rect/overflow", 0.0f, 0.0f, true, 3.0f, 2},     {"rounded/overflow", 6.0f, 0.0f, true, 3.0f, ANY},
  };
  const Color ground {0.08f, 0.08f, 0.1f, 1.0f};
  for (const Variant& v : variants) {
    const auto button = [&](Canvas& c, int i) {
      Rect r = slotRect(i);
      r = {r.min_x + v.offset, r.min_y + v.offset, r.max_x + v.offset, r.max_y + v.offset};
      const RRect outline {r, Rounding(v.radius)};
      const uint32_t saved = c.save();
      c.clipRoundedRect(outline);
      if (v.filled) {
        Paint fill;
        fill.color = Color {0.2f, 0.22f, 0.3f, 0.8f};
        c.drawRoundedRect(fill, outline);
        Paint border;
        border.color = Color {0.85f, 0.75f, 0.4f, 0.8f};
        border.style = PaintStyle::Stroke;
        border.stroke.width = 1.0f;
        c.drawRoundedRect(border, outline);
      }
      const float o = v.overflow;
      c.drawImageRect(p.slot_bg, Rect {r.min_x - o, r.min_y - o, r.max_x + o, r.max_y + o}, SamplingOptions::Linear());
      c.restore(saved);
    };
    unsigned draws = 0;
    std::vector<uint8_t> batched;
    for (int frame = 0; frame < 2; frame++) {
      draws = 0;
      batched = render(device, context, surface, &draws, 0, [&](Canvas& c) {
        c.clearColor(ground);
        for (int i = 0; i < COLS; i++) button(c, i);
      });
    }
    std::vector<uint8_t> one_by_one = render(device, context, surface, nullptr, 0, [&](Canvas& c) { c.clearColor(ground); });
    for (int i = 0; i < COLS; i++) {
      one_by_one = render(device, context, surface, nullptr, 0, [&](Canvas& c) { button(c, i); });
    }
    size_t differing = 0;
    for (size_t i = 0; i < batched.size(); i++) differing += batched[i] != one_by_one[i];
    std::printf("  clipped buttons, %-17s %3u draws, %zu bytes differ\n", v.name, draws, differing);
    CHECK_MSG(draws <= v.most, "%d buttons under %s clips take %u draws, %u would do", COLS, v.name, draws, v.most);
    CHECK_MSG(differing <= 12, "buttons under %s clips: %zu bytes differ from the buttons drawn one by one", v.name, differing);
  }
}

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

  Pictures p;
  p.slot_bg = makePicture(16, 0xFF3A3A44, 0xFF30303A, false);
  p.item = makePicture(32, 0xFF40C0FF, 0, true);
  p.header = makePicture(32, 0xFF30D0FF, 0, true);
  p.badge = makePicture(16, 0xFF2020E0, 0, true);
  for (int i = 0; i < COLS * ROWS; i++) {
    p.loot.push_back(makePicture(32, 0xFF000000u | (static_cast<uint32_t>(i) * 0x061F35u), 0, true));
  }

  for (int i = 0; i < HEAP_SHAPES; i++) {
    p.wall.push_back(makePicture(8, 0xFF000000u | (static_cast<uint32_t>(i) * 0x0B3D71u), 0xFF000000u | (static_cast<uint32_t>(i) * 0x51A3u), false));
  }

  struct Variant {
    const char* name;
    Order order;
    uint32_t cell_size;
    float gap;
    unsigned most; // draws
  };
  // The header is two draws (its panel is the same kind of draw as the frames, but lies under
  // its picture, and the frames over the backgrounds).
  constexpr unsigned LAYERS = 3 + 2;
  constexpr unsigned LOOT = 2 + 2 + COLS * ROWS + 1; // header, backgrounds, frames, a picture each, badges
  const Variant variants[] = {
      {"per-layer", Order::PerLayer, 0, 4.0f, LAYERS},  {"per-slot", Order::PerSlot, 0, 4.0f, LAYERS},
      {"per-slot/c4", Order::PerSlot, 4, 4.0f, LAYERS}, {"per-slot/g8", Order::PerSlot, 0, 8.0f, LAYERS},
      {"per-slot/g0", Order::PerSlot, 0, 0.0f, LAYERS}, {"loot", Order::Loot, 0, 4.0f, LOOT},
  };
  std::printf("%d slots: bg + frame + item each, and a header (panel + picture)\n", COLS * ROWS);
  for (const Variant& v : variants) {
    const Result r = measure(device, *context, surface, p, v.order, v.cell_size, v.gap);
    std::printf("  %-12s %4u draws, %4u instances\n", v.name, r.draws, r.instances);
    CHECK_MSG(r.draws <= v.most, "%s takes %u draws, %u would do: the slots are not batched", v.name, r.draws, v.most);
  }
  g_gap = 4.0f;
  checkSamePixels(device, *context, surface, p, false);
  checkSamePixels(device, *context, surface, p, true);
  checkThumbnails(device, *context, surface);
  checkClippedButtons(device, *context, surface, p);
  CHECK(g_errors == 0);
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
  const bool ran = run(display, EGL_OPENGL_API, "gl 3.3 core");
  eglTerminate(display);
  if (!ran) {
    std::printf("SKIP: EGL gives no OpenGL 3.3 context\n");
    return 0;
  }
  return regfx_test::finish();
}
