#include "trace.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <optional>
#include <regfx/canvas.hpp>
#include <regfx/context.hpp>
#include <regfx/path.hpp>
#include <regfx/text.hpp>
#include <shaders.hpp>
#include <util.hpp>
#include <variant>
#include <vec.hpp>
#include <vector>
#include "clip_mask_cache.hpp"
#include "canvas_internal.hpp"
#include "effects_internal.hpp"
#include "image_internal.hpp"
#include "ftmgr_internal.hpp"
#include "path_store.hpp"
#include "text/shaper.hpp"
#include <memory>
#include <new>

namespace regfx {

/// Storage for things that are recorded one after another and must not move: it grows by
/// whole chunks, so adding an element never relocates the ones before it, and it keeps its
/// chunks when cleared. (A draw command is the better part of a kilobyte: too much to move
/// every time a std::vector grows.)
template<class T, size_t CHUNK = 64>
class StableList {
  std::vector<T*> chunks;
  size_t count = 0;

  static auto allocChunk() -> T* {
    return static_cast<T*>(::operator new(sizeof(T) * CHUNK, std::align_val_t {alignof(T)}));
  }
  static void freeChunk(T* chunk) {
    ::operator delete(chunk, std::align_val_t {alignof(T)});
  }

public:
  StableList() = default;
  StableList(const StableList&) = delete;
  auto operator=(const StableList&) -> StableList& = delete;
  ~StableList() { clear(0); }

  auto size() const -> size_t { return count; }
  auto empty() const -> bool { return count == 0; }
  auto operator[](size_t i) -> T& { return chunks[i / CHUNK][i % CHUNK]; }
  auto back() -> T& { return (*this)[count - 1]; }

  template<class... Args>
  auto emplace_back(Args&&... args) -> T& {
    if (count == chunks.size() * CHUNK) {
      chunks.push_back(allocChunk());
    }
    T* slot = &chunks[count / CHUNK][count % CHUNK];
    new (slot) T(std::forward<Args>(args)...);
    ++count;
    return *slot;
  }

  void pop_back() {
    --count;
    (*this)[count].~T();
  }

  /// Destroys the elements; keeps at most `keep_chunks` chunks for the next recording.
  void clear(size_t keep_chunks) {
    for (size_t i = count; i-- > 0;) {
      (*this)[i].~T();
    }
    count = 0;
    while (chunks.size() > keep_chunks) {
      freeChunk(chunks.back());
      chunks.pop_back();
    }
  }
};

struct BoundingBox {
  vec2 min;
  vec2 max;

  void join(const BoundingBox& other) {
    min.x = std::min(min.x, other.min.x);
    min.y = std::min(min.y, other.min.y);
    max.x = std::max(max.x, other.max.x);
    max.y = std::max(max.y, other.max.y);
  }

  auto join(const BoundingBox& other) const -> BoundingBox {
    BoundingBox result = *this;
    result.join(other);
    return result;
  }

  auto intersects(const BoundingBox& other) const -> bool {
    return !(max.x < other.min.x || min.x > other.max.x ||
             max.y < other.min.y || min.y > other.max.y);
  }

  auto contains(const BoundingBox& other) const -> bool {
    return min.x <= other.min.x && max.x >= other.max.x &&
           min.y <= other.min.y && max.y >= other.max.y;
  }

  auto area() const -> float {
    float w = max.x - min.x;
    float h = max.y - min.y;
    return w > 0 && h > 0 ? w * h : 0.0f;
  }
};

static auto operator==(const BoundingBox& a, const BoundingBox& b) -> bool {
  return a.min.x == b.min.x && a.min.y == b.min.y &&
         a.max.x == b.max.x && a.max.y == b.max.y;
}

struct RotatedBox {
  Point center;
  Point half_extents;
  float rotation = 0.0f;
  // cos/sin of `rotation`, cached so intersection tests do no trigonometry.
  float cos_r = 1.0f;
  float sin_r = 0.0f;
};

static auto intersectsOBB(const BoundingBox& aabb, const RotatedBox& obb) -> bool {
  if (std::abs(obb.rotation) < 0.001f) {
    return aabb.min.x <= obb.center.x + obb.half_extents.x &&
           aabb.max.x >= obb.center.x - obb.half_extents.x &&
           aabb.min.y <= obb.center.y + obb.half_extents.y &&
           aabb.max.y >= obb.center.y - obb.half_extents.y;
  }
  Point aabb_center = {(aabb.min.x + aabb.max.x) * 0.5f, (aabb.min.y + aabb.max.y) * 0.5f};
  Point aabb_r = {(aabb.max.x - aabb.min.x) * 0.5f, (aabb.max.y - aabb.min.y) * 0.5f};

  float cos_r = std::abs(obb.cos_r);
  float sin_r = std::abs(obb.sin_r);

  if (std::abs(aabb_center.x - obb.center.x) > aabb_r.x + obb.half_extents.x * cos_r + obb.half_extents.y * sin_r) {
    return false;
  }
  if (std::abs(aabb_center.y - obb.center.y) > aabb_r.y + obb.half_extents.x * sin_r + obb.half_extents.y * cos_r) {
    return false;
  }

  Point U = {obb.cos_r, obb.sin_r};
  Point V = {-obb.sin_r, obb.cos_r};

  float dist_u = std::abs((aabb_center.x - obb.center.x) * U.x + (aabb_center.y - obb.center.y) * U.y);
  if (dist_u > aabb_r.x * cos_r + aabb_r.y * sin_r + obb.half_extents.x) {
    return false;
  }

  float dist_v = std::abs((aabb_center.x - obb.center.x) * V.x + (aabb_center.y - obb.center.y) * V.y);
  if (dist_v > aabb_r.x * sin_r + aabb_r.y * cos_r + obb.half_extents.y) {
    return false;
  }

  return true;
}

enum class ClipMaskKind : uint8_t {
  Rect,
  Texture,
};

struct LogicalClipMask {
  ClipMaskKind kind = ClipMaskKind::Rect;
  ClipOp op = ClipOp::Intersect;
  uint32_t id = 0;
  Rect rect {};
  Rounding rounding {};
  Matrix2D transform {};
  BoundingBox bounds {};
  // Derived from rect/transform once at creation (not part of equality): every draw under
  // the mask asks for them.
  RotatedBox obb {};
  bool exact_bounds = false; // an axis-aligned rect with square corners: the mask is its bounds
  bool scissor_only = false; // ... on whole pixels: a scissor does all of it
  // ClipMaskKind::Texture: device-space coverage (R8) whose texel (0, 0) is at (tex_ox, tex_oy).
  // It already contains every clip that was active when it was made.
  Arc<Texture> texture;
  float tex_ox = 0.0f;
  float tex_oy = 0.0f;
  // ClipMaskKind::Rect: its FoldedClip in CanvasPrivate::folded_clips, made once when the clip
  // is set (not part of equality), or NO_FOLD.
  static constexpr uint32_t NO_FOLD = ~0u;
  uint32_t fold = NO_FOLD;
};

/// A rect clip resolved to its fold mask (see FoldMask): everything a draw under the clip
/// needs to be masked by it. Nothing in here depends on the draw, so it is worked out once
/// per clip, and every draw under one clip gets the same mask state and can share a batch.
struct FoldedClip {
  Arc<Texture> texture;
  vec4 uv0 {}; // u_maskMatrix0 / u_maskMatrix1
  vec4 uv1 {};
  // Which draws the scissor is not enough for. The clip is not axis-aligned: all of them.
  // Otherwise those that reach a rounded corner (device-space boxes, `corner_count` of
  // them) or an edge that is not on a pixel boundary.
  BoundingBox corners[4] {};
  uint8_t corner_count = 0;
  bool always = false;
  bool soft_left = false;
  bool soft_top = false;
  bool soft_right = false;
  bool soft_bottom = false;

  /// How much the draw needs the mask: NONE (the scissor does all of it), EDGE (it reaches an
  /// edge that is not on a pixel boundary: a fraction of a pixel of coverage) or SHAPE (it
  /// reaches a rounded corner, or the clip is not axis-aligned).
  enum Reach : uint8_t { NONE, EDGE, SHAPE };

  auto reach(const BoundingBox& draw, const BoundingBox& clip) const -> Reach {
    if (always) return SHAPE;
    for (uint8_t i = 0; i < corner_count; i++) {
      if (draw.intersects(corners[i])) return SHAPE;
    }
    if ((soft_left && draw.min.x < clip.min.x + 1.0f) || (soft_right && draw.max.x > clip.max.x - 1.0f) ||
        (soft_top && draw.min.y < clip.min.y + 1.0f) || (soft_bottom && draw.max.y > clip.max.y - 1.0f)) {
      return EDGE;
    }
    return NONE;
  }

  auto masks(const BoundingBox& draw, const BoundingBox& clip) const -> bool {
    return reach(draw, clip) != NONE;
  }
};

static auto operator==(const LogicalClipMask& a, const LogicalClipMask& b) -> bool {
  return a.kind == b.kind && a.op == b.op && a.id == b.id &&
         a.rect.min_x == b.rect.min_x && a.rect.min_y == b.rect.min_y &&
         a.rect.max_x == b.rect.max_x && a.rect.max_y == b.rect.max_y &&
         a.rounding.tl == b.rounding.tl && a.rounding.tr == b.rounding.tr &&
         a.rounding.bl == b.rounding.bl && a.rounding.br == b.rounding.br &&
         a.transform.a == b.transform.a && a.transform.b == b.transform.b &&
         a.transform.c == b.transform.c && a.transform.d == b.transform.d &&
         a.transform.tx == b.transform.tx && a.transform.ty == b.transform.ty &&
         a.bounds == b.bounds;
}

struct ResolvedClipMask {
  Arc<Texture> texture;
  vec4 uv0 {0.0f, 0.0f, 0.0f, 0.0f};
  vec4 uv1 {0.0f, 0.0f, 0.0f, 0.0f};
  bool uses_texture = false;
};

/// The clip masks a command is drawn through: a range of CanvasPrivate::clip_mask_pool.
/// Draws under the same clip share one range, so a command owns no list of its own.
struct ClipSpan {
  uint32_t first = 0;
  uint32_t count = 0;
};

enum class CommandType : uint8_t {
  FontAlpha,
  Gaussian,
  SdfColor,
  SdfBorder,
  SdfTexture,
  Image,
  Shadow,
  Path,
};

/// Writes the uniform blocks of the draws being encoded. Batches that follow one another
/// mostly carry the same blocks (the same target matrix, the same kind of fill): the last
/// block of each stage is remembered and handed out again instead of being written to the
/// GPU once more - and a bind of the same address is one the backend can skip.
class UniformWriter {
  static constexpr size_t MAX_BLOCK = 512;
  struct Slot {
    std::array<uint8_t, MAX_BLOCK> bytes;
    size_t size = 0;
    BufferView view;
  };
  TransientBuffer* buffer = nullptr;
  Slot vertex_slot;
  Slot fragment_slot;

  template<class UBO>
  auto write(Slot& slot, const UBO& ubo) -> BufferView {
    static_assert(std::is_trivially_copyable_v<UBO>);
    if constexpr (sizeof(UBO) <= MAX_BLOCK) {
      if (slot.size == sizeof(UBO) && std::memcmp(slot.bytes.data(), &ubo, sizeof(UBO)) == 0) return slot.view;
      slot.view = buffer->emplaceUniform(ubo);
      // A block that found no memory (an empty view: the backend drops the draw) is not
      // remembered: the next draw asks again.
      if (!slot.view.buffer) {
        slot.size = 0;
        return slot.view;
      }
      std::memcpy(slot.bytes.data(), &ubo, sizeof(UBO));
      slot.size = sizeof(UBO);
      return slot.view;
    } else {
      return buffer->emplaceUniform(ubo);
    }
  }

public:
  /// The blocks handed out stay valid until the transient buffer is reset, so one writer
  /// serves every pass of an encodeCommands().
  void begin(TransientBuffer& buffer_in) {
    buffer = &buffer_in;
    end();
  }

  void end() {
    vertex_slot.size = 0;
    vertex_slot.view = {};
    fragment_slot.size = 0;
    fragment_slot.view = {};
  }

  template<class UBO>
  auto vertex(const UBO& ubo) -> BufferView {
    return write(vertex_slot, ubo);
  }

  template<class UBO>
  auto fragment(const UBO& ubo) -> BufferView {
    return write(fragment_slot, ubo);
  }
};

/// The render pass being encoded, and what it already has bound. Pass state persists across
/// draws on every backend, so a batch only hands over what differs from the batch before it
/// - usually a texture and its instances - instead of its pipeline, three textures, two
/// samplers and two uniform blocks, each of them a virtual call and a reference count or two.
/// A new pipeline forgets everything: what follows it is bound in full.
class PassBinder {
  static constexpr size_t SLOTS = 8;
  struct Uniform {
    const Buffer* buffer = nullptr;
    size_t offset = 0;
    size_t length = 0;
  };
  RenderPassEncoder* pass = nullptr;
  const Pipeline* pipeline = nullptr;
  std::array<const Texture*, SLOTS> textures {};
  std::array<const Sampler*, SLOTS> samplers {};
  std::array<Uniform, SLOTS> uniforms {};

public:
  explicit PassBinder(RenderPassEncoder* pass_in) : pass(pass_in) {}

  void setPipeline(const Arc<Pipeline>& next) {
    if (next.get() == pipeline && pipeline != nullptr) return;
    pipeline = next.get();
    textures.fill(nullptr);
    samplers.fill(nullptr);
    uniforms.fill(Uniform {});
    pass->setPipeline(next);
  }

  void bindTexture(uint8_t binding, const Arc<Texture>& texture) {
    if (binding < SLOTS) {
      if (textures[binding] == texture.get() && texture) return;
      textures[binding] = texture.get();
    }
    pass->bindTexture(binding, texture);
  }

  /// A texture and the sampler it is read with. Sampler bindings persist across draws like the
  /// rest, and programs share binding numbers (the clip mask of sdf_color is binding 2, the
  /// picture of image and sdf_texture is binding 2 too), so a texture bound without its sampler
  /// is read with whatever sampler the draw before left at that binding: a clip mask after a
  /// picture drawn with Nearest was sampled with Nearest.
  void bindTexture(uint8_t binding, const Arc<Texture>& texture, const Arc<Sampler>& sampler) {
    bindTexture(binding, texture);
    bindSampler(binding, sampler);
  }

  void bindSampler(uint8_t binding, const Arc<Sampler>& sampler) {
    if (binding < SLOTS) {
      if (samplers[binding] == sampler.get() && sampler) return;
      samplers[binding] = sampler.get();
    }
    pass->bindSampler(binding, sampler);
  }

  void bindUniform(uint8_t binding, const BufferView& view) {
    if (binding < SLOTS) {
      Uniform& bound = uniforms[binding];
      if (bound.buffer == view.buffer.get() && bound.offset == view.range.offset && bound.length == view.range.length &&
          view.buffer) {
        return;
      }
      bound = {view.buffer.get(), view.range.offset, view.range.length};
    }
    pass->bindUniform(binding, view);
  }

  void setInstanceBuffer(const BufferView& view) { pass->setInstanceBuffer(view); }
  void setInstanceCount(uint32_t count) { pass->setInstanceCount(count); }
  void draw() { pass->draw(); }
};

/// Most that is sent to the GPU in one piece: a transient page holds more, but not much more.
constexpr size_t MAX_INSTANCE_UPLOAD = 256u << 10;

/// The draw of a batch. `uploaded` is where its instances already are on the GPU (the
/// instances of a segment are sent together, see CanvasPrivate::uploadBatchInstances); if
/// it is empty they are sent here, in pieces if they are many (a big scene has more path
/// tiles than one transient page holds).
template<class INSTANCE>
void drawInstances(PassBinder& render_pass, TransientBuffer& vertex_buffer, std::span<const INSTANCE> instances,
                   const BufferView& uploaded) {
  if (instances.empty()) return;
  if (uploaded.buffer) {
    render_pass.setInstanceBuffer(uploaded);
    render_pass.setInstanceCount(static_cast<uint32_t>(instances.size()));
    render_pass.draw();
    return;
  }
  constexpr size_t MAX_CHUNK = MAX_INSTANCE_UPLOAD / sizeof(INSTANCE);
  for (size_t at = 0; at < instances.size(); at += MAX_CHUNK) {
    const size_t n = std::min(MAX_CHUNK, instances.size() - at);
    auto instance_view = vertex_buffer.emplace(std::span(reinterpret_cast<const uint8_t*>(instances.data() + at), n * sizeof(INSTANCE)));
    render_pass.setInstanceBuffer(instance_view);
    render_pass.setInstanceCount(static_cast<uint32_t>(n));
    render_pass.draw();
  }
}

/// Vertex UBO with the render-target matrix of the pass being encoded (it is only known then).
template<class UBO>
auto withRt(UBO ubo, const vec4& rt) -> UBO {
  ubo.u_rtMatrix = rt;
  return ubo;
}

struct FontAlphaContents {
  static constexpr CommandType TYPE = CommandType::FontAlpha;
  using Instance = font_alpha::Instance;
  Arc<Texture> s_texture;
  Arc<Texture> s_mask; // optional
  font_alpha::VertexUBO vertex_ubo = {};
  font_alpha::FragmentUBO fragment_ubo = {};

  void render(ContextPrivate* context, PassBinder& render_pass, const vec4& rt_matrix, const ColorAttachmentDesc& color_desc, UniformWriter& uniforms, TransientBuffer& vertex_buffer, std::span<const font_alpha::Instance> instances, const BufferView& uploaded) const;
};

struct SdfColorContents {
  static constexpr CommandType TYPE = CommandType::SdfColor;
  using Instance = sdf_color::Instance;
  Arc<Texture> s_mask; // optional
  Arc<Texture> s_lut;  // gradient ramps, with FM_LUT
  /// Draw with the dual-source variant of the program: one pass for a coverage-sensitive
  /// Porter-Duff mode (u_pdBlendMode) instead of two offscreen layers.
  bool dual_source = false;
  sdf_color::VertexUBO vertex_ubo = {};
  sdf_color::FragmentUBO fragment_ubo = {};

  void render(ContextPrivate* context, PassBinder& render_pass, const vec4& rt_matrix, const ColorAttachmentDesc& color_desc, UniformWriter& uniforms, TransientBuffer& vertex_buffer, std::span<const sdf_color::Instance> instances, const BufferView& uploaded) const;
};

/// A fill and the border over it as one shape (PAPER.md, section 3.3): the edge strips of a
/// split fill with a border, or the whole of a small one. Solid colours and source-over only;
/// the bindings and uniforms of SdfColorContents.
struct SdfBorderContents {
  static constexpr CommandType TYPE = CommandType::SdfBorder;
  using Instance = sdf_border::Instance;
  Arc<Texture> s_mask; // optional
  Arc<Texture> s_lut;  // unused (solid fills), bound for the layout's sake
  sdf_border::VertexUBO vertex_ubo = {};
  sdf_border::FragmentUBO fragment_ubo = {};

  void render(ContextPrivate* context, PassBinder& render_pass, const vec4& rt_matrix, const ColorAttachmentDesc& color_desc, UniformWriter& uniforms, TransientBuffer& vertex_buffer, std::span<const Instance> instances, const BufferView& uploaded) const {
    render_pass.setPipeline(context->getPipelineCache().getPipeline(RenderPipelineDesc {
        .program = context->getProgramSdfBorder(),
        .color_desc = color_desc,
        .primitive_mode = PrimitiveMode::Triangle,
    }));
    render_pass.bindTexture(sdf_border::s_mask, s_mask ? s_mask : context->getDummyTexture(), context->getSampler(FilterMode::Linear));
    render_pass.bindSampler(sdf_border::s_lut, context->getSampler(FilterMode::Linear));
    render_pass.bindTexture(sdf_border::s_lut, s_lut ? s_lut : context->getDummyTexture());
    render_pass.bindUniform(sdf_border::Vertex_UBO, uniforms.vertex(withRt(vertex_ubo, rt_matrix)));
    render_pass.bindUniform(sdf_border::Fragment_UBO, uniforms.fragment(fragment_ubo));
    drawInstances(render_pass, vertex_buffer, instances, uploaded);
  }
};

struct SdfTextureContents {
  static constexpr CommandType TYPE = CommandType::SdfTexture;
  using Instance = sdf_texture::Instance;
  Arc<Texture> s_texture;
  Arc<Sampler> s_sampler;
  Arc<Texture> s_mask; // optional
  sdf_texture::VertexUBO vertex_ubo = {};
  sdf_texture::FragmentUBO fragment_ubo = {};

  void render(ContextPrivate* context, PassBinder& render_pass, const vec4& rt_matrix, const ColorAttachmentDesc& color_desc, UniformWriter& uniforms, TransientBuffer& vertex_buffer, std::span<const Instance> instances, const BufferView& uploaded) const;
};

void FontAlphaContents::render(ContextPrivate* context, PassBinder& render_pass, const vec4& rt_matrix, const ColorAttachmentDesc& color_desc, UniformWriter& uniforms, TransientBuffer& vertex_buffer, std::span<const font_alpha::Instance> instances, const BufferView& uploaded) const {
  render_pass.setPipeline(context->getPipelineCache().getPipeline(RenderPipelineDesc {
      .program = context->getProgramFontAlpha(),
      .color_desc = color_desc,
      .primitive_mode = PrimitiveMode::Triangle,
  }));

  render_pass.bindTexture(font_alpha::s_texture, this->s_texture, context->getSampler(FilterMode::Linear));
  render_pass.bindTexture(font_alpha::s_mask, this->s_mask ? this->s_mask : context->getDummyTexture(), context->getSampler(FilterMode::Linear));
  // The vertex stage precomputes the per-glyph part of the text coverage correction.
  font_alpha::VertexUBO vertex = withRt(this->vertex_ubo, rt_matrix);
  vertex.u_textParams = {this->fragment_ubo.u_textContrast, this->fragment_ubo.u_fillMode == 0 ? 1.0f : 0.0f, 0.0f, 0.0f};
  render_pass.bindUniform(font_alpha::Vertex_UBO, uniforms.vertex(vertex));
  render_pass.bindUniform(font_alpha::Fragment_UBO, uniforms.fragment(this->fragment_ubo));

  drawInstances(render_pass, vertex_buffer, instances, uploaded);
}

void SdfColorContents::render(ContextPrivate* context, PassBinder& render_pass, const vec4& rt_matrix, const ColorAttachmentDesc& color_desc, UniformWriter& uniforms, TransientBuffer& vertex_buffer, std::span<const sdf_color::Instance> instances, const BufferView& uploaded) const {
  render_pass.setPipeline(context->getPipelineCache().getPipeline(RenderPipelineDesc {
      .program = dual_source ? context->getProgramSdfColorDual() : context->getProgramSdfColor(),
      .color_desc = color_desc,
      .primitive_mode = PrimitiveMode::Triangle,
  }));

  render_pass.bindTexture(sdf_color::s_mask, this->s_mask ? this->s_mask : context->getDummyTexture(), context->getSampler(FilterMode::Linear));
  render_pass.bindSampler(sdf_color::s_lut, context->getSampler(FilterMode::Linear));
  render_pass.bindTexture(sdf_color::s_lut, this->s_lut ? this->s_lut : context->getDummyTexture());
  render_pass.bindUniform(sdf_color::Vertex_UBO, uniforms.vertex(withRt(this->vertex_ubo, rt_matrix)));
  render_pass.bindUniform(sdf_color::Fragment_UBO, uniforms.fragment(this->fragment_ubo));

  drawInstances(render_pass, vertex_buffer, instances, uploaded);
}

void SdfTextureContents::render(ContextPrivate* context, PassBinder& render_pass, const vec4& rt_matrix, const ColorAttachmentDesc& color_desc, UniformWriter& uniforms, TransientBuffer& vertex_buffer, std::span<const sdf_texture::Instance> instances, const BufferView& uploaded) const {
  render_pass.setPipeline(context->getPipelineCache().getPipeline(RenderPipelineDesc {
      .program = context->getProgramSdfTexture(),
      .color_desc = color_desc,
      .primitive_mode = PrimitiveMode::Triangle,
  }));

  render_pass.bindTexture(sdf_texture::s_texture, this->s_texture, this->s_sampler ? this->s_sampler : context->getSampler(FilterMode::Linear));
  render_pass.bindTexture(sdf_texture::s_mask, this->s_mask ? this->s_mask : context->getDummyTexture(), context->getSampler(FilterMode::Linear));
  render_pass.bindUniform(sdf_texture::Vertex_UBO, uniforms.vertex(withRt(this->vertex_ubo, rt_matrix)));
  render_pass.bindUniform(sdf_texture::Fragment_UBO, uniforms.fragment(this->fragment_ubo));

  drawInstances(render_pass, vertex_buffer, instances, uploaded);
}

/// The end of image::FragmentUBO: the conversion of the picture's colours and its colour
/// filter. Most of the block (448 of its 512 bytes), and the same for picture after picture
/// (nearly always: none), so a command points at one instead of holding it - see
/// CanvasPrivate::imageColorUniforms.
struct ImageColorUniforms {
  ColorXformGpu u_xform;
  ColorFilterGpu u_cf;
};

/// No conversion and no filter: what image contents made outside a recording point at (the
/// reduced copies, see CanvasPrivate::ImageReduction).
inline constexpr ImageColorUniforms NO_IMAGE_COLOR_UNIFORMS = {};

/// image::FragmentUBO as a command holds it: its start, and where its end is.
struct ImageUniforms {
  int32_t u_flags = 0;
  int32_t u_blendMode = 0;
  float u_lodBias = 0.0f;
  float u_ditherScale = 0.0f;
  vec4 u_texSize = {};
  vec4 u_cubic = {};
  vec4 u_dstXform = {};
  const ImageColorUniforms* color = &NO_IMAGE_COLOR_UNIFORMS; // never null

  static constexpr size_t HEAD = offsetof(image::FragmentUBO, u_xform);

  void setHead(const image::FragmentUBO& block) { memcpy(static_cast<void*>(this), &block, HEAD); }
  auto whole() const -> image::FragmentUBO {
    image::FragmentUBO block;
    memcpy(static_cast<void*>(&block), this, HEAD);
    memcpy(static_cast<void*>(&block.u_xform), color, sizeof(ImageColorUniforms));
    return block;
  }
  auto operator==(const ImageUniforms& other) const -> bool {
    return memcmp(this, &other, HEAD) == 0 && (color == other.color || memcmp(color, other.color, sizeof(ImageColorUniforms)) == 0);
  }
};
static_assert(offsetof(ImageUniforms, color) == ImageUniforms::HEAD && sizeof(image::FragmentUBO) == ImageUniforms::HEAD + sizeof(ImageColorUniforms));
static_assert(offsetof(ImageColorUniforms, u_cf) == offsetof(image::FragmentUBO, u_cf) - ImageUniforms::HEAD);
// Compared and copied as bytes: none of them are padding.
static_assert(std::is_trivially_copyable_v<image::FragmentUBO> && sizeof(ImageColorUniforms) == 7 * sizeof(vec4) + 4 * sizeof(int32_t) + 20 * sizeof(vec4));

/// Textured quad: images, layer composites, backdrops, dst-read (advanced blend) composites.
struct ImageContents {
  static constexpr CommandType TYPE = CommandType::Image;
  using Instance = image::Instance;
  Arc<Texture> s_texture;
  Arc<Sampler> s_sampler;
  Arc<Texture> s_mask; // optional
  Arc<Texture> s_dst;  // optional, IMG_DST_READ
  image::VertexUBO vertex_ubo = {};
  ImageUniforms fragment_ubo;

  /// Whether the draw is one sample a pixel and nothing more: what image_plain.frag.hlsl draws.
  auto isPlain(std::span<const Instance> instances) const -> bool {
    if ((fragment_ubo.u_flags & ~(IMG_CLAMP | IMG_OPAQUE)) != 0 || fragment_ubo.u_ditherScale != 0.0f) return false;
    for (const int32_t type : fragment_ubo.color->u_cf.types) {
      if (type != CF_NONE) return false;
    }
    // A negative radius: whole pixels, no edge to evaluate (image::Instance::a_clip).
    return std::all_of(instances.begin(), instances.end(), [](const Instance& instance) { return instance.a_rounding.x < 0.0f; });
  }

  void render(ContextPrivate* context, PassBinder& render_pass, const vec4& rt_matrix, const ColorAttachmentDesc& color_desc, UniformWriter& uniforms, TransientBuffer& vertex_buffer, std::span<const Instance> instances, const BufferView& uploaded) const {
    const bool plain = context->getProgramImagePlain() && isPlain(instances);
    render_pass.setPipeline(context->getPipelineCache().getPipeline(RenderPipelineDesc {
        .program = plain ? context->getProgramImagePlain() : context->getProgramImage(),
        .color_desc = color_desc,
        .primitive_mode = PrimitiveMode::Triangle,
    }));
    render_pass.bindTexture(image::s_texture, s_texture);
    render_pass.bindSampler(image::s_texture, s_sampler ? s_sampler : context->getSampler(FilterMode::Linear));
    if (plain) {
      render_pass.bindUniform(image::Vertex_UBO, uniforms.vertex(withRt(vertex_ubo, rt_matrix)));
      render_pass.bindUniform(image::Fragment_UBO, uniforms.fragment(fragment_ubo.whole()));
      drawInstances(render_pass, vertex_buffer, instances, uploaded);
      return;
    }
    render_pass.bindTexture(image::s_mask, s_mask ? s_mask : context->getDummyTexture(), context->getSampler(FilterMode::Linear));
    render_pass.bindTexture(image::s_dst, s_dst ? s_dst : context->getDummyTexture());
    render_pass.bindSampler(image::s_dst, context->getSampler(FilterMode::Nearest));
    render_pass.bindUniform(image::Vertex_UBO, uniforms.vertex(withRt(vertex_ubo, rt_matrix)));
    render_pass.bindUniform(image::Fragment_UBO, uniforms.fragment(fragment_ubo.whole()));
    drawInstances(render_pass, vertex_buffer, instances, uploaded);
  }
};

/// Analytic Gaussian rounded-rect shadows and blur mask filters.
struct ShadowContents {
  static constexpr CommandType TYPE = CommandType::Shadow;
  using Instance = shadow::Instance;
  Arc<Texture> s_mask; // optional
  shadow::VertexUBO vertex_ubo = {};
  shadow::FragmentUBO fragment_ubo = {};

  void render(ContextPrivate* context, PassBinder& render_pass, const vec4& rt_matrix, const ColorAttachmentDesc& color_desc, UniformWriter& uniforms, TransientBuffer& vertex_buffer, std::span<const Instance> instances, const BufferView& uploaded) const {
    render_pass.setPipeline(context->getPipelineCache().getPipeline(RenderPipelineDesc {
        .program = context->getProgramShadow(),
        .color_desc = color_desc,
        .primitive_mode = PrimitiveMode::Triangle,
    }));
    render_pass.bindTexture(shadow::s_mask, s_mask ? s_mask : context->getDummyTexture(), context->getSampler(FilterMode::Linear));
    render_pass.bindUniform(shadow::Vertex_UBO, uniforms.vertex(withRt(vertex_ubo, rt_matrix)));
    render_pass.bindUniform(shadow::Fragment_UBO, uniforms.fragment(fragment_ubo));
    drawInstances(render_pass, vertex_buffer, instances, uploaded);
  }
};

/// A path draw is many instances (one per tile): the command carries a range of
/// CanvasPrivate::path_instances instead of a single instance. The transform members only
/// exist for the code that reads a command's transform; path tiles are in device space.
struct PathSpan {
  vec3 a_transform0 {1.0f, 0.0f, 0.0f};
  vec3 a_transform1 {0.0f, 1.0f, 0.0f};
  uint32_t first = 0; // range of PathFrame::draws
  uint32_t count = 0;
  uint32_t inst_first = 0; // range of PathFrame::instances, known once the paths are
  uint32_t inst_count = 0; // resolved (see resolvePaths)
};

/// Analytic-coverage path tiles (see src/path_raster.hpp).
struct PathContents {
  static constexpr CommandType TYPE = CommandType::Path;
  using Instance = path::Instance;
  Arc<Texture> s_segments;
  Arc<Texture> s_mask;    // optional
  Arc<Texture> s_texture; // optional, FM_TEXTURE
  Arc<Sampler> s_sampler;
  /// Dual-source variant of the program, like SdfColorContents::dual_source.
  bool dual_source = false;
  path::VertexUBO vertex_ubo = {};
  path::FragmentUBO fragment_ubo = {};

  void render(ContextPrivate* context, PassBinder& render_pass, const vec4& rt_matrix, const ColorAttachmentDesc& color_desc, UniformWriter& uniforms, TransientBuffer& vertex_buffer, std::span<const Instance> instances, const BufferView& uploaded) const {
    if (instances.empty() || !s_segments) return;
    render_pass.setPipeline(context->getPipelineCache().getPipeline(RenderPipelineDesc {
        .program = dual_source ? context->getProgramPathDual() : context->getProgramPath(),
        .color_desc = color_desc,
        .primitive_mode = PrimitiveMode::Triangle,
    }));
    render_pass.bindSampler(path::s_segments, context->getSampler(FilterMode::Nearest));
    render_pass.bindTexture(path::s_segments, s_segments);
    render_pass.bindTexture(path::s_mask, s_mask ? s_mask : context->getDummyTexture(), context->getSampler(FilterMode::Linear));
    render_pass.bindSampler(path::s_texture, s_sampler ? s_sampler : context->getSampler(FilterMode::Linear));
    render_pass.bindTexture(path::s_texture, s_texture ? s_texture : context->getDummyTexture());
    render_pass.bindUniform(path::Vertex_UBO, uniforms.vertex(withRt(vertex_ubo, rt_matrix)));
    render_pass.bindUniform(path::Fragment_UBO, uniforms.fragment(fragment_ubo));
    drawInstances(render_pass, vertex_buffer, instances, uploaded);
  }
};

/// The alpha glyphs of one text draw are one command: its instances are a range of
/// CanvasPrivate::glyph_instances. A command is the better part of a kilobyte, and a page of
/// text is thousands of glyphs that differ in nothing a command stores but the instance.
/// The transform is the run's (the glyphs only differ by a translation); it is what the clip
/// code reads to see how the draw is turned against a mask.
struct GlyphRun {
  vec3 a_transform0 {1.0f, 0.0f, 0.0f};
  vec3 a_transform1 {0.0f, 1.0f, 0.0f};
  uint32_t first = 0;
  uint32_t count = 0;
};

/// What a path batch stores per run of commands instead of copies of their instances.
struct PathRange {
  uint32_t first = 0;
  uint32_t count = 0;
};

using CommandInstance = std::variant<font_alpha::Instance, sdf_color::Instance, sdf_border::Instance, sdf_texture::Instance, image::Instance, shadow::Instance, PathSpan, GlyphRun>;

struct Layer;

/// What every command has, whatever it draws. The rest - the textures and uniforms of its
/// kind of draw - follows it in a TypedCommand: a rectangle does not carry the room an image
/// needs. `type` says which TypedCommand it is (see contentsOf, visitContents).
struct DrawCommand {
  CommandType type;
  BlendMode blend_mode = BlendMode::SrcOver;
  BoundingBox bounds;
  BoundingBox clip_bounds;
  Scissor scissor;
  ClipSpan clip;
  /// The command writes every pixel its quad reaches, covered or not (a Src fill without
  /// blending, see drawReplacingRect): its scissor is part of its shape, and a batch may not
  /// draw it under any other.
  bool exact_scissor = false;
  /// The instance cuts itself to the scissor (narrowToScissor): it changes no pixel outside
  /// it under any scissor that holds it, and may be drawn in a batch with a wider one.
  bool clips_itself = false;
  /// More than 0 for an upright rect: how far inside its bounds the pixels it can change
  /// end (see writeReach). Its bounds are those of the rect and two pixels more; a rounded
  /// one reaches a pixel past its sides.
  float reach_inset = 0.0f;
  CommandInstance instance;
  /// Composite of a filtered layer: the texture and uv are only known once the filter graph
  /// has run, so they are patched in at encode time (see resolveDeferredComposite).
  Layer* deferred_filter = nullptr;

  DrawCommand(CommandType type_in, BlendMode blend_mode_in) : type(type_in), blend_mode(blend_mode_in) {}

  // Commands live in a StableList and are referred to by address.
  DrawCommand(const DrawCommand&) = delete;
  auto operator=(const DrawCommand&) -> DrawCommand& = delete;
};

template<class CONTENTS>
struct TypedCommand : DrawCommand {
  CONTENTS contents;

  explicit TypedCommand(BlendMode blend_mode_in) : DrawCommand(CONTENTS::TYPE, blend_mode_in) {}
};

/// The contents of a command known to be of the kind CONTENTS (cmd.type == CONTENTS::TYPE).
template<class CONTENTS>
auto contentsOf(DrawCommand& cmd) -> CONTENTS& {
  return static_cast<TypedCommand<CONTENTS>&>(cmd).contents;
}

template<class CONTENTS>
auto contentsOf(const DrawCommand& cmd) -> const CONTENTS& {
  return static_cast<const TypedCommand<CONTENTS>&>(cmd).contents;
}

/// Calls `f` with the contents of the command, as the type they are.
template<class COMMAND, class F>
auto visitContents(COMMAND& cmd, F&& f) -> decltype(auto) {
  switch (cmd.type) {
    case CommandType::SdfColor: return f(contentsOf<SdfColorContents>(cmd));
    case CommandType::SdfBorder: return f(contentsOf<SdfBorderContents>(cmd));
    case CommandType::SdfTexture: return f(contentsOf<SdfTextureContents>(cmd));
    case CommandType::Image: return f(contentsOf<ImageContents>(cmd));
    case CommandType::Shadow: return f(contentsOf<ShadowContents>(cmd));
    case CommandType::Path: return f(contentsOf<PathContents>(cmd));
    default: return f(contentsOf<FontAlphaContents>(cmd));
  }
}

/// A batch owns nothing: it draws with the contents and the clip of the command that opened
/// it, and its instances are a range of CanvasPrivate::batch_instances.
/// A rect of whole device pixels: [x0, x1) x [y0, y1).
struct PixelRect {
  int32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;

  auto empty() const -> bool {
    return x1 <= x0 || y1 <= y0;
  }
  auto contains(const PixelRect& o) const -> bool {
    return x0 <= o.x0 && y0 <= o.y0 && x1 >= o.x1 && y1 >= o.y1;
  }
  auto intersect(const PixelRect& o) const -> PixelRect {
    return {std::max(x0, o.x0), std::max(y0, o.y0), std::min(x1, o.x1), std::min(y1, o.y1)};
  }
  /// The smallest rect that holds both.
  auto join(const PixelRect& o) const -> PixelRect {
    return {std::min(x0, o.x0), std::min(y0, o.y0), std::max(x1, o.x1), std::max(y1, o.y1)};
  }
};

struct CommandBatch {
  CommandType type = CommandType::FontAlpha;
  BlendMode blend_mode = BlendMode::SrcOver;
  BoundingBox clip_bounds;
  /// The pixels its commands can change, were there no scissor (writeReach).
  PixelRect reach;
  Scissor scissor;
  const DrawCommand* proto = nullptr;
  uint32_t data_first = 0;
  uint32_t data_bytes = 0; // room, counted before anything is written
  uint32_t data_used = 0;  // what was written (consecutive path ranges merge)
  /// Where the instances are on the GPU (uploadBatchInstances); empty for a path batch,
  /// whose data is ranges of the path frame's instances, and for one too big to send whole.
  BufferView uploaded;
};

/// What has been drawn where, for buildBatches: for a rect of pixels, the highest `order` of
/// the draws that share a pixel with it.
///
/// The surface is cut into cells. A cell knows the draws that reach into it by their rects, so
/// two draws in one cell that do not touch are not taken for an overlap (the slots of an
/// inventory, the rows of a list, the glyphs of two lines). A draw that covers the whole cell
/// needs no rect: it raises the `floor` of the cell, the order everything in it is above.
///
/// What it costs is kept near that of a number per cell, which is all most cells need:
/// - The floor and the highest order of a cell are two plain arrays. A cell where nothing is
///   above the floor - empty, covered, or below what the draw has met already - is a load
///   and a comparison, and the cells a large draw covers are a run of them.
/// - The rects of a cell are one cache line, compared with a rect as a whole (see atLeast),
///   and only looked at where something is above the floor.
/// - A cell where draws lie across each other (more than a badge on a corner does), or that
///   holds more than MOST_RECTS, is `crowded`: from there on it is a floor and no more. That
///   is a heap of overlapping draws, where telling them apart costs more than it finds; it
///   errs on the side of an overlap. So does a segment whose draws share no batches (`coarse`).
/// - A draw that lies in the one before it, or covers it, does not get to the cells at all
///   (see highestOrder and add): every draw but the first of a widget drawn back to front.
/// Nothing is allocated once a surface of the size has been seen, and a reset clears the rows
/// that were drawn into.
struct BatchGrid {
  static constexpr uint32_t DEFAULT_CELL_SIZE = 32;
  static constexpr uint32_t MAX_CELL_SIZE = 1u << 14;
  static constexpr uint32_t MAX_CELLS = 512 * 512;
  static constexpr uint32_t MOST_RECTS = 8;
  static constexpr int32_t ACROSS = 3;      // units two rects share each way, to lie across each other
  static constexpr uint8_t MOST_ACROSS = 2; // draws of a cell that may, before it is crowded

  /// The rects of a cell: the parts of the draws inside it, from the corner of the cell, in
  /// `unit` pixels (one, unless the cells are larger than seven bits count: then rounded
  /// out). Each side of all eight is one 64 bit word, a byte a rect, so that a rect is
  /// compared with all of them in a few instructions and no branch. One that is not in use
  /// is empty (x0 = MOST_UNITS, x1 = 0): it meets no rect, and any rect holds it.
  struct alignas(64) Block {
    uint64_t x0, y0, x1, y1;
    uint32_t order[MOST_RECTS];
  };
  static_assert(sizeof(Block) == 64 && MOST_RECTS == 8);
  static constexpr uint32_t MOST_UNITS = 127; // a side of a cell, in units
  static constexpr uint64_t HIGH_BITS = 0x8080808080808080ull;
  static constexpr uint64_t EVERY_BYTE = 0x0101010101010101ull;

  /// The high bit of every byte of `a` that is at least the same byte of `b`; all bytes are
  /// MOST_UNITS at most, so a byte with its high bit set never borrows from the next.
  static auto atLeast(uint64_t a, uint64_t b) -> uint64_t {
    return ((a | HIGH_BITS) - b) & HIGH_BITS;
  }

  std::vector<uint32_t> floors; // a cell: everything in it is above this
  std::vector<uint32_t> tops;   // a cell: the highest order in it; its rects count if above the floor
  std::vector<uint8_t> crowded; // a cell: its draws that lie across another; at MOST_ACROSS it is a floor and no more
  std::unique_ptr<Block[]> blocks;
  size_t blocks_size = 0;
  uint32_t cols = 0;
  uint32_t rows = 0;
  int32_t width = 0;
  int32_t height = 0;
  int32_t used_r0 = 0, used_r1 = -1; // the rows drawn into since the reset
  /// Every cell is taken for crowded from here on (see buildBatches: set while the draws
  /// of a segment have nothing to share a batch with, and there is nothing to sort out).
  bool coarse = false;
  /// The draw put down last, which is not in the cells yet (see add).
  PixelRect last;
  uint32_t last_order = 0;                // 0: none
  uint32_t cell_size = DEFAULT_CELL_SIZE; // as asked for (setCellSize)
  int32_t size = DEFAULT_CELL_SIZE;       // as used: doubled until a surface is MAX_CELLS at most
  int32_t size_shift = 5;                 // its log2 when it is a power of two, or -1
  int32_t unit_shift = 0;                 // log2 of the pixels a unit is
  uint32_t units = DEFAULT_CELL_SIZE;     // the side of a cell, in units

  void setCellSize(uint32_t asked) {
    cell_size = std::clamp<uint32_t>(asked, 1, MAX_CELL_SIZE);
  }

  void reset(uint32_t surface_w, uint32_t surface_h) {
    uint64_t s = cell_size;
    while (((surface_w + s - 1) / s) * ((surface_h + s - 1) / s) > MAX_CELLS) {
      s *= 2;
    }
    size = static_cast<int32_t>(s);
    size_shift = std::has_single_bit(s) ? std::countr_zero(s) : -1;
    unit_shift = 0;
    // (rounded up: the far side of a rect in a cell is)
    while (((s + (uint64_t {1} << unit_shift) - 1) >> unit_shift) > MOST_UNITS) {
      unit_shift++;
    }
    units = static_cast<uint32_t>((s + (uint64_t {1} << unit_shift) - 1) >> unit_shift);
    const uint32_t new_cols = static_cast<uint32_t>((surface_w + s - 1) / s);
    const uint32_t new_rows = static_cast<uint32_t>((surface_h + s - 1) / s);
    width = static_cast<int32_t>(surface_w);
    height = static_cast<int32_t>(surface_h);
    if (new_cols != cols || new_rows != rows) {
      cols = new_cols;
      rows = new_rows;
      const size_t count = static_cast<size_t>(cols) * rows;
      floors.assign(count, 0);
      tops.assign(count, 0);
      crowded.assign(count, 0);
      if (count > blocks_size) {
        // Not filled: a block is set up when the first rect of its cell is put down.
        blocks = std::make_unique_for_overwrite<Block[]>(count);
        blocks_size = count;
      }
    } else if (used_r1 >= used_r0) {
      const auto first = static_cast<ptrdiff_t>(static_cast<size_t>(used_r0) * cols);
      const auto end = static_cast<ptrdiff_t>(static_cast<size_t>(used_r1 + 1) * cols);
      std::fill(floors.begin() + first, floors.begin() + end, 0u);
      std::fill(tops.begin() + first, tops.begin() + end, 0u);
      std::fill(crowded.begin() + first, crowded.begin() + end, uint8_t {0});
    }
    used_r0 = static_cast<int32_t>(rows);
    used_r1 = -1;
    last_order = 0;
    coarse = false;
  }

  /// The highest order of the draws put down so far that share a pixel with `rect` (or of
  /// a draw the grid cannot tell apart from one); 0 if there is none.
  ///
  /// A draw inside the last one is above it and needs no look at the cells: nothing it
  /// shares a pixel with is above the last draw, which shares that pixel too.
  auto highestOrder(PixelRect rect) const -> uint32_t {
    if (cols == 0 || rows == 0) return 0;
    const PixelRect r = onSurface(rect);
    uint32_t best = 0;
    if (last_order != 0) {
      if (last.contains(r)) return last_order;
      // (As the cells would see it: in units, where two rects a pixel apart may meet.)
      const int32_t more = 2 * ((1 << unit_shift) - 1);
      if (r.x0 - more < last.x1 && last.x0 < r.x1 + more && r.y0 - more < last.y1 && last.y0 < r.y1 + more) {
        best = last_order;
      }
    }
    const Cells cells(*this, r);
    if (!cells.covers()) {
      for (int32_t row = cells.r0; row <= cells.r1; ++row) {
        for (size_t cell = static_cast<size_t>(row) * cols + static_cast<size_t>(cells.c0), end = cell + static_cast<size_t>(cells.c1 - cells.c0); cell <= end; ++cell) {
          best = std::max(best, floors[cell]);
          if (tops[cell] > best) best = lookInto(cell, r, static_cast<int32_t>(cell - static_cast<size_t>(row) * cols), row, best);
        }
      }
      return best;
    }
    for (int32_t row = cells.r0; row <= cells.r1; ++row) {
      const size_t line = static_cast<size_t>(row) * cols;
      const uint32_t* const floor_line = floors.data() + line;
      const uint32_t* const top_line = tops.data() + line;
      const auto look = [&](int32_t col) {
        best = std::max(best, floor_line[col]);
        if (top_line[col] > best) best = lookInto(line + static_cast<size_t>(col), r, col, row, best);
      };
      const int32_t from = cells.from(row), to = cells.to(row);
      for (int32_t col = cells.c0; col < from; ++col) look(col);
      // Every rect of a cell that is covered is in the rect: its top says it all.
      uint32_t run = 0;
      for (int32_t col = from; col < to; ++col) run = std::max(run, top_line[col]);
      best = std::max(best, run);
      for (int32_t col = to; col <= cells.c1; ++col) look(col);
    }
    return best;
  }

  /// Puts a draw down: the pixels it can change and `order` (> 0), where it is drawn - which
  /// is not below highestOrder(rect): a draw is never put under one it shares a pixel with,
  /// and the grid counts on it.
  ///
  /// It is kept aside until the next one comes. One that covers it stands for it, and it
  /// never gets to the cells: the frame of a slot for its background, a border for what it
  /// is around.
  void add(PixelRect rect, uint32_t order) {
    if (cols == 0 || rows == 0) return;
    const PixelRect r = onSurface(rect);
    if (last_order != 0 && !r.contains(last)) put(last, last_order);
    last = r;
    last_order = order;
  }

private:
  /// What lies off the surface is kept as the pixels at its edge: a draw off the surface
  /// changes nothing, and one that only seems to be is still in order.
  auto onSurface(PixelRect rect) const -> PixelRect {
    PixelRect r;
    r.x0 = std::clamp(rect.x0, 0, width - 1);
    r.y0 = std::clamp(rect.y0, 0, height - 1);
    r.x1 = std::clamp(rect.x1, r.x0 + 1, width);
    r.y1 = std::clamp(rect.y1, r.y0 + 1, height);
    return r;
  }

  /// A pixel boundary (>= 0) as a cell: a shift for the cells of every size but an odd one
  /// asked for, where a division would cost more than the rest of the look into a cell.
  auto cellOf(int32_t v) const -> int32_t {
    return size_shift >= 0 ? v >> size_shift : v / size;
  }

  /// The cells a rect touches (c0..c1, r0..r1, inclusive) and, for one that is more than two
  /// cells across, the block of them it covers (a run of every row from fr0 to fr1, the
  /// ends not included; the last cells of a surface end with it). The cells of a smaller one
  /// are each looked at alone, which is right for one that happens to be covered too.
  struct Cells {
    int32_t c0, c1, r0, r1;
    int32_t fc0, fc1, fr0 = 0, fr1 = 0;

    Cells(const BatchGrid& g, const PixelRect& r) {
      c0 = g.cellOf(r.x0);
      c1 = g.cellOf(r.x1 - 1);
      r0 = g.cellOf(r.y0);
      r1 = g.cellOf(r.y1 - 1);
      fc0 = fc1 = c1 + 1;
      if (c1 - c0 < 2) return;
      const int32_t s = g.size;
      const int32_t first = g.cellOf(r.x0 + s - 1);
      const int32_t end = r.x1 >= g.width ? static_cast<int32_t>(g.cols) : g.cellOf(r.x1);
      if (first >= end) return;
      fc0 = first;
      fc1 = end;
      fr0 = g.cellOf(r.y0 + s - 1);
      fr1 = r.y1 >= g.height ? static_cast<int32_t>(g.rows) : g.cellOf(r.y1);
    }
    /// There is a block of covered cells.
    auto covers() const -> bool {
      return fr0 < fr1;
    }
    /// The run of covered cells of a row, [from, to): empty, at the end of the row, if none.
    auto from(int32_t row) const -> int32_t {
      return row >= fr0 && row < fr1 ? fc0 : c1 + 1;
    }
    auto to(int32_t row) const -> int32_t {
      return row >= fr0 && row < fr1 ? fc1 : c1 + 1;
    }
  };

  /// The part of a rect inside a cell, each side in every byte of a word (see Block).
  struct Part {
    uint64_t x0, y0, x1, y1;
    bool whole; // the cell, all of it
    bool deep;  // more than twice ACROSS each way

    Part(const BatchGrid& g, const PixelRect& r, int32_t col, int32_t row) {
      const int32_t s = g.size, q = g.unit_shift, up = (1 << q) - 1;
      const int32_t x = col * s, y = row * s;
      const auto low_x = static_cast<uint32_t>(std::max(r.x0 - x, 0) >> q), low_y = static_cast<uint32_t>(std::max(r.y0 - y, 0) >> q);
      const auto high_x = static_cast<uint32_t>((std::min(r.x1 - x, s) + up) >> q), high_y = static_cast<uint32_t>((std::min(r.y1 - y, s) + up) >> q);
      x0 = low_x * EVERY_BYTE;
      y0 = low_y * EVERY_BYTE;
      x1 = high_x * EVERY_BYTE;
      y1 = high_y * EVERY_BYTE;
      whole = (low_x | low_y) == 0 && high_x == g.units && high_y == g.units;
      deep = high_x > low_x + 2 * ACROSS && high_y > low_y + 2 * ACROSS;
    }
  };

  /// `best`, or the highest order of the rects of the cell that share a pixel with `r`.
  auto lookInto(size_t cell, const PixelRect& r, int32_t col, int32_t row, uint32_t best) const -> uint32_t {
    const Part part(*this, r, col, row);
    if (part.whole) return tops[cell];
    const Block& b = blocks[cell];
    // b.x0 < x1 and x0 < b.x1, and the same down: for every rect of the cell.
    uint64_t meets = atLeast(part.x1 - EVERY_BYTE, b.x0) & atLeast(b.x1, part.x0 + EVERY_BYTE) & atLeast(part.y1 - EVERY_BYTE, b.y0) &
                     atLeast(b.y1, part.y0 + EVERY_BYTE);
    for (; meets != 0; meets &= meets - 1) {
      best = std::max(best, b.order[std::countr_zero(meets) >> 3]);
    }
    return best;
  }

  /// Puts a draw into the cells (see add).
  void put(const PixelRect& r, uint32_t order) {
    const Cells cells(*this, r);
    used_r0 = std::min(used_r0, cells.r0);
    used_r1 = std::max(used_r1, cells.r1);
    if (!cells.covers()) {
      for (int32_t row = cells.r0; row <= cells.r1; ++row) {
        for (int32_t col = cells.c0; col <= cells.c1; ++col) {
          const size_t cell = static_cast<size_t>(row) * cols + static_cast<size_t>(col);
          if (order <= floors[cell]) continue;
          if (crowded[cell] >= MOST_ACROSS || coarse) {
            floors[cell] = tops[cell] = std::max(tops[cell], order);
            crowded[cell] = MOST_ACROSS;
          } else {
            putInto(cell, r, col, row, order);
          }
        }
      }
      return;
    }
    for (int32_t row = cells.r0; row <= cells.r1; ++row) {
      const size_t line = static_cast<size_t>(row) * cols;
      uint32_t* const floor_line = floors.data() + line;
      uint32_t* const top_line = tops.data() + line;
      const auto mark = [&](int32_t col) {
        const uint32_t floor = floor_line[col];
        if (order <= floor) return;
        if (crowded[line + static_cast<size_t>(col)] >= MOST_ACROSS || coarse) {
          floor_line[col] = top_line[col] = std::max(top_line[col], order);
          crowded[line + static_cast<size_t>(col)] = MOST_ACROSS;
          return;
        }
        putInto(line + static_cast<size_t>(col), r, col, row, order);
      };
      const int32_t from = cells.from(row), to = cells.to(row);
      for (int32_t col = cells.c0; col < from; ++col) mark(col);
      // Nothing in a covered cell is above the draw: it is the floor and the top of it.
      std::fill(floor_line + from, floor_line + to, order);
      std::fill(top_line + from, top_line + to, order);
      for (int32_t col = to; col <= cells.c1; ++col) mark(col);
    }
  }

  /// Puts a draw into a cell that it is above the floor of, and that is not crowded.
  void putInto(size_t cell, const PixelRect& r, int32_t col, int32_t row, uint32_t order) {
    const Part part(*this, r, col, row);
    if (part.whole) {
      floors[cell] = tops[cell] = order;
      return;
    }
    const uint32_t floor = floors[cell], top = tops[cell];
    Block& b = blocks[cell];
    constexpr uint64_t FIRST = 0xFF;
    if (top <= floor) {
      // No rect above the floor: whatever the block holds is of no use, and this is its first.
      b.x0 = (MOST_UNITS * EVERY_BYTE & ~FIRST) | (part.x0 & FIRST);
      b.y0 = (MOST_UNITS * EVERY_BYTE & ~FIRST) | (part.y0 & FIRST);
      b.x1 = part.x1 & FIRST;
      b.y1 = part.y1 & FIRST;
      b.order[0] = order;
      tops[cell] = order;
      return;
    }
    // A rect inside one of the same order says nothing new. (None it is inside of is above
    // it, see add.)
    const uint64_t inside = atLeast(part.x0, b.x0) & atLeast(part.y0, b.y0) & atLeast(b.x1, part.x1) & atLeast(b.y1, part.y1);
    for (uint64_t holds = inside; holds != 0; holds &= holds - 1) {
      if (b.order[std::countr_zero(holds) >> 3] == order) return;
    }
    // It stands for the rects it holds, none of which is above it: they are let go. (It
    // holds the empty ones too.)
    const uint64_t room = atLeast(b.x0, part.x0) & atLeast(b.y0, part.y0) & atLeast(part.x1, b.x1) & atLeast(part.y1, b.y1);
    // One that lies across another - not in it, not around it, and by more than the edge
    // that neighbours in a layout may share - is part of a heap, and so is one more than
    // there is room for: the cell is crowded.
    uint64_t across = 0;
    if (part.deep) {
      across = atLeast(part.x1 - (ACROSS + 1) * EVERY_BYTE, b.x0) & atLeast(b.x1, part.x0 + (ACROSS + 1) * EVERY_BYTE) &
               atLeast(part.y1 - (ACROSS + 1) * EVERY_BYTE, b.y0) & atLeast(b.y1, part.y0 + (ACROSS + 1) * EVERY_BYTE) & ~inside & ~room;
    }
    if (across != 0) crowded[cell]++;
    if (crowded[cell] >= MOST_ACROSS || room == 0) {
      floors[cell] = tops[cell] = std::max(top, order);
      crowded[cell] = MOST_ACROSS;
      return;
    }
    const uint64_t bytes = (room >> 7) * 0xFF;
    const uint32_t shift = static_cast<uint32_t>(std::countr_zero(room)) & ~7u;
    const uint64_t keep = ~bytes | (FIRST << shift), gone = bytes & ~(FIRST << shift);
    b.x0 = ((b.x0 & keep) | (gone & MOST_UNITS * EVERY_BYTE)) ^ ((b.x0 ^ part.x0) & (FIRST << shift));
    b.y0 = ((b.y0 & keep) | (gone & MOST_UNITS * EVERY_BYTE)) ^ ((b.y0 ^ part.y0) & (FIRST << shift));
    b.x1 = (b.x1 & keep) ^ ((b.x1 ^ part.x1) & (FIRST << shift));
    b.y1 = (b.y1 & keep) ^ ((b.y1 ^ part.y1) & (FIRST << shift));
    b.order[shift >> 3] = order;
    tops[cell] = std::max(top, order);
  }
};

struct CanvasState {
  Layer* layer = nullptr; // render target of draws
  Matrix2D matrix;
  // The clip masks in effect: the top of CanvasPrivate::clip_stack. A state is a few plain
  // numbers, so save() copies no list.
  uint32_t clip_first = 0;
  uint32_t clip_count = 0;
  // No clip: more than any surface (a scissor has 16 bits). computeClipBounds() cuts it to the
  // surface and the layer.
  Rect clip_rect {0.0f, 0.0f, 65536.0f, 65536.0f};
  // What Canvas::limitHeadroom narrowed pictures to, as a multiple of SDR white; 0 for no limit
  // beyond the surface's own (SurfaceProps::hdr_headroom).
  float headroom_limit = 0.0f;
};

/// Copies a region of the owning layer into `dst` before the segment's pass (dst reads).
struct DstCopyOp {
  Arc<Texture> dst;
  fx::FRect rect; // device px; dst texel (0, 0) == rect.l, rect.t
};

/// A run of draws that can be batched and reordered freely within one render pass.
struct Segment {
  static constexpr size_t MAX_DIRTY_RECTS = 64;

  std::vector<Layer*> deps;       // child layers encoded before this pass
  std::vector<DstCopyOp> copies;  // dst copies taken before this pass
  std::vector<DrawCommand*> commands; // in CanvasPrivate::commands

  // Device-space regions this pass writes. A dst copy is taken before the pass, so it may only
  // join a segment that writes nothing under it (see Canvas' readSegment).
  fx::FRect dirty;
  std::vector<fx::FRect> dirty_rects;
  bool dirty_overflow = false; // more regions than MAX_DIRTY_RECTS: treat as "everything"

  void markDirty(const fx::FRect& r) {
    if (r.empty()) return;
    dirty = dirty.join(r);
    if (!dirty_rects.empty()) {
      // Runs of draws over one place (a list row and what is on it) add nothing new.
      const fx::FRect& last = dirty_rects.back();
      if (r.l >= last.l && r.t >= last.t && r.r <= last.r && r.b <= last.b) return;
    }
    if (dirty_rects.size() < MAX_DIRTY_RECTS) {
      dirty_rects.push_back(r);
    } else {
      dirty_overflow = true;
    }
  }

  /// Empties the segment for the next recording; the lists keep their room.
  void reset() {
    deps.clear();
    copies.clear();
    commands.clear();
    dirty = {};
    dirty_rects.clear();
    dirty_overflow = false;
  }

  /// True if nothing this pass writes lies under `region`.
  auto isClearOf(const fx::FRect& region) const -> bool {
    if (dirty.empty() || dirty.intersect(region).empty()) return true;
    if (dirty_overflow) return false;
    for (const fx::FRect& r : dirty_rects) {
      if (!r.intersect(region).empty()) return false;
    }
    return true;
  }
};

/// A render target being recorded: the root (surface) or an offscreen layer. Draws use device
/// coordinates everywhere; a layer only maps them to its own texels.
struct Layer {
  Layer* parent = nullptr;
  bool culled = false;
  bool offscreen = true;
  bool keeps_contents = false;  // offscreen, and not begun transparent: see CanvasPrivate::linear_root
  fx::FRect rect;               // device-space content rect (integer)
  Arc<Texture> texture;
  float ox = 0.0f, oy = 0.0f;   // device coordinate of texel (0, 0)
  PixelFormat format = PixelFormat::R8G8B8A8Unorm;
  std::vector<Segment> segments;
  std::optional<Color> clear_color; // premultiplied, working space
  bool needs_readback = false;      // read by a backdrop or a dst copy while recording

  // Restore-time filter
  Arc<ImageFilter> filter;
  Matrix2D filter_ctm;
  fx::FRect filter_limit;
  /// Device rect the composite draw was recorded for (predicted filter output bounds).
  fx::FRect filter_out_rect;
  /// What the filter graph produced, filled at encode time. The composite draw samples it
  /// directly, so a filtered layer needs no full-size copy of the result.
  fx::FxImage filter_result;

  // Backdrop (initial content)
  bool has_backdrop = false;
  /// The parent already encodes this layer before the pass that reads it (pushLayer): it is
  /// not made a dependency a second time when it ends, whatever became of its backdrop since.
  bool dep_of_parent = false;
  Arc<ImageFilter> backdrop;
  TileMode backdrop_tile = TileMode::Clamp;
  Matrix2D backdrop_ctm;
  bool backdrop_sdr = false;

  Layer() { segments.emplace_back(); }

  /// Back to a new layer, but with the lists of its first segment still allocated: layers
  /// are pooled (CanvasPrivate::layer_pool), so a frame like the last one allocates nothing.
  void recycle() {
    std::vector<Segment> kept = std::move(segments);
    kept.resize(1);
    kept.front().reset();
    *this = Layer(std::move(kept));
  }

private:
  explicit Layer(std::vector<Segment>&& segments_in) : segments(std::move(segments_in)) {}
};

struct SaveRecord {
  CanvasState state;
  Layer* layer = nullptr; // set when this save pushed a layer
  float alpha = 1.0f;
  BlendMode blend_mode = BlendMode::SrcOver;
  Arc<ColorFilter> color_filter;
  bool composite = true; // false: the owner composites the layer itself
};

template<class INSTANCE>
void setTransform(INSTANCE& dst, const Matrix2D& src) {
  dst.a_transform0.x = src.a;
  dst.a_transform0.y = src.c;
  dst.a_transform0.z = src.tx;
  dst.a_transform1.x = src.b;
  dst.a_transform1.y = src.d;
  dst.a_transform1.z = src.ty;
}

template<class INSTANCE>
void setRounding(INSTANCE& dst, const Rounding& src) {
  dst.a_rounding[0] = src.tl;
  dst.a_rounding[1] = src.tr;
  dst.a_rounding[2] = src.bl;
  dst.a_rounding[3] = src.br;
}

template<class INSTANCE>
void setColor(INSTANCE& dst, const Color& src) {
  dst.a_color.r = src.r;
  dst.a_color.g = src.g;
  dst.a_color.b = src.b;
  dst.a_color.a = src.a;
}

/// Contrast of the glyph coverage correction (TextCoverage() in font_alpha.frag.hlsl): Skia's
/// default (SK_GAMMA_CONTRAST), with which regfx_effects_gm's text_contrast scene matches Skia.
constexpr float TEXT_CONTRAST = 0.5f;

class CanvasPrivate final : public ContextClient {
public:
  std::vector<SaveRecord> state_stack;
  CanvasState current_state {};
  /// The clip masks of every state on the stack, the current one's on top (see CanvasState).
  /// A state only ever adds to the end or starts over at the end, and restoring cuts the
  /// stack back to where the restored state ended.
  std::vector<LogicalClipMask> clip_stack;
  /// The fold masks of the clips in clip_stack (LogicalClipMask::fold).
  std::vector<FoldedClip> folded_clips;
  ContextPrivate* context = nullptr;
  /// The device can blend a coverage-sensitive Porter-Duff mode in one pass (see
  /// applyDualSource); otherwise those modes go through two offscreen layers.
  bool dual_source_ok = false;
  bool dual_source_available = false; // the device and the context have it
  Arc<Texture> surface;
  Size surface_size;
  vec4 rt_matrix {};

  // Color management (P5)
  SurfaceProps props;
  ColorSpace working_space;       // space draws blend in
  ColorSpaceXform srgb_to_working;
  bool output_transform = false;  // render in linear F16, encode on the final blit
  /// What the surface shows before it is encoded, with an output transform. Kept for as long as the
  /// canvas is given the same surface: a recording that redraws a part of it goes over the rest, as it
  /// does on a surface drawn into directly, while the encode writes all of the surface again.
  Arc<Texture> linear_root;
  const Texture* linear_root_of = nullptr; // the surface it is of; only compared
  ColorSpace linear_root_space;
  float dither_scale = 1.0f / 255.0f;
  PixelFormat layer_format = PixelFormat::R8G8B8A8Unorm;
  PixelFormat root_format = PixelFormat::R8G8B8A8Unorm;

  std::vector<std::unique_ptr<Layer>> layers;
  /// Layers of earlier recordings, emptied (Layer::recycle), for the next ones.
  std::vector<std::unique_ptr<Layer>> layer_pool;
  Layer* root = nullptr;
  /// Every command recorded since setSurface(), one list per kind (a command is as big as
  /// its kind needs). Segments hold pointers into them: a command is built in place and never
  /// moves, and the chunks stay for the next recording.
  std::tuple<StableList<TypedCommand<FontAlphaContents>>, StableList<TypedCommand<SdfColorContents>>,
             StableList<TypedCommand<SdfBorderContents>>, StableList<TypedCommand<SdfTextureContents>>, StableList<TypedCommand<ImageContents>>,
             StableList<TypedCommand<ShadowContents>>, StableList<TypedCommand<PathContents>>>
      command_lists;
  /// The ends of the uniform blocks of the image commands (see ImageColorUniforms).
  StableList<ImageColorUniforms> image_color_uniforms;

  /// Where a command may point for the end of `block`: the last one handed out if that is
  /// the same, which it is for a run of pictures of one colour space under one filter.
  auto imageColorUniforms(const image::FragmentUBO& block) -> const ImageColorUniforms* {
    const void* const end = &block.u_xform;
    if (!image_color_uniforms.empty() && memcmp(&image_color_uniforms.back(), end, sizeof(ImageColorUniforms)) == 0) {
      return &image_color_uniforms.back();
    }
    ImageColorUniforms& color = image_color_uniforms.emplace_back();
    memcpy(static_cast<void*>(&color), end, sizeof(ImageColorUniforms));
    return &color;
  }

  template<class CONTENTS>
  auto commandList() -> StableList<TypedCommand<CONTENTS>>& {
    return std::get<StableList<TypedCommand<CONTENTS>>>(command_lists);
  }
  /// The clip masks of the recorded commands (see ClipSpan), and the range the last command
  /// that had any was given: a run of draws under one clip shares it.
  std::vector<LogicalClipMask> clip_mask_pool;
  ClipSpan last_clip_span;

  std::vector<CommandBatch> batches;
  /// Scratch of gradientRamp(): the stops of a gradient as the paint draws them.
  std::vector<Color> ramp_colors;
  /// Scissor of each batch in the pass being encoded (empty: the batch draws nothing).
  std::vector<Scissor> pass_scissors;
  UniformWriter uniform_writer;
  /// Bytes that are written before they are read: growing them does not clear them (a
  /// vector would write megabytes of zeros every frame under what is copied in next).
  struct RawBytes {
    std::unique_ptr<uint8_t[]> bytes;
    size_t room = 0;
    auto data() -> uint8_t* { return bytes.get(); }
    auto data() const -> const uint8_t* { return bytes.get(); }
    void resize(size_t size) {
      if (size > room) {
        room = std::max(size, room * 2);
        bytes = std::make_unique_for_overwrite<uint8_t[]>(room);
      }
    }
  };
  /// Instance data of the batches of the segment being encoded, back to back.
  RawBytes batch_instances;
  uint32_t next_clip_mask_id = 1;

  /// What drawImage* use when no paint is given.
  Paint default_image_paint;

  struct GpuMaskRender {
    Arc<Texture> texture;
    int width = 0;
    int height = 0;
    float x_start_local_padded = 0.0f;
    float y_start_local_padded = 0.0f;
    float w_local_padded = 0.0f;
    float h_local_padded = 0.0f;
    Rect rect;
    Rounding rounding;
    Matrix2D transform;
  };
  std::vector<GpuMaskRender> gpu_mask_renders;

  /// Reduced copies of pictures (useReducedCopy) this canvas draws and that have not been made
  /// yet: made in encodeCommands, after the uploads and before the first pass that reads them.
  struct ImageReduction {
    std::shared_ptr<ReducedImage> entry;
    ImageContents contents;
    image::Instance instance;
  };
  std::vector<ImageReduction> image_reductions;

  /// Every path drawn since setSurface() and, once resolved, its tile instances; commands
  /// hold ranges of it (PathSpan). Borrowed from the context while recording (holdPathFrame).
  PathFrame path_frame;
  bool path_frame_held = false;


  /// Drops everything recorded (commands, layers and what they hold on to) and keeps the
  /// memory it was recorded in, within limits, for the next recording.
  void clearRecording() {
    constexpr size_t MOST_CHUNKS_KEPT = 256; // 16384 commands of each kind
    constexpr size_t MOST_LAYERS_KEPT = 64;
    constexpr size_t MOST_COMMANDS_KEPT_PER_LAYER = 16384;
    std::apply([](auto&... list) { (list.clear(MOST_CHUNKS_KEPT), ...); }, command_lists);
    image_color_uniforms.clear(1);
    clip_mask_pool.clear();
    last_clip_span = {};
    pending_fill = {}; // its layer and commands may come back at the same addresses
    batches.clear();
    glyph_instances.clear();
    for (auto& layer : layers) {
      if (layer_pool.size() >= MOST_LAYERS_KEPT ||
          layer->segments.front().commands.capacity() > MOST_COMMANDS_KEPT_PER_LAYER) {
        continue;
      }
      layer->recycle();
      layer_pool.push_back(std::move(layer));
    }
    layers.clear();
    root = nullptr;
    current_state.layer = nullptr;
    clipBoundsChanged();
  }

  auto newLayer() -> Layer* {
    if (layer_pool.empty()) {
      layers.push_back(std::make_unique<Layer>());
    } else {
      layers.push_back(std::move(layer_pool.back()));
      layer_pool.pop_back();
      layers.back()->recycle(); // (again: nothing a stale pointer wrote into it since it was pooled survives)
    }
    return layers.back().get();
  }

  // The clip masks of the current state (see clip_stack).

  auto currentClips() const -> std::span<const LogicalClipMask> {
    return {clip_stack.data() + current_state.clip_first, current_state.clip_count};
  }

  void pushClip(const LogicalClipMask& mask) {
    clip_stack.push_back(mask);
    current_state.clip_count++;
    clip_serial++;
  }

  /// The current state starts over with no masks; those of the saved states stay below.
  void clearClips() {
    current_state.clip_first = static_cast<uint32_t>(clip_stack.size());
    current_state.clip_count = 0;
    clip_serial++;
  }

  auto masksOf(const ClipSpan& span) const -> std::span<const LogicalClipMask> {
    return {clip_mask_pool.data() + span.first, span.count};
  }

  /// A command under construction, at the end of the list of its kind. It becomes part of
  /// the picture with addCommand(), which also takes it back if it is culled; a draw that
  /// gives up on it before that calls dropCommand(). Nothing else may be recorded in between.
  template<class CONTENTS>
  auto newCommand(BlendMode blend_mode) -> TypedCommand<CONTENTS>& {
    return commandList<CONTENTS>().emplace_back(blend_mode);
  }

  void dropCommand(DrawCommand& cmd) {
    visitContents(cmd, [&]<typename CONTENTS>(CONTENTS&) {
      auto& list = commandList<CONTENTS>();
      if (!list.empty() && static_cast<DrawCommand*>(&list.back()) == &cmd) {
        list.pop_back();
      }
    });
  }

  /// The instances of every glyph run recorded since setSurface() (see GlyphRun).
  std::vector<font_alpha::Instance> glyph_instances;

  /// What buildBatches works with. Nothing in it outlives a segment: it is kept for its
  /// memory.
  struct BatchSort {
    /// What sorting needs of a command. The commands of a frame are megabytes recorded a
    /// while ago; each is read once to fill this in, and sorting reads these, side by side.
    struct Key {
      PixelRect reach; // the pixels it can change (writeReach)
      uint32_t state;  // what it is drawn with (drawStateOf)
      uint32_t bytes;  // its instance data (instanceBytes)
      uint32_t batch;  // the batch it went into
      Scissor scissor;
    };
    /// A draw state met in the segment: everything two commands must have in common to
    /// share a batch, but for the scissor (sameDrawState). It is compared once - a command
    /// against the states of its bucket - and is a number from then on.
    struct State {
      uint64_t hash;
      const DrawCommand* first; // the first command that had it
      int32_t next;             // the state before it in the bucket
    };
    static constexpr size_t BUCKETS = 1024;

    std::vector<Key> keys;        // by command
    std::vector<State> states;
    std::vector<int32_t> buckets; // the last state of each bucket (drawStateHash), or -1

    /// The batches of every state, a list from the one drawn last to the one drawn first.
    std::vector<int32_t> last_batch;  // by state: the head of its list, or -1
    std::vector<int32_t> batch_below; // by batch: the one of its state drawn before it
    std::vector<int32_t> batch_above; // by batch: the one drawn after it

    /// mergeBatches: by place in the drawing order, the next batch of the same state drawn
    /// after it and the batch it went into (-1: none), and the places of the batches of
    /// one state.
    std::vector<int32_t> next_same;
    std::vector<int32_t> merged_into;
    std::vector<int32_t> places;
    /// The commands of every batch, a list: its first by place, the next one by command.
    std::vector<int32_t> first_command;
    std::vector<int32_t> next_command;

    /// Where every batch is drawn (batchOrder) and how many batches each level has.
    std::vector<uint32_t> orders; // by batch
    std::vector<uint32_t> level_sizes;
    /// Room to put the batches in the order of their levels. Once they are (`moved`),
    /// `orders` says where each went instead: see batchOf.
    std::vector<CommandBatch> in_order;
    bool moved = false;

    BatchGrid grid;
  };
  BatchSort sort;

  CanvasPrivate() {
    default_image_paint.color = RG_WHITE;
  }

  auto isGl() const -> bool {
    if (!context) return false;
    const BackendType t = context->getDevice()->getBackendType();
    return t == BackendType::OpenGL || t == BackendType::OpenGLES;
  }

  void resetLayers() {
    clearRecording();
    state_stack.clear();
    root = newLayer();
    root->offscreen = false;
    root->rect = {0.0f, 0.0f, static_cast<float>(surface_size.width), static_cast<float>(surface_size.height)};
    root->format = root_format;
    current_state.layer = root;
    clipBoundsChanged();
  }

  /// What SDR white is written as on a linear surface.
  auto linearWhiteScale() const -> float {
    return props.sdr_white_nits / std::max(props.linear_white_nits, 1.0f);
  }

  void configureColor() {
    const PixelFormat fmt = surface ? surface->getDesc().pixel_format : PixelFormat::R8G8B8A8Unorm;
    const bool srgb_format = fmt == PixelFormat::R8G8B8A8UnormSrgb || fmt == PixelFormat::B8G8R8A8UnormSrgb;
    const bool float_format = fmt == PixelFormat::R16G16B16A16Float || fmt == PixelFormat::R32G32B32A32Float;
    const ColorSpace& cs = props.color_space;

    // HDR transfers cannot be blended in: render linear and encode on the final blit. Linear
    // float surfaces (scRGB) need it too when SDR white is not at 1.0 (see linear_white_nits).
    const bool hdr_tf = cs.transfer.isHdr();
    const bool scrgb = float_format && cs.transfer.isLinear();
    const float scrgb_scale = scrgb ? linearWhiteScale() : 1.0f;
    output_transform = hdr_tf || (scrgb && std::abs(scrgb_scale - 1.0f) > 1e-3f);

    if (output_transform || srgb_format) {
      working_space = cs.makeLinear();
    } else {
      working_space = cs;
    }
    srgb_to_working = ColorSpaceXform(ColorSpace::SRGB(), working_space);

    // Draws land in the root target: the surface, or an F16 intermediate for output transforms.
    dither_scale = output_transform ? 0.0f : ditherFor(fmt);

    // Layers: same format as an 8-bit unorm surface (bit-exact with drawing directly), F16
    // when the working space is linear or wider than 8 bits.
    const bool eight_bit_unorm = fmt == PixelFormat::R8G8B8A8Unorm || fmt == PixelFormat::B8G8R8A8Unorm;
    layer_format = (eight_bit_unorm && !output_transform) ? fmt : PixelFormat::R16G16B16A16Float;
    root_format = output_transform ? PixelFormat::R16G16B16A16Float : layer_format;
  }

  void dropLinearRoot() {
    if (linear_root && context) context->releaseTexture(std::move(linear_root));
    linear_root = nullptr;
    linear_root_of = nullptr;
  }

  /// The linear picture of the surface, transparent when it was just made. Null if it cannot be made.
  auto ensureLinearRoot(CommandBuffer* cmd) -> const Arc<Texture>& {
    if (linear_root) return linear_root;
    TexturePool::Request request;
    request.size = surface_size;
    request.format = root_format;
    request.optimized_clear_color = Color {0, 0, 0, 0};
    request.label = "CanvasLinearRoot";
    linear_root = context->acquireRetainedTexture(request);
    if (!linear_root) return linear_root;
    linear_root_of = surface.get();
    linear_root_space = working_space;
    fx::FxContext ctx = baseFxContext(cmd);
    fx::FxImage target;
    target.texture = linear_root;
    target.content = surfaceRect();
    runClear(ctx, target);
    return linear_root;
  }

  void setSurface(Arc<Texture> surface_in, const SurfaceProps& props_in) {
    surface = std::move(surface_in);
    props = props_in;
    clipBoundsChanged();
    if (path_frame_held) {
      path_frame.begin();
    }
    if (!surface) {
      surface_size = {};
      rt_matrix = {};
      // As reset(): the saved states name layers that clearRecording() pools or frees.
      state_stack.clear();
      current_state = {};
      clip_stack.clear();
      folded_clips.clear();
      clearRecording();
      dropLinearRoot();
      return;
    }
    surface_size = surface->getDesc().size;
    dual_source_ok = dual_source_available;
    rt_matrix.x = 2.0f / surface_size.width;
    rt_matrix.y = -2.0f / surface_size.height;
    rt_matrix.z = -1.0f;
    rt_matrix.w = 1.0f;
    configureColor();
    // Another SDR white is only another encode; other primaries, or another surface, are not.
    if (!output_transform || linear_root_of != surface.get() || !(linear_root_space == working_space)) dropLinearRoot();
    resetLayers();
  }

  auto toWorking(const Color& c) const -> Color {
    return srgb_to_working.identity ? c : srgb_to_working.apply(c);
  }

  /// Paint color as it reaches the shader: color filter (CPU), then sRGB -> working space.
  auto paintColor(const Paint& paint, Color c) const -> Color {
    if (paint.color_filter) {
      c = paint.color_filter->filterColor(c);
    }
    return toWorking(c);
  }

  auto getScissor() const noexcept -> Scissor {
    return toScissor(getClipBounds(), surface_size);
  }

  /// The device rect draws are confined to: the clip rect of the state within the layer and
  /// the surface. Every draw asks for it, and it only changes with what it is made of - the
  /// clip rect and layer of the current state and the surface size; whatever writes one of
  /// those says so with clipBoundsChanged().
  auto getClipBounds() const noexcept -> BoundingBox {
    if (!clip_bounds_valid) {
      clip_bounds = computeClipBounds();
      clip_bounds_valid = true;
    }
    return clip_bounds;
  }

  void clipBoundsChanged() noexcept {
    clip_bounds_valid = false;
  }

  mutable BoundingBox clip_bounds {};
  mutable bool clip_bounds_valid = false;

  auto computeClipBounds() const noexcept -> BoundingBox {
    const Rect& rect = current_state.clip_rect;
    float lo_x = 0.0f, lo_y = 0.0f;
    float hi_x = static_cast<float>(surface_size.width), hi_y = static_cast<float>(surface_size.height);
    if (!context) {
      // Nothing can be recorded without a context: everything is clipped away, as without a surface.
      hi_x = 0.0f;
      hi_y = 0.0f;
    }
    if (const Layer* l = current_state.layer) {
      lo_x = std::max(lo_x, l->rect.l);
      lo_y = std::max(lo_y, l->rect.t);
      hi_x = std::min(hi_x, l->rect.r);
      hi_y = std::min(hi_y, l->rect.b);
    }
    return {
        {std::clamp(rect.min_x, lo_x, std::max(lo_x, hi_x)), std::clamp(rect.min_y, lo_y, std::max(lo_y, hi_y))},
        {std::clamp(rect.max_x, lo_x, std::max(lo_x, hi_x)), std::clamp(rect.max_y, lo_y, std::max(lo_y, hi_y))},
    };
  }

  static auto toFRect(const BoundingBox& b) -> fx::FRect {
    return {b.min.x, b.min.y, b.max.x, b.max.y};
  }

  auto surfaceRect() const -> fx::FRect {
    return {0.0f, 0.0f, static_cast<float>(surface_size.width), static_cast<float>(surface_size.height)};
  }

  static auto toScissor(const BoundingBox& clip_bounds, Size surface_size) noexcept -> Scissor {
    uint32_t x = static_cast<uint32_t>(std::floor(std::max(clip_bounds.min.x, 0.0f)));
    uint32_t y_from_top = static_cast<uint32_t>(std::floor(std::max(clip_bounds.min.y, 0.0f)));
    uint32_t max_x = std::min(static_cast<uint32_t>(std::ceil(std::max(clip_bounds.max.x, clip_bounds.min.x))), surface_size.width);
    uint32_t max_y = std::min(static_cast<uint32_t>(std::ceil(std::max(clip_bounds.max.y, clip_bounds.min.y))), surface_size.height);
    x = std::min(x, max_x);
    y_from_top = std::min(y_from_top, max_y);
    uint32_t width = max_x - x;
    uint32_t height = max_y - y_from_top;
    return {
        static_cast<uint16_t>(x),
        static_cast<uint16_t>(y_from_top),
        static_cast<uint16_t>(width),
        static_cast<uint16_t>(height),
    };
  }

  static auto computeBounds(const Matrix2D& transform, const vec2& extent) -> BoundingBox {
    vec2 corners[4] = {
        {0.0f, 0.0f},
        {extent.x, 0.0f},
        {extent.x, extent.y},
        {0.0f, extent.y}};

    BoundingBox bbox;
    bbox.min = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
    bbox.max = {std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest()};

    for (int i = 0; i < 4; ++i) {
      float tx = transform.a * corners[i].x + transform.c * corners[i].y + transform.tx;
      float ty = transform.b * corners[i].x + transform.d * corners[i].y + transform.ty;

      bbox.min.x = std::min(bbox.min.x, tx);
      bbox.min.y = std::min(bbox.min.y, ty);
      bbox.max.x = std::max(bbox.max.x, tx);
      bbox.max.y = std::max(bbox.max.y, ty);
    }

    return bbox;
  }

  static auto computeBounds(const Matrix2D& transform, const Rect& rect) -> BoundingBox {
    vec2 corners[4] = {
        {rect.min_x, rect.min_y},
        {rect.max_x, rect.min_y},
        {rect.max_x, rect.max_y},
        {rect.min_x, rect.max_y}};

    BoundingBox bbox;
    bbox.min = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
    bbox.max = {std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest()};

    for (const auto& corner : corners) {
      Point mapped = transform.mapPoint({corner.x, corner.y});
      bbox.min.x = std::min(bbox.min.x, mapped.x);
      bbox.min.y = std::min(bbox.min.y, mapped.y);
      bbox.max.x = std::max(bbox.max.x, mapped.x);
      bbox.max.y = std::max(bbox.max.y, mapped.y);
    }

    return bbox;
  }

  static auto inflateBounds(BoundingBox bounds, float amount) -> BoundingBox {
    bounds.min.x -= amount;
    bounds.min.y -= amount;
    bounds.max.x += amount;
    bounds.max.y += amount;
    return bounds;
  }

  static auto unionBounds(BoundingBox a, const BoundingBox& b) -> BoundingBox {
    a.join(b);
    return a;
  }

  static auto intersectBounds(const BoundingBox& a, const BoundingBox& b) -> BoundingBox {
    return {
        {std::max(a.min.x, b.min.x), std::max(a.min.y, b.min.y)},
        {std::min(a.max.x, b.max.x), std::min(a.max.y, b.max.y)},
    };
  }

  static auto isEmptyBounds(const BoundingBox& bounds) -> bool {
    return bounds.min.x >= bounds.max.x || bounds.min.y >= bounds.max.y;
  }

  static auto maskHasAxisAlignedRectBounds(const LogicalClipMask& mask) -> bool {
    return mask.kind == ClipMaskKind::Rect &&
           mask.rounding.tl == 0.0f && mask.rounding.tr == 0.0f &&
           mask.rounding.bl == 0.0f && mask.rounding.br == 0.0f &&
           mask.transform.b == 0.0f && mask.transform.c == 0.0f;
  }

  /// Corner radii as they are drawn: none negative, none larger than half the shorter side.
  /// The shaders give every corner its quarter of the rect (as the shadow shader's own clamp
  /// has it); a larger radius would not make a capsule but a lens, and a clip no fold mask.
  static auto fitRounding(const Rect& rect, Rounding rounding) -> Rounding {
    const float most = std::min(std::abs(rect.max_x - rect.min_x), std::abs(rect.max_y - rect.min_y)) * 0.5f;
    rounding.tl = std::clamp(rounding.tl, 0.0f, most);
    rounding.tr = std::clamp(rounding.tr, 0.0f, most);
    rounding.bl = std::clamp(rounding.bl, 0.0f, most);
    rounding.br = std::clamp(rounding.br, 0.0f, most);
    return rounding;
  }

  static auto isPixelAligned(float value) -> bool {
    return std::floor(value) == value;
  }

  static auto maskContainsSafeInner(const LogicalClipMask& mask, const BoundingBox& cmd_bounds) -> bool {
    if (mask.kind != ClipMaskKind::Rect) {
      return false;
    }
    if (std::abs(mask.transform.b) > 0.001f || std::abs(mask.transform.c) > 0.001f) {
      return false;
    }

    float max_l = std::max(mask.rounding.tl, mask.rounding.bl) * std::abs(mask.transform.a);
    float max_r = std::max(mask.rounding.tr, mask.rounding.br) * std::abs(mask.transform.a);
    float max_t = std::max(mask.rounding.tl, mask.rounding.tr) * std::abs(mask.transform.d);
    float max_b = std::max(mask.rounding.bl, mask.rounding.br) * std::abs(mask.transform.d);

    BoundingBox rect1 = {
        {mask.bounds.min.x + max_l, mask.bounds.min.y},
        {mask.bounds.max.x - max_r, mask.bounds.max.y}};

    if (rect1.contains(cmd_bounds)) {
      return true;
    }

    BoundingBox rect2 = {
        {mask.bounds.min.x, mask.bounds.min.y + max_t},
        {mask.bounds.max.x, mask.bounds.max.y - max_b}};

    if (rect2.contains(cmd_bounds)) {
      return true;
    }

    return false;
  }

  /// The rounded rect a command draws nothing outside of, in device pixels: its own shape if
  /// it is an upright rounded rect, else the box of its quad. False if there is none to tell.
  static auto shapeOf(const DrawCommand& cmd, Rect& rect, Rounding& rounding) -> bool {
    return std::visit([&]<typename Instance>(const Instance& inst) -> bool {
      if constexpr (requires { inst.a_bounds; inst.a_transform0; }) {
        // Upright: the corners of a turned rect are not where the test below looks for them.
        const float sx = inst.a_transform0.x, sy = inst.a_transform1.y;
        if (inst.a_transform0.y != 0.0f || inst.a_transform1.x != 0.0f || !(sx > 0.0f) || !(sy > 0.0f)) return false;
        float out = 0.0f; // a stroke of an SDF shape lies half outside its outline
        Rounding r {};
        if constexpr (requires { inst.a_rounding; }) {
          bool rounded = sx == sy;
          if constexpr (requires { inst.a_shape; }) {
            if (inst.a_shape == SHAPE_LINE) return false;
            rounded = rounded && inst.a_shape == SHAPE_RECT;
            out = std::max(inst.a_thickness, 0.0f) * 0.5f;
          }
          // Corners that are not known to be round count as square: the box holds the shape.
          if (rounded && inst.a_rounding.x >= 0.0f) {
            r = {(inst.a_rounding.x + out) * sx, (inst.a_rounding.y + out) * sx, (inst.a_rounding.z + out) * sx, (inst.a_rounding.w + out) * sx};
          }
        }
        rect = {inst.a_transform0.z - out * sx, inst.a_transform1.z - out * sy,
                inst.a_transform0.z + (inst.a_bounds.x + out) * sx, inst.a_transform1.z + (inst.a_bounds.y + out) * sy};
        rounding = r;
        return rect.max_x > rect.min_x && rect.max_y > rect.min_y;
      } else {
        return false;
      }
    }, cmd.instance);
  }

  /// Whether the clip cuts nothing of the command away: its shape lies inside the clip's, as
  /// the background and the border of a view do under the view's own rounded clip. Such a
  /// draw is its own coverage along the edges the two share, and needs neither the mask nor
  /// a state apart from the same draw under another clip.
  static auto maskContainsShape(const LogicalClipMask& mask, const DrawCommand& cmd) -> bool {
    const Matrix2D& m = mask.transform;
    if (mask.kind != ClipMaskKind::Rect || m.b != 0.0f || m.c != 0.0f || !(m.a > 0.0f) || m.a != m.d) return false;
    Rect shape;
    Rounding rounding;
    if (!shapeOf(cmd, shape, rounding)) return false;
    constexpr float SLACK = 1.0f / 64.0f; // of a pixel: below what the coverage can show
    const Rect clip {mask.rect.min_x * m.a + m.tx, mask.rect.min_y * m.d + m.ty, mask.rect.max_x * m.a + m.tx, mask.rect.max_y * m.d + m.ty};
    if (shape.min_x < clip.min_x - SLACK || shape.min_y < clip.min_y - SLACK || shape.max_x > clip.max_x + SLACK ||
        shape.max_y > clip.max_y + SLACK) {
      return false;
    }
    // A corner of the clip at (kx, ky), rounded by `rc`, pointing inwards along (dx, dy); the
    // corner of the shape on the same side at (px, py), rounded by `rs`.
    const auto corner = [&](float kx, float ky, float dx, float dy, float rc, float px, float py, float rs) -> bool {
      rc *= m.a;
      if (!(rc > 0.0f)) return true;
      // How far the shape's corner is past the centre of the clip's arc, towards the corner.
      const float ux = (kx + dx * rc - px) * dx, uy = (ky + dy * rc - py) * dy;
      if (ux <= 0.0f || uy <= 0.0f) return true; // not in the quarter the arc cuts
      const float vx = ux - rs, vy = uy - rs;    // the same for the centre of the shape's arc
      if (vx >= 0.0f && vy >= 0.0f) return std::sqrt(vx * vx + vy * vy) + rs <= rc + SLACK;
      return std::sqrt(ux * ux + uy * uy) <= rc + SLACK; // even its square corner is inside
    };
    return corner(clip.min_x, clip.min_y, 1.0f, 1.0f, mask.rounding.tl, shape.min_x, shape.min_y, rounding.tl) &&
           corner(clip.max_x, clip.min_y, -1.0f, 1.0f, mask.rounding.tr, shape.max_x, shape.min_y, rounding.tr) &&
           corner(clip.min_x, clip.max_y, 1.0f, -1.0f, mask.rounding.bl, shape.min_x, shape.max_y, rounding.bl) &&
           corner(clip.max_x, clip.max_y, -1.0f, -1.0f, mask.rounding.br, shape.max_x, shape.max_y, rounding.br);
  }

  /// Clips a scissor expresses exactly are all in getClipBounds(); any other needs coverage.
  auto clipsAreScissorOnly() const -> bool {
    return std::ranges::all_of(currentClips(), [](const LogicalClipMask& mask) { return mask.op == ClipOp::Intersect && mask.scissor_only; });
  }

  static auto maskCanUseScissorOnly(const LogicalClipMask& mask) -> bool {
    return maskHasAxisAlignedRectBounds(mask) &&
           isPixelAligned(mask.bounds.min.x) &&
           isPixelAligned(mask.bounds.min.y) &&
           isPixelAligned(mask.bounds.max.x) &&
           isPixelAligned(mask.bounds.max.y);
  }

  static auto computeMaskOBB(const LogicalClipMask& mask) -> RotatedBox {
    float scale_x = std::sqrt(mask.transform.a * mask.transform.a + mask.transform.b * mask.transform.b);
    float scale_y = std::sqrt(mask.transform.c * mask.transform.c + mask.transform.d * mask.transform.d);
    RotatedBox obb;
    obb.center = mask.transform.mapPoint({(mask.rect.min_x + mask.rect.max_x) * 0.5f,
                                          (mask.rect.min_y + mask.rect.max_y) * 0.5f});
    obb.half_extents = {
        (mask.rect.max_x - mask.rect.min_x) * 0.5f * scale_x,
        (mask.rect.max_y - mask.rect.min_y) * 0.5f * scale_y};
    obb.rotation = std::atan2(mask.transform.b, mask.transform.a);
    obb.cos_r = std::cos(obb.rotation);
    obb.sin_r = std::sin(obb.rotation);
    return obb;
  }

  /// Resolves a rect clip to its fold mask, once, when the clip is set. NO_FOLD if the clip
  /// is one a fold mask does not describe; such a clip is resolved per draw.
  auto foldClip(const LogicalClipMask& mask) -> uint32_t {
    if (!context || mask.op != ClipOp::Intersect) return LogicalClipMask::NO_FOLD;
    const Rect& rect = mask.rect;
    const Rounding& r = mask.rounding;
    const float half_w = (rect.max_x - rect.min_x) * 0.5f;
    const float half_h = (rect.max_y - rect.min_y) * 0.5f;
    const float radius = std::max(std::max(r.tl, r.tr), std::max(r.bl, r.br));
    const float least = std::min(std::min(r.tl, r.tr), std::min(r.bl, r.br));
    // The corners have to fit in their quarter of the rect: the fold keeps them apart.
    if (!(half_w > 0.0f) || !(half_h > 0.0f) || !(least >= 0.0f) || !(radius <= std::min(half_w, half_h) + 1e-3f)) {
      return LogicalClipMask::NO_FOLD;
    }
    const Matrix2D& m = mask.transform;
    Matrix2D inv = m;
    if (!inv.invert()) return LogicalClipMask::NO_FOLD;
    const float scale_x = std::sqrt(m.a * m.a + m.b * m.b);
    const float scale_y = std::sqrt(m.c * m.c + m.d * m.d);
    const FoldMask* fold = context->getClipMaskCache()->getOrCreateFoldMask(context, r, scale_x, scale_y, context->getFrameIndex());
    if (!fold) return LogicalClipMask::NO_FOLD;

    FoldedClip& f = folded_clips.emplace_back();
    f.texture = fold->texture;
    // Device position -> position relative to the center of the rect, in texture sizes; w is
    // 1 + the half-size of the middle the texture leaves out (ClipMaskUV in clip_mask.hlsl).
    const float ux = 0.5f / fold->tex_half.x;
    const float uy = 0.5f / fold->tex_half.y;
    const float cx = (rect.min_x + rect.max_x) * 0.5f;
    const float cy = (rect.min_y + rect.max_y) * 0.5f;
    f.uv0 = {inv.a * ux, inv.c * ux, (inv.tx - cx) * ux, 1.0f + (half_w - fold->box_half.x) * ux};
    f.uv1 = {inv.b * uy, inv.d * uy, (inv.ty - cy) * uy, 1.0f + (half_h - fold->box_half.y) * uy};

    if (m.b != 0.0f || m.c != 0.0f) {
      f.always = true;
    } else {
      f.soft_left = !isPixelAligned(mask.bounds.min.x);
      f.soft_top = !isPixelAligned(mask.bounds.min.y);
      f.soft_right = !isPixelAligned(mask.bounds.max.x);
      f.soft_bottom = !isPixelAligned(mask.bounds.max.y);
      const auto corner = [&](float radius_of, float x, float y, float dx, float dy) {
        if (!(radius_of > 0.0f)) return;
        const Point p0 = m.mapPoint({x, y});
        const Point p1 = m.mapPoint({x + dx * radius_of, y + dy * radius_of});
        f.corners[f.corner_count++] = {
            {std::min(p0.x, p1.x) - 1.0f, std::min(p0.y, p1.y) - 1.0f},
            {std::max(p0.x, p1.x) + 1.0f, std::max(p0.y, p1.y) + 1.0f}};
      };
      corner(r.tl, rect.min_x, rect.min_y, 1.0f, 1.0f);
      corner(r.tr, rect.max_x, rect.min_y, -1.0f, 1.0f);
      corner(r.bl, rect.min_x, rect.max_y, 1.0f, -1.0f);
      corner(r.br, rect.max_x, rect.max_y, -1.0f, -1.0f);
    }
    return static_cast<uint32_t>(folded_clips.size() - 1);
  }

  void appendClipMask(LogicalClipMask mask) {
    mask.obb = computeMaskOBB(mask);
    mask.exact_bounds = maskHasAxisAlignedRectBounds(mask);
    mask.scissor_only = maskCanUseScissorOnly(mask);
    if (mask.kind == ClipMaskKind::Rect && !mask.scissor_only) {
      mask.fold = foldClip(mask);
    }
    Rect transformed_rect {
        mask.bounds.min.x,
        mask.bounds.min.y,
        mask.bounds.max.x,
        mask.bounds.max.y,
    };

    pushClip(mask);

    if (mask.op == ClipOp::Intersect) {
      clipBoundsChanged();
      Rect& current_clip = current_state.clip_rect;
      current_clip.min_x = std::max(current_clip.min_x, transformed_rect.min_x);
      current_clip.min_y = std::max(current_clip.min_y, transformed_rect.min_y);
      current_clip.max_x = std::min(current_clip.max_x, transformed_rect.max_x);
      current_clip.max_y = std::min(current_clip.max_y, transformed_rect.max_y);

      if (current_clip.min_x >= current_clip.max_x || current_clip.min_y >= current_clip.max_y) {
        current_clip.min_x = current_clip.max_x = 0;
        current_clip.min_y = current_clip.max_y = 0;
      }
    }
  }

  void applyClipMask(const Rect& rect, const Rounding& rounding, ClipOp clip_op) {
    LogicalClipMask mask;
    mask.kind = ClipMaskKind::Rect;
    mask.op = clip_op;
    mask.id = next_clip_mask_id++;
    mask.rect = rect;
    mask.rounding = rounding;
    mask.transform = current_state.matrix;
    mask.bounds = computeBounds(mask.transform, rect);
    // Once the clip is a coverage texture, anything a scissor cannot express is folded into it
    // (a draw samples one mask).
    const std::span<const LogicalClipMask> clips = currentClips();
    const bool has_texture = std::any_of(clips.begin(), clips.end(),
                                         [](const LogicalClipMask& m) { return m.kind == ClipMaskKind::Texture; });
    // So is a difference: a rect mask only ever says what is inside of it.
    if (clip_op == ClipOp::Difference || (has_texture && !maskCanUseScissorOnly(mask))) {
      clipWithCoverage(inflateBounds(mask.bounds, 1.0f), clip_op, [&](const Paint& p) { drawRectBasic(p, rect, rounding); });
      return;
    }
    appendClipMask(mask);
  }

  void setEmptyClip() {
    current_state.clip_rect = {0.0f, 0.0f, 0.0f, 0.0f};
    clipBoundsChanged();
  }

  /// Replaces the clip by a coverage mask: (current clip) op (what `draw(paint)` covers).
  /// The mask is an R8 layer rendered before the pass that first uses it; `shape_bounds` is
  /// the device-space extent of the shape.
  template<class F>
  void clipWithCoverage(const BoundingBox& shape_bounds, ClipOp op, F&& draw) {
    if (!context || !current_state.layer) return;
    const BoundingBox clip = getClipBounds();
    // A difference leaves everything outside the shape visible: the mask spans the clip.
    const fx::FRect hint = toFRect(op == ClipOp::Intersect ? intersectBounds(clip, shape_bounds) : clip).roundOut();
    if (hint.empty()) {
      if (op == ClipOp::Intersect) {
        setEmptyClip();
      }
      return;
    }
    pushLayer(LayerRec {}, &hint, PixelFormat::R8Unorm);
    state_stack.back().composite = false;
    Layer* L = current_state.layer;
    if (!L->culled) {
      Paint white;
      white.color = RG_WHITE;
      if (op == ClipOp::Difference) {
        // Start from the current clip, then take the shape out of it.
        const Matrix2D saved = current_state.matrix;
        current_state.matrix = Matrix2D();
        drawRectBasic(white, Rect {L->rect.l, L->rect.t, L->rect.r, L->rect.b}, {});
        current_state.matrix = saved;
        clearClips();
        white.blend_mode = BlendMode::DstOut;
      }
      draw(white);
    }
    restoreTop();
    if (L->culled) {
      if (op == ClipOp::Intersect) {
        setEmptyClip();
      }
      return;
    }
    LogicalClipMask mask;
    mask.kind = ClipMaskKind::Texture;
    mask.op = ClipOp::Intersect;
    mask.id = next_clip_mask_id++;
    mask.rect = Rect {L->rect.l, L->rect.t, L->rect.r, L->rect.b};
    mask.bounds = {{L->rect.l, L->rect.t}, {L->rect.r, L->rect.b}};
    mask.texture = L->texture;
    mask.tex_ox = L->ox;
    mask.tex_oy = L->oy;
    clearClips();
    appendClipMask(mask);
  }

  void clipPathImpl(const Path& path, ClipOp op) {
    RG_TRACE_SCOPE("regfx::CanvasPrivate::clipPathImpl");
    if (path.isEmpty()) {
      if (op == ClipOp::Intersect) {
        setEmptyClip();
      }
      return;
    }
    if (!context || !context->getProgramPath()) return;
    const BoundingBox bounds = inflateBounds(computeBounds(current_state.matrix, path.getBounds()), 1.0f);
    clipWithCoverage(bounds, op, [&](const Paint& p) { drawPathImpl(p, path); });
  }

  void applyTextureClipMask(const Rect& rect, ClipOp clip_op) {
    RG_TRACE_SCOPE("regfx::CanvasPrivate::applyTextureClipMask");
    LogicalClipMask mask;
    mask.kind = ClipMaskKind::Texture;
    mask.op = clip_op;
    mask.id = next_clip_mask_id++;
    mask.rect = rect;
    mask.transform = current_state.matrix;
    mask.bounds = computeBounds(mask.transform, rect);

    appendClipMask(mask);
  }

  static auto getTransformFromInstance(const CommandInstance& instance) -> Matrix2D {
    return std::visit([]<typename T>(const T& inst) -> Matrix2D {
      return Matrix2D(
          inst.a_transform0.x, inst.a_transform1.x,
          inst.a_transform0.y, inst.a_transform1.y,
          inst.a_transform0.z, inst.a_transform1.z);
    },
                      instance);
  }

  /// A draw samples one mask. Under several clips the scissor cannot express -- nested views
  /// at a fractional scale, a rounded container inside one -- it is the one the draw needs
  /// most: a rounded corner it reaches before an edge that is merely off the pixel grid, and
  /// the innermost of equals. Taking the first instead dropped the corners of anything that
  /// filled a rounded clip inside a clip of the same size.
  auto pickClipMask(const DrawCommand& cmd) const -> const LogicalClipMask& {
    const std::span<const LogicalClipMask> masks = masksOf(cmd.clip);
    if (masks.size() == 1) return masks.front();
    // What the scissor leaves of the draw: its own bounds carry a margin for antialiasing.
    const BoundingBox visible = intersectBounds(cmd.bounds, cmd.clip_bounds);
    constexpr int ALWAYS = FoldedClip::SHAPE + 1;
    const LogicalClipMask* best = &masks.front();
    int best_need = -1;
    for (const LogicalClipMask& mask : masks) {
      // A mask with no fold (a difference, a coverage texture) is not one to leave out.
      const int need = mask.kind == ClipMaskKind::Rect && mask.fold != LogicalClipMask::NO_FOLD
                           ? static_cast<int>(folded_clips[mask.fold].reach(visible, mask.bounds))
                           : ALWAYS;
      if (need > best_need || (need == best_need && need != ALWAYS)) {
        best = &mask;
        best_need = need;
      }
    }
    return *best;
  }

  /// The mask of a draw under its clips; empty when the scissor does all of it, null when
  /// nothing of the draw is left.
  auto resolveLogicalClipMask(const DrawCommand& cmd, const BoundingBox& clip_bounds) -> std::optional<ResolvedClipMask> {
    if (cmd.clip.count == 0) return ResolvedClipMask {};
    const LogicalClipMask& mask = pickClipMask(cmd);
    if (mask.kind != ClipMaskKind::Rect) return resolveTextureClipMask(mask);
    if (mask.fold == LogicalClipMask::NO_FOLD) return resolveUnfoldedClipMask(cmd, mask, clip_bounds);
    ResolvedClipMask resolved;
    const FoldedClip& fold = folded_clips[mask.fold];
    if (fold.masks(cmd.bounds, mask.bounds)) {
      resolved.texture = fold.texture;
      resolved.uses_texture = true;
      resolved.uv0 = fold.uv0;
      resolved.uv1 = fold.uv1;
    }
    return resolved;
  }

  /// A clip that is device-space coverage: the texture as it is.
  static auto resolveTextureClipMask(const LogicalClipMask& mask) -> std::optional<ResolvedClipMask> {
    if (!mask.texture) return std::nullopt;
    const float tw = static_cast<float>(mask.texture->getDesc().size.width);
    const float th = static_cast<float>(mask.texture->getDesc().size.height);
    ResolvedClipMask resolved;
    resolved.texture = mask.texture;
    resolved.uses_texture = true;
    resolved.uv0 = {1.0f / tw, 0.0f, -mask.tex_ox / tw, 0.0f};
    resolved.uv1 = {0.0f, 1.0f / th, -mask.tex_oy / th, 0.0f};
    return resolved;
  }

  /// A rect clip that a fold mask does not describe (see foldClip): the mask is worked out for
  /// the draw, from the parts of the clip's outline it reaches. One corner or one edge has a
  /// small mask shared by every clip like it; anything else gets a mask of the clip itself.
  auto resolveUnfoldedClipMask(const DrawCommand& cmd, const LogicalClipMask& mask, const BoundingBox& clip_bounds)
      -> std::optional<ResolvedClipMask> {
    Matrix2D inv = mask.transform;
    if (!inv.invert()) return std::nullopt;
    const Rect& rect = mask.rect;
    const Rounding& r = mask.rounding;
    const auto toLocal = [&](const BoundingBox& device) {
      return computeBounds(inv, Rect {device.min.x, device.min.y, device.max.x, device.max.y});
    };
    // The draw in the space of the clip, where its outline is reached within a pixel of it.
    const BoundingBox draw = toLocal(cmd.bounds);

    /// A rounded corner: where it is, and which way the rect lies from it.
    struct Corner {
      float radius, x, y, sign_x, sign_y;
    };
    const Corner corners[4] = {
        {r.tl, rect.min_x, rect.min_y, 1.0f, 1.0f},
        {r.tr, rect.max_x, rect.min_y, -1.0f, 1.0f},
        {r.bl, rect.min_x, rect.max_y, 1.0f, -1.0f},
        {r.br, rect.max_x, rect.max_y, -1.0f, -1.0f},
    };
    int corner_index = -1; // the first one reached
    int num_corners = 0;
    for (int i = 0; i < 4; i++) {
      const Corner& c = corners[i];
      if (!(c.radius > 0.0f)) continue;
      const float far_x = c.x + c.sign_x * c.radius;
      const float far_y = c.y + c.sign_y * c.radius;
      const BoundingBox reach = {{std::min(c.x, far_x) - 1.0f, std::min(c.y, far_y) - 1.0f},
                                 {std::max(c.x, far_x) + 1.0f, std::max(c.y, far_y) + 1.0f}};
      if (!draw.intersects(reach)) continue;
      num_corners++;
      if (corner_index < 0) {
        corner_index = i;
      }
    }

    /// A straight edge between two corners: `at` along x (`along_x`) or y, the outside on the
    /// side of `sign`; `device_at` is where it lies in device space if the clip is not turned.
    struct Edge {
      BoundingBox reach;
      bool along_x;
      float sign, at, device_at;
    };
    enum { LEFT, RIGHT, TOP, BOTTOM };
    const Edge edges[4] = {
        {{{rect.min_x - 1.0f, rect.min_y + r.tl}, {rect.min_x + 1.0f, rect.max_y - r.bl}}, true, -1.0f, rect.min_x, mask.bounds.min.x},
        {{{rect.max_x - 1.0f, rect.min_y + r.tr}, {rect.max_x + 1.0f, rect.max_y - r.br}}, true, 1.0f, rect.max_x, mask.bounds.max.x},
        {{{rect.min_x + r.tl, rect.min_y - 1.0f}, {rect.max_x - r.tr, rect.min_y + 1.0f}}, false, -1.0f, rect.min_y, mask.bounds.min.y},
        {{{rect.min_x + r.bl, rect.max_y - 1.0f}, {rect.max_x - r.br, rect.max_y + 1.0f}}, false, 1.0f, rect.max_y, mask.bounds.max.y},
    };
    const Edge* edge = nullptr; // the first one reached
    int num_edges = 0;
    bool reached[4] = {};
    for (int i = 0; i < 4; i++) {
      reached[i] = draw.intersects(edges[i].reach);
      if (!reached[i]) continue;
      num_edges++;
      if (!edge) {
        edge = &edges[i];
      }
    }
    if (num_corners == 0 && num_edges == 0) {
      // Away from the outline: all of it inside the clip, or (under a turned clip, whose
      // bounds do not tell) all of it outside.
      const bool outside = mask.op == ClipOp::Intersect && !draw.intersects({{rect.min_x, rect.min_y}, {rect.max_x, rect.max_y}});
      return outside ? std::nullopt : std::optional<ResolvedClipMask>(ResolvedClipMask {});
    }

    const Matrix2D relative = inv * getTransformFromInstance(cmd.instance);
    const bool turned = std::abs(relative.b) > 1e-4f || std::abs(relative.c) > 1e-4f; // against the clip
    const Matrix2D& m = mask.transform;
    const float scale_x = std::max(std::sqrt(m.a * m.a + m.b * m.b), 1e-4f);
    const float scale_y = std::max(std::sqrt(m.c * m.c + m.d * m.d), 1e-4f);
    ResolvedClipMask resolved;

    if (num_corners == 0 && num_edges == 1) {
      if (!turned && isPixelAligned(edge->device_at)) return resolved; // the scissor cuts exactly there
      if (const Arc<Texture>& tex = context->getSimpleEdgeMask()) {
        // The texture is [255, 255, 0] across u: coverage falls from 1 at u = 1/2 to 0 at
        // u = 5/6. The edge is put at u = 2/3, where a pixel centred on it is half covered, and
        // u grows towards the outside by a third per device pixel. v does not matter.
        const float div = 3.0f / (edge->along_x ? scale_x : scale_y);
        const float ka = edge->along_x ? inv.a : inv.b;
        const float kc = edge->along_x ? inv.c : inv.d;
        const float kt = edge->along_x ? inv.tx : inv.ty;
        resolved.texture = tex;
        resolved.uses_texture = true;
        resolved.uv0 = {edge->sign * ka / div, edge->sign * kc / div, (2.0f / 3.0f) + edge->sign * (kt - edge->at) / div, 0.0f};
        resolved.uv1 = {0.0f, 0.0f, 0.5f, 0.0f};
        return resolved;
      }
    }

    ClipMaskCache* cache = context->getClipMaskCache();
    // The mask of a corner also cuts along the two edges that meet in it. An edge across from
    // it is left to the scissor, which only cuts an edge of an upright clip.
    const auto cornerMaskDoes = [&] {
      if (num_corners != 1 || num_edges > 2 || turned) return false;
      if (m.b == 0.0f && m.c == 0.0f) return true;
      const int beside = (corner_index & 1) ? RIGHT : LEFT;
      const int above = (corner_index & 2) ? BOTTOM : TOP;
      for (int i = 0; i < 4; i++) {
        if (reached[i] && i != beside && i != above) return false;
      }
      return true;
    };
    if (cornerMaskDoes() && corners[corner_index].radius * std::max(scale_x, scale_y) <= 512.0f) {
      const Corner* corner = &corners[corner_index];
      if (auto tex = cache->getOrCreateCornerMask(context, corner->radius, scale_x, scale_y, context->getFrameIndex())) {
        // A quarter disc with a pixel of padding, mirrored into the corner.
        const float div_x = static_cast<float>(tex->getDesc().size.width) / scale_x;
        const float div_y = static_cast<float>(tex->getDesc().size.height) / scale_y;
        const float sx = corner->sign_x;
        const float sy = corner->sign_y;
        resolved.texture = tex;
        resolved.uses_texture = true;
        resolved.uv0 = {inv.a * sx / div_x, inv.c * sx / div_x, ((inv.tx - corner->x) * sx + 1.0f / scale_x) / div_x, 0.0f};
        resolved.uv1 = {inv.b * sy / div_y, inv.d * sy / div_y, ((inv.ty - corner->y) * sy + 1.0f / scale_y) / div_y, 0.0f};
        return resolved;
      }
    }

    // A mask of the part of the clip that is within the clip bounds, at device resolution.
    const BoundingBox visible = intersectBounds({{rect.min_x, rect.min_y}, {rect.max_x, rect.max_y}}, toLocal(clip_bounds));
    if (isEmptyBounds(visible)) return std::nullopt;
    const float w_local = visible.max.x - visible.min.x;
    const float h_local = visible.max.y - visible.min.y;
    const int w = static_cast<int>(std::ceil(w_local * scale_x));
    const int h = static_cast<int>(std::ceil(h_local * scale_y));
    if (w <= 0 || h <= 0) return std::nullopt;

    constexpr int PADDING = 2; // texels around it
    const float pad_x = static_cast<float>(PADDING) / scale_x;
    const float pad_y = static_cast<float>(PADDING) / scale_y;
    CacheKey key;
    key.type = CacheKey::Type::Custom;
    key.width = w + 2 * PADDING;
    key.height = h + 2 * PADDING;
    key.x_start_local = visible.min.x - pad_x;
    key.y_start_local = visible.min.y - pad_y;
    key.w_local = w_local + 2.0f * pad_x;
    key.h_local = h_local + 2.0f * pad_y;
    key.rect = rect;
    key.rounding = r;
    key.scale_x = scale_x;
    key.scale_y = scale_y;

    bool created = false;
    if (auto tex = cache->getOrCreateCustomMask(context, key, context->getFrameIndex(), created)) {
      // A large one is rendered on the GPU before the frame's passes.
      if (created && key.width * key.height > 65536) {
        gpu_mask_renders.push_back({tex, key.width, key.height, key.x_start_local, key.y_start_local, key.w_local, key.h_local, rect, r, m});
      }
      resolved.texture = tex;
      resolved.uses_texture = true;
      resolved.uv0 = {inv.a / key.w_local, inv.c / key.w_local, (inv.tx - key.x_start_local) / key.w_local, 0.0f};
      resolved.uv1 = {inv.b / key.h_local, inv.d / key.h_local, (inv.ty - key.y_start_local) / key.h_local, 0.0f};
    }
    return resolved;
  }

  /// Works out which of the current clip masks the command has to be drawn through (most
  /// come down to the scissor) and gives it their range in clip_mask_pool. `clip_bounds` is
  /// getClipBounds(). Returns false if the clip leaves nothing of the command.
  auto simplifyLogicalClipMasks(DrawCommand& cmd, const BoundingBox& clip_bounds) -> bool {
    BoundingBox effective_clip_bounds = clip_bounds;
    // The masks go to the end of the pool as they are found; most draws add none.
    const size_t pool_first = clip_mask_pool.size();
    cmd.clip = {};

    for (const auto& mask : currentClips()) {
      bool intersects_mask_bounds = intersectsOBB(cmd.bounds, mask.obb);

      if (!intersects_mask_bounds) {
        if (mask.op == ClipOp::Intersect) {
          clip_mask_pool.resize(pool_first);
          return false;
        }
        continue;
      }

      if (mask.op == ClipOp::Intersect) {
        effective_clip_bounds = intersectBounds(effective_clip_bounds, mask.bounds);
        if (isEmptyBounds(effective_clip_bounds)) {
          clip_mask_pool.resize(pool_first);
          return false;
        }

        // The scissor does it, or the command is inside the part of the mask that is solid.
        if (mask.scissor_only || maskContainsSafeInner(mask, cmd.bounds) || maskContainsShape(mask, cmd)) {
          continue;
        }
      } else {
        const bool contains_command_bounds = std::abs(mask.obb.rotation) < 0.001f && mask.bounds.contains(cmd.bounds);
        if ((contains_command_bounds && mask.exact_bounds) || maskContainsSafeInner(mask, cmd.bounds)) {
          clip_mask_pool.resize(pool_first); // culled: fully inside the hole
          return false;
        }
      }

      clip_mask_pool.push_back(mask);
    }

    const size_t count = clip_mask_pool.size() - pool_first;
    if (count != 0) {
      // The same masks as the last command that had any: share its range.
      const std::span<const LogicalClipMask> last = masksOf(last_clip_span);
      if (last.size() == count && std::equal(last.begin(), last.end(), clip_mask_pool.begin() + static_cast<ptrdiff_t>(pool_first))) {
        clip_mask_pool.resize(pool_first);
      } else {
        last_clip_span = {static_cast<uint32_t>(pool_first), static_cast<uint32_t>(count)};
      }
      cmd.clip = last_clip_span;
    }

    cmd.clip_bounds = effective_clip_bounds;
    cmd.scissor = toScissor(cmd.clip_bounds, surface_size);

    return true;
  }

  auto resolveAndApplyClipState(DrawCommand& cmd, const BoundingBox& clip_bounds) -> bool {
    if (!simplifyLogicalClipMasks(cmd, clip_bounds)) {
      return false;
    }

    auto resolved_mask_opt = resolveLogicalClipMask(cmd, clip_bounds);
    if (!resolved_mask_opt) {
      return false;
    }
    const auto& resolved_mask = *resolved_mask_opt;

    visitContents(cmd, [&]<typename C>(C& data) {
      data.s_mask = resolved_mask.texture;
      data.vertex_ubo.u_maskMatrix0 = resolved_mask.uv0;
      data.vertex_ubo.u_maskMatrix1 = resolved_mask.uv1;
      if constexpr (requires { data.fragment_ubo.u_useMask; }) {
        data.fragment_ubo.u_useMask = resolved_mask.uses_texture ? 1 : 0;
      } else if (resolved_mask.uses_texture) {
        data.fragment_ubo.u_flags |= IMG_MASK;
      } else {
        data.fragment_ubo.u_flags &= ~IMG_MASK;
      }
    });

    return true;
  }

  /// A draw that reaches past its scissor can only be drawn under that scissor, so a row of
  /// views that each clip their own background is a batch per view. The SDF and the image
  /// programs cut their quad to a rect of the instance (a_clip, in the units of the shape):
  /// narrowed to the scissor, it cuts the same pixels away as the scissor does - both lie on
  /// pixel boundaries - and the draw no longer depends on the scissor it is drawn under.
  void narrowToScissor(DrawCommand& cmd) {
    // Nearly every draw is well inside its clip: its bounds tell, with no reach to work out.
    const BoundingBox& clip = cmd.clip_bounds;
    if (cmd.bounds.min.x >= clip.min.x && cmd.bounds.min.y >= clip.min.y && cmd.bounds.max.x <= clip.max.x && cmd.bounds.max.y <= clip.max.y) {
      return;
    }
    if (cmd.exact_scissor || cmd.deferred_filter) return;
    const PixelRect scissor = pixelsOf(cmd.scissor);
    if (scissor.empty() || scissor.contains(writeReach(cmd))) return;
    cmd.clips_itself = std::visit([&]<typename Instance>(Instance& inst) -> bool {
      if constexpr (requires { inst.a_clip; inst.a_transform0; }) {
        const float sx = inst.a_transform0.x, sy = inst.a_transform1.y;
        if (inst.a_transform0.y != 0.0f || inst.a_transform1.x != 0.0f || !(sx > 0.0f) || !(sy > 0.0f)) return false;
        const vec4 cut = {std::max(inst.a_clip.x, (static_cast<float>(scissor.x0) - inst.a_transform0.z) / sx),
                          std::max(inst.a_clip.y, (static_cast<float>(scissor.y0) - inst.a_transform1.z) / sy),
                          std::min(inst.a_clip.z, (static_cast<float>(scissor.x1) - inst.a_transform0.z) / sx),
                          std::min(inst.a_clip.w, (static_cast<float>(scissor.y1) - inst.a_transform1.z) / sy)};
        if (!(cut.z > cut.x) || !(cut.w > cut.y)) return false;
        inst.a_clip = cut;
        return true;
      } else {
        return false;
      }
    }, cmd.instance);
  }

  /// Makes a command made with newCommand() part of the current segment. Returns false if
  /// it was culled: the command is then gone.
  auto addCommand(DrawCommand& cmd) -> bool {
    Layer* layer = current_state.layer;
    const BoundingBox clip = getClipBounds();
    if (!layer || layer->culled ||
        cmd.bounds.max.x <= clip.min.x || cmd.bounds.min.x >= clip.max.x ||
        cmd.bounds.max.y <= clip.min.y || cmd.bounds.min.y >= clip.max.y ||
        !resolveAndApplyClipState(cmd, clip)) {
      dropCommand(cmd);
      return false;
    }
    narrowToScissor(cmd);
    Segment& seg = layer->segments.back();
    seg.markDirty(toFRect(intersectBounds(cmd.bounds, cmd.clip_bounds)));
    seg.commands.push_back(&cmd);
    return true;
  }


  /// `cmd`, just added, covers every pixel of `covered` (device pixels) with an opaque colour,
  /// or replaces them: what the draws before it in the same pass put there cannot be seen, and a
  /// draw that puts nothing anywhere else is not drawn at all. An interface stacks backgrounds -
  /// the window's, a page's, a list's, each a whole screen - and every one of them is a pass over
  /// every pixel for the GPU, nearly all of it overdrawn by the next.
  ///
  /// Only within one segment: nothing reads the target between its draws, while a dst copy or a
  /// backdrop taken before the next one reads what was drawn before it.
  void cullBelow(const DrawCommand& cmd, BoundingBox covered) {
    cullBelow(covered, 1, &cmd);
  }

  /// The pixels an upright SDF rect (or a part of one) can change: its rect, rounded out to whole
  /// pixels past half a pixel of anti-aliasing. Tighter than its bounds, which are outset by two
  /// pixels for any shape: a background under another of the same size is inside the other's
  /// pixels, not inside its bounds.
  static auto exactReach(const DrawCommand& c, BoundingBox& out) -> bool {
    if (c.type != CommandType::SdfColor) return false;
    const auto* inst = std::get_if<sdf_color::Instance>(&c.instance);
    if (!inst || inst->a_shape != SHAPE_RECT || inst->a_thickness > 0.0f) return false;
    if (inst->a_transform0.y != 0.0f || inst->a_transform1.x != 0.0f) return false;
    const float sx = inst->a_transform0.x, sy = inst->a_transform1.y;
    if (sx <= 0.0f || sy <= 0.0f) return false;
    const float l = std::max(0.0f, inst->a_clip.x), t = std::max(0.0f, inst->a_clip.y);
    const float r = std::min(inst->a_bounds.x, inst->a_clip.z), b = std::min(inst->a_bounds.y, inst->a_clip.w);
    if (r <= l || b <= t) return false;
    out = {{std::floor(inst->a_transform0.z + l * sx - 0.5f), std::floor(inst->a_transform1.z + t * sy - 0.5f)},
           {std::ceil(inst->a_transform0.z + r * sx + 0.5f), std::ceil(inst->a_transform1.z + b * sy + 0.5f)}};
    return true;
  }

  /// The last `own` commands of the pass are the draw that covers: they stay.
  void cullBelow(BoundingBox covered, size_t own, const DrawCommand* last) {
    Layer* layer = current_state.layer;
    if (!layer || layer->segments.empty()) return;
    std::vector<DrawCommand*>& list = layer->segments.back().commands;
    if (own == 0 || list.size() < own || (last && list.back() != last)) return;
    // A clip mask lets part of the pixels through.
    for (size_t i = list.size() - own; i < list.size(); i++) {
      if (list[i]->clip.count != 0) return;
    }
    const DrawCommand& cmd = *list.back();
    covered = intersectBounds(covered, cmd.clip_bounds);
    covered = {{std::ceil(covered.min.x), std::ceil(covered.min.y)}, {std::floor(covered.max.x), std::floor(covered.max.y)}};
    // Not worth a look through the pass for less than a large part of a screen.
    constexpr float MIN_PIXELS = 256.0f * 256.0f;
    if (covered.max.x <= covered.min.x || covered.max.y <= covered.min.y ||
        (covered.max.x - covered.min.x) * (covered.max.y - covered.min.y) < MIN_PIXELS) {
      return;
    }
    size_t kept = 0;
    const size_t below = list.size() - own;
    for (size_t i = 0; i < below; i++) {
      DrawCommand* c = list[i];
      // Where the draw can write: its bounds (outset past its anti-aliased edge), or the rect
      // itself for a rect, within its clip.
      BoundingBox reach = c->bounds;
      BoundingBox exact;
      if (exactReach(*c, exact)) reach = intersectBounds(reach, exact);
      reach = intersectBounds(reach, c->clip_bounds);
      const bool hidden = reach.min.x >= covered.min.x && reach.min.y >= covered.min.y && reach.max.x <= covered.max.x &&
                          reach.max.y <= covered.max.y;
      if (!hidden) list[kept++] = c;
    }
    if (kept == below) return;
    for (size_t i = below; i < list.size(); i++) {
      list[kept++] = list[i];
    }
    list.resize(kept);
  }

  auto clipSpansEqual(const ClipSpan& a, const ClipSpan& b) const -> bool {
    if (a.count != b.count) return false;
    if (a.first == b.first || a.count == 0) return true;
    const std::span<const LogicalClipMask> ma = masksOf(a);
    return std::equal(ma.begin(), ma.end(), masksOf(b).begin());
  }

  // What two draws of one kind must have in common to be drawn by one batch: everything a
  // batch binds once. What differs per instance does not matter.

  /// The same clip mask, sampled the same way.
  template<class C>
  static auto sameMask(const C& a, const C& b) -> bool {
    if (a.s_mask != b.s_mask) return false;
    bool masked;
    if constexpr (requires { a.fragment_ubo.u_useMask; }) {
      if (a.fragment_ubo.u_useMask != b.fragment_ubo.u_useMask) return false;
      masked = a.fragment_ubo.u_useMask != 0;
    } else {
      masked = (a.fragment_ubo.u_flags & IMG_MASK) != 0; // the flags themselves are compared with the block
    }
    return !masked || (a.vertex_ubo.u_maskMatrix0 == b.vertex_ubo.u_maskMatrix0 &&
                       a.vertex_ubo.u_maskMatrix1 == b.vertex_ubo.u_maskMatrix1);
  }

  /// The same kind of SDF fill, and the same gradient if it is one.
  template<class C>
  static auto sameSdfFill(const C& a, const C& b) -> bool {
    if (a.fragment_ubo.u_fillMode != b.fragment_ubo.u_fillMode || a.fragment_ubo.u_blendMode != b.fragment_ubo.u_blendMode) {
      return false;
    }
    if constexpr (requires { a.s_lut; }) {
      if (a.s_lut != b.s_lut) return false;
    }
    return a.fragment_ubo.u_fillMode == FM_SOLID || (a.fragment_ubo.u_gradientData == b.fragment_ubo.u_gradientData &&
                                                     a.fragment_ubo.u_gradientColor == b.fragment_ubo.u_gradientColor);
  }

  template<class UBO>
  static auto sameBlock(const UBO& a, const UBO& b) -> bool {
    return std::memcmp(&a, &b, sizeof(UBO)) == 0;
  }

  static auto sameState(const FontAlphaContents& a, const FontAlphaContents& b) -> bool {
    return a.s_texture == b.s_texture && sameMask(a, b);
  }

  static auto sameState(const SdfColorContents& a, const SdfColorContents& b) -> bool {
    return a.dual_source == b.dual_source && a.fragment_ubo.u_pdBlendMode == b.fragment_ubo.u_pdBlendMode &&
           sameSdfFill(a, b) && sameMask(a, b);
  }

  static auto sameState(const SdfBorderContents& a, const SdfBorderContents& b) -> bool {
    return sameSdfFill(a, b) && sameMask(a, b);
  }

  static auto sameState(const SdfTextureContents& a, const SdfTextureContents& b) -> bool {
    return a.s_texture == b.s_texture && a.s_sampler == b.s_sampler && sameSdfFill(a, b) && sameMask(a, b);
  }

  static auto sameState(const ImageContents& a, const ImageContents& b) -> bool {
    return a.s_texture == b.s_texture && a.s_sampler == b.s_sampler && a.s_dst == b.s_dst &&
           a.fragment_ubo == b.fragment_ubo && sameMask(a, b);
  }

  static auto sameState(const ShadowContents& a, const ShadowContents& b) -> bool {
    return sameMask(a, b);
  }

  /// Solid paths of any color, fill rule and geometry share a batch: everything that differs
  /// between them is per instance.
  static auto sameState(const PathContents& a, const PathContents& b) -> bool {
    if (a.s_segments != b.s_segments || a.s_texture != b.s_texture || a.s_sampler != b.s_sampler ||
        a.dual_source != b.dual_source || !sameBlock(a.fragment_ubo, b.fragment_ubo) || !sameMask(a, b)) {
      return false;
    }
    return a.fragment_ubo.u_fillMode == FM_SOLID || (a.vertex_ubo.u_fillMatrix0 == b.vertex_ubo.u_fillMatrix0 &&
                                                     a.vertex_ubo.u_fillMatrix1 == b.vertex_ubo.u_fillMatrix1);
  }

  /// Whether a batch may hold the two, their scissors aside.
  auto sameDrawState(const DrawCommand& a, const DrawCommand& b) const -> bool {
    if (a.type != b.type || a.blend_mode != b.blend_mode || !clipSpansEqual(a.clip, b.clip)) return false;
    return visitContents(b, [&]<typename C>(const C& contents) {
      return sameState(contentsOf<C>(a), contents);
    });
  }

  static auto pixelsOf(const Scissor& scissor) -> PixelRect {
    return {scissor.x, scissor.y, scissor.x + scissor.width, scissor.y + scissor.height};
  }

  /// Whether a command of the state of a batch, under another scissor, may join it.
  /// `reach`: the pixels the command can change (writeReach).
  auto canShareScissor(const CommandBatch& batch, const DrawCommand& cmd, const PixelRect& reach) const -> bool {
    // The batch would be drawn under one scissor that holds the two: only if that uncovers
    // nothing either of them cut away. A draw that lies within its own scissor has nothing
    // cut away (the items of a list that are all inside the list); one that reaches past it
    // (the item at the edge) stays under its own.
    if (cmd.exact_scissor || batch.proto->exact_scissor) return false;
    const PixelRect cmd_scissor = pixelsOf(cmd.scissor), batch_scissor = pixelsOf(batch.scissor);
    const PixelRect both = cmd_scissor.join(batch_scissor);
    const PixelRect cmd_shown = reach.intersect(both), batch_shown = batch.reach.intersect(both);
    return (cmd_shown.empty() || cmd_scissor.contains(cmd_shown)) && (batch_shown.empty() || batch_scissor.contains(batch_shown));
  }

  /// How many bytes of batch_instances a command may take (see writeInstance).
  static auto instanceBytes(const DrawCommand& cmd) -> uint32_t {
    return std::visit([]<typename Instance>(const Instance& inst) -> uint32_t {
      if constexpr (std::is_same_v<Instance, PathSpan>) {
        return inst.inst_count == 0 ? 0u : static_cast<uint32_t>(sizeof(PathRange));
      } else if constexpr (std::is_same_v<Instance, GlyphRun>) {
        return inst.count * static_cast<uint32_t>(sizeof(font_alpha::Instance));
      } else {
        return static_cast<uint32_t>(sizeof(Instance));
      }
    }, cmd.instance);
  }

  /// Appends the command's instance(s) to its batch's range of batch_instances.
  void writeInstance(CommandBatch& batch, const DrawCommand& cmd) {
    uint8_t* const data = batch_instances.data() + batch.data_first;
    std::visit([&]<typename Instance>(const Instance& inst) {
      if constexpr (std::is_same_v<Instance, PathSpan>) {
        // Tile instances stay in the path frame; consecutive paths form one contiguous range.
        if (inst.inst_count == 0) return;
        if (batch.data_used >= sizeof(PathRange)) {
          PathRange last;
          memcpy(&last, data + batch.data_used - sizeof(PathRange), sizeof(PathRange));
          if (last.first + last.count == inst.inst_first) {
            last.count += inst.inst_count;
            memcpy(data + batch.data_used - sizeof(PathRange), &last, sizeof(PathRange));
            return;
          }
        }
        const PathRange range {inst.inst_first, inst.inst_count};
        memcpy(data + batch.data_used, &range, sizeof(PathRange));
        batch.data_used += sizeof(PathRange);
      } else if constexpr (std::is_same_v<Instance, GlyphRun>) {
        const uint32_t bytes = inst.count * static_cast<uint32_t>(sizeof(font_alpha::Instance));
        if (bytes == 0) return;
        memcpy(data + batch.data_used, glyph_instances.data() + inst.first, bytes);
        batch.data_used += bytes;
      } else {
        memcpy(data + batch.data_used, &inst, sizeof(Instance));
        batch.data_used += sizeof(Instance);
      }
    }, cmd.instance);
  }

  /// What tells most draw states apart, hashed: the type, the blend mode, the texture drawn
  /// and the clip mask. Commands of one state have one hash (see sameDrawState).
  static auto drawStateHash(const DrawCommand& cmd) -> uint64_t {
    const void* texture = nullptr;
    const void* mask = nullptr;
    visitContents(cmd, [&]<typename C>(const C& c) {
      mask = c.s_mask.get();
      if constexpr (requires { c.s_texture; }) {
        texture = c.s_texture.get();
      }
      if constexpr (requires { c.s_segments; }) {
        texture = c.s_segments.get();
      }
    });
    uint64_t h = static_cast<uint64_t>(cmd.type) * 0x9E3779B97F4A7C15ull + static_cast<uint64_t>(cmd.blend_mode);
    h = (h ^ reinterpret_cast<uintptr_t>(texture)) * 0x9E3779B97F4A7C15ull;
    h = (h ^ reinterpret_cast<uintptr_t>(mask)) * 0x9E3779B97F4A7C15ull;
    return h;
  }

  /// The number of the command's draw state among those of the segment (BatchSort::State).
  /// The states of a bucket are looked through a bounded way; past that an equal state is
  /// taken for a new one, which costs a batch.
  auto drawStateOf(const DrawCommand& cmd) -> uint32_t {
    constexpr uint32_t MOST_LOOKED = 64;
    const uint64_t hash = drawStateHash(cmd);
    int32_t& last = sort.buckets[static_cast<size_t>(hash >> 40) & (BatchSort::BUCKETS - 1)];
    uint32_t looked = 0;
    for (int32_t si = last; si >= 0 && looked < MOST_LOOKED; si = sort.states[static_cast<size_t>(si)].next, looked++) {
      const BatchSort::State& state = sort.states[static_cast<size_t>(si)];
      if (state.hash == hash && sameDrawState(*state.first, cmd)) {
        return static_cast<uint32_t>(si);
      }
    }
    const auto si = static_cast<int32_t>(sort.states.size());
    sort.states.push_back({hash, &cmd, last});
    last = si;
    return static_cast<uint32_t>(si);
  }

  /// A float as a pixel boundary, within what an int holds (and a NaN as the lowest). No
  /// branch and no call: there are eight of these to a command, and std::floor is a call
  /// where there is no SSE4.1.
  static auto pixelFloor(float v) -> int32_t {
    v = v > -1e6f ? v : -1e6f;
    v = v < 1e6f ? v : 1e6f;
    const int32_t whole = static_cast<int32_t>(v);
    return whole - static_cast<int32_t>(static_cast<float>(whole) > v);
  }
  static auto pixelCeil(float v) -> int32_t {
    v = v > -1e6f ? v : -1e6f;
    v = v < 1e6f ? v : 1e6f;
    const int32_t whole = static_cast<int32_t>(v);
    return whole + static_cast<int32_t>(static_cast<float>(whole) < v);
  }

  /// The pixels a command can change: what two draws must share for their order to matter.
  ///
  /// Its bounds hold them, and are two pixels wider all around than its shape, for any shape.
  /// An upright rect is known better. Its edge is anti-aliased by the share of each pixel
  /// inside it (sdf_shape.hlsl: a box filter one pixel wide), which is 0 for a pixel the rect
  /// does not enter, and a draw that adds nothing with SrcOver leaves the pixel as it was. So
  /// it reaches the pixels its rect enters and no further: two pictures side by side, edge to
  /// edge, share none. A rounded one gets a pixel more: the coverage of an arc is measured
  /// along its normal, and next to a corner that reaches a little past the side.
  ///
  /// The rect is not read from the instance: it is the bounds less what they were widened
  /// by (reach_inset, set where the command is made), which are in the first cache line of
  /// a command that buildBatches reads anyway.
  static auto writeReach(const DrawCommand& c) -> PixelRect {
    const PixelRect reach = shapeReach(c);
    return c.clips_itself ? reach.intersect(pixelsOf(c.scissor)) : reach;
  }

  /// writeReach() of the draw under no scissor.
  static auto shapeReach(const DrawCommand& c) -> PixelRect {
    // Other blend modes may change a pixel they do not cover, and a replacing rect writes all
    // of its quad; a filtered layer is placed when it is encoded.
    if (c.reach_inset > 0.0f && c.blend_mode == BlendMode::SrcOver && !c.exact_scissor && !c.deferred_filter) {
      // An edge a thousandth of a pixel into the next one (a boundary that is not quite a
      // whole number after the transform) covers a thousandth of it: nothing an 8 or a 10
      // bit target can hold.
      constexpr float SLACK = 1.0f / 1024.0f;
      const float in = c.reach_inset + SLACK;
      const PixelRect reach {pixelFloor(c.bounds.min.x + in), pixelFloor(c.bounds.min.y + in), pixelCeil(c.bounds.max.x - in),
                             pixelCeil(c.bounds.max.y - in)};
      if (reach.x1 > reach.x0 && reach.y1 > reach.y0) return reach;
    }
    return {pixelFloor(c.bounds.min.x), pixelFloor(c.bounds.min.y), pixelCeil(c.bounds.max.x), pixelCeil(c.bounds.max.y)};
  }

  /// DrawCommand::reach_inset of a rect drawn with `transform`, whose bounds are two pixels
  /// wider than it. `flat`: a part that is all covered, exactly its pixels and no edge.
  static auto reachInset(const Matrix2D& transform, const Rounding& rounding, bool flat) -> float {
    if (transform.b != 0.0f || transform.c != 0.0f) return 0.0f;
    const bool rounded = !flat && (rounding.tl > 0.0f || rounding.tr > 0.0f || rounding.bl > 0.0f || rounding.br > 0.0f);
    return rounded ? 1.0f : 2.0f;
  }

  /// Where a batch is drawn among the batches of a segment: by level, and within a level in
  /// the order the batches were opened. Never 0, which the grid reads as "nothing here".
  static constexpr uint32_t MOST_LEVELS = 1u << 16;
  static constexpr uint32_t MOST_BATCHES_OF_LEVEL = (1u << 16) - 1;
  static auto batchOrder(uint32_t level, uint32_t index) -> uint32_t {
    return ((level << 16) | index) + 1;
  }
  static auto levelOf(uint32_t order) -> uint32_t {
    return (order - 1) >> 16;
  }

  /// Sorts the commands of a segment into batches: as few as their order allows.
  ///
  /// The order of two draws matters only if they can change the same pixel (writeReach), and
  /// then the later one has to be drawn in the same batch (the instances of a batch are drawn
  /// in the order of their commands) or in a later one. The grid gives every command the
  /// latest batch it shares a pixel with: its bound. It joins the earliest batch of its draw
  /// state at or after the bound, which leaves the most room for what is drawn over it.
  ///
  /// With none to join it opens one, and where that batch is drawn decides what can join it
  /// later. It is not put after every batch there is but one level above its bound - the
  /// first level for a draw on bare ground. The backgrounds of a grid of slots are one batch
  /// on the first level, their frames one on the second and their icons one on the third,
  /// however the draws are interleaved and whatever else is on the screen; opened last, the
  /// batch of the second icon would be above the frame of the third slot, and every slot
  /// would get batches of its own.
  ///
  /// Three passes: what sorting asks of the commands is read into keys; every key is given
  /// its batch, and the batches learn how much instance data they hold; the instances are
  /// written into one buffer, batch after batch. Nothing here allocates once the buffers have
  /// grown to the size of a frame.
  void buildBatches(std::span<DrawCommand* const> commands) {
    RG_TRACE_SCOPE("regfx::CanvasPrivate::buildBatches");
    readKeys(commands);
    // An order is 32 bits, a level and a place in it of 16 each. A segment that runs out of
    // either (65536 kinds of draw stacked on each other, or as many side by side) is sorted
    // again with every batch opened after all the others: an order for each, whatever the
    // segment is.
    if (!assignBatches(commands, true)) {
      assignBatches(commands, false);
    }
    writeInstances(commands);
  }

  /// The first pass of buildBatches. Nothing read of one command depends on another, so the
  /// processor fetches several at once; the sorting that follows is one long chain of each
  /// step waiting for the last, and waits for no memory.
  void readKeys(std::span<DrawCommand* const> commands) {
    sort.keys.resize(commands.size());
    sort.states.clear();
    sort.buckets.assign(BatchSort::BUCKETS, -1);
    for (size_t i = 0; i < commands.size(); i++) {
      const DrawCommand& cmd = *commands[i];
      sort.keys[i] = {writeReach(cmd), drawStateOf(cmd), instanceBytes(cmd), 0, cmd.scissor};
    }
  }

  /// The second pass of buildBatches: gives every command its batch and puts the batches in
  /// the order they are drawn in. False if `levels` were asked for and there is no room for
  /// them.
  auto assignBatches(std::span<DrawCommand* const> commands, bool levels) -> bool {
    batches.clear();
    sort.moved = false;
    if (commands.empty()) {
      return true;
    }

    sort.grid.reset(surface_size.width, surface_size.height);
    sort.last_batch.assign(sort.states.size(), -1);
    sort.batch_below.clear();
    sort.batch_above.clear();
    sort.orders.clear();
    sort.level_sizes.clear();

    // Where most draws open a batch of their own (a wall of pictures, each its own texture)
    // there is nothing to sort out, and the grid is told not to try: looked at every
    // WINDOW commands, so that a segment may be both.
    constexpr size_t WINDOW = 256;
    size_t window_end = WINDOW, opened = 0;

    for (size_t i = 0; i < commands.size(); i++) {
      if (i == window_end) {
        sort.grid.coarse = opened * 2 > WINDOW;
        window_end += WINDOW;
        opened = 0;
      }
      BatchSort::Key& key = sort.keys[i];
      const DrawCommand& cmd = *commands[i];
      const uint32_t bound = sort.grid.highestOrder(key.reach);

      int32_t found = findBatch(key, cmd, bound);
      if (found >= 0) {
        CommandBatch& batch = batches[static_cast<size_t>(found)];
        if (!(batch.scissor == key.scissor)) {
          batch.clip_bounds = unionBounds(batch.clip_bounds, cmd.clip_bounds);
          batch.scissor = toScissor(batch.clip_bounds, surface_size);
        }
        batch.reach = batch.reach.join(key.reach);
      } else {
        found = openBatch(key, cmd, bound, levels);
        if (found < 0) return false;
        opened++;
      }
      key.batch = static_cast<uint32_t>(found);
      batches[static_cast<size_t>(found)].data_bytes += key.bytes;
      sort.grid.add(key.reach, sort.orders[static_cast<size_t>(found)]);
    }

    orderBatches();
    return true;
  }

  /// The earliest batch the command may join that is not below anything it shares a pixel
  /// with (`bound`), or -1. Only the batches of its own draw state are looked at, so a scene
  /// of a few thousand draws that share nothing (covers, each its own texture) does not walk
  /// every batch for every draw: down from the last one to the bound, and up again to the
  /// first that takes the command.
  ///
  /// The list is walked a bounded way, whatever is in it: a segment of thousands of draws of
  /// one state that share no batch (each under its own scissor) would otherwise try each
  /// against all before it. A walk cut short misses a batch to join, which costs a batch and
  /// never the order of the draws: a batch is only joined at or above the bound.
  auto findBatch(const BatchSort::Key& key, const DrawCommand& cmd, uint32_t bound) const -> int32_t {
    constexpr uint32_t MOST_SEEN = 256;
    constexpr uint32_t MOST_TRIED = 32;
    int32_t lowest = -1;
    uint32_t seen = 0;
    for (int32_t bi = sort.last_batch[key.state]; bi >= 0 && sort.orders[static_cast<size_t>(bi)] >= bound && seen < MOST_SEEN;
         bi = sort.batch_below[static_cast<size_t>(bi)], seen++) {
      lowest = bi;
    }
    uint32_t tried = 0;
    for (int32_t bi = lowest; bi >= 0 && tried < MOST_TRIED; bi = sort.batch_above[static_cast<size_t>(bi)]) {
      if (sort.orders[static_cast<size_t>(bi)] < bound) continue; // (a list a little out of order: see openBatch)
      const CommandBatch& batch = batches[static_cast<size_t>(bi)];
      if (batch.scissor == key.scissor || canShareScissor(batch, cmd, key.reach)) {
        return bi;
      }
      tried++;
    }
    return -1;
  }

  /// Opens a batch for a command that found none to join: one level above its `bound`, or
  /// after every other batch without `levels`. -1 if there is no room among the levels.
  auto openBatch(const BatchSort::Key& key, const DrawCommand& cmd, uint32_t bound, bool levels) -> int32_t {
    const auto opened = static_cast<int32_t>(batches.size());
    uint32_t order = static_cast<uint32_t>(opened) + 1;
    if (levels) {
      uint32_t level = bound == 0 ? 0 : levelOf(bound) + 1;
      if (sort.grid.coarse && !sort.level_sizes.empty()) {
        // Nothing is being batched: the batches are left in the order of their draws (on
        // the last level, or one more when that is full), which is the order their
        // commands and textures lie in memory. Sorted by level they would be drawn
        // from all over it.
        const auto last = static_cast<uint32_t>(sort.level_sizes.size()) - 1;
        level = std::max(level, sort.level_sizes[last] < MOST_BATCHES_OF_LEVEL ? last : last + 1);
      }
      if (level >= MOST_LEVELS) return -1;
      if (sort.level_sizes.size() <= level) sort.level_sizes.resize(static_cast<size_t>(level) + 1, 0);
      if (sort.level_sizes[level] >= MOST_BATCHES_OF_LEVEL) return -1;
      order = batchOrder(level, sort.level_sizes[level]++);
    }

    CommandBatch& batch = batches.emplace_back();
    batch.type = cmd.type;
    batch.blend_mode = cmd.blend_mode;
    batch.clip_bounds = cmd.clip_bounds;
    batch.reach = key.reach;
    batch.scissor = cmd.scissor;
    batch.proto = &cmd;
    sort.orders.push_back(order);

    // Into the list of its state, under the batches drawn after it. As far as a bounded
    // walk gets: past that the list is a little out of order, which findBatch allows for.
    constexpr uint32_t MOST_PASSED = 64;
    int32_t above = -1, below = sort.last_batch[key.state];
    for (uint32_t passed = 0; below >= 0 && sort.orders[static_cast<size_t>(below)] > order && passed < MOST_PASSED; passed++) {
      above = below;
      below = sort.batch_below[static_cast<size_t>(below)];
    }
    sort.batch_below.push_back(below);
    sort.batch_above.push_back(above);
    if (below >= 0) sort.batch_above[static_cast<size_t>(below)] = opened;
    if (above >= 0) {
      sort.batch_below[static_cast<size_t>(above)] = opened;
    } else {
      sort.last_batch[key.state] = opened;
    }
    return opened;
  }

  /// Puts the batches in the order they are drawn in: level after level, and within a level
  /// as they were opened.
  void orderBatches() {
    if (sort.level_sizes.size() <= 1) return; // one level, or none: they are in order
    // `level_sizes` turns into where each level starts.
    uint32_t first = 0;
    for (uint32_t& level : sort.level_sizes) {
      const uint32_t count = level;
      level = first;
      first += count;
    }
    sort.in_order.resize(batches.size());
    for (size_t i = 0; i < batches.size(); i++) {
      const uint32_t order = sort.orders[i];
      const uint32_t at = sort.level_sizes[levelOf(order)] + ((order - 1) & 0xFFFFu);
      sort.in_order[at] = std::move(batches[i]);
      sort.orders[i] = at;
    }
    batches.swap(sort.in_order);
    sort.in_order.clear();
    // (The keys are not told where their batches went: that would be one more pass over
    // them. batchOf looks it up.)
    sort.moved = true;
    mergeBatches();
  }

  /// A batch is opened as low as its first command allows, and a command that has to be
  /// drawn higher cannot join it: the upper row of a hotbar lies on bare ground and the
  /// lower one over a shade, so the backgrounds, the frames and the icons of the two rows
  /// came out as two batches each. The lower batch could have been opened higher just as
  /// well - where the other one is - if nothing drawn in between shares a pixel with it.
  ///
  /// So, once the batches are in order: from the last one down, a batch goes into the next
  /// batch of its state above it when no batch between the two reaches its pixels. From the
  /// top, because what is drawn over a batch has to leave first: the icons of the upper row
  /// join those of the lower one, which frees the frames, which frees the backgrounds.
  ///
  /// A bounded look, like the rest of the sorting: a batch left where it is costs a draw.
  void mergeBatches() {
    const size_t count = batches.size();
    sort.next_same.assign(count, -1);
    bool any = false;
    for (int32_t last : sort.last_batch) {
      if (last < 0 || sort.batch_below[static_cast<size_t>(last)] < 0) continue; // one batch
      sort.places.clear();
      for (int32_t bi = last; bi >= 0; bi = sort.batch_below[static_cast<size_t>(bi)]) {
        sort.places.push_back(static_cast<int32_t>(sort.orders[static_cast<size_t>(bi)]));
      }
      std::sort(sort.places.begin(), sort.places.end());
      for (size_t i = 0; i + 1 < sort.places.size(); i++) {
        sort.next_same[static_cast<size_t>(sort.places[i])] = sort.places[i + 1];
      }
      any = true;
    }
    if (!any) return;

    // Two batches are told apart by their commands: the pixels a batch reaches as a whole
    // are those of everything between the first and the last of its draws - the digits over
    // a row of slots and a label at the bottom of the screen.
    sort.first_command.assign(count, -1);
    sort.next_command.resize(sort.keys.size());
    for (size_t i = sort.keys.size(); i-- > 0;) {
      int32_t& first = sort.first_command[sort.orders[sort.keys[i].batch]];
      sort.next_command[i] = first;
      first = static_cast<int32_t>(i);
    }
    constexpr size_t MOST_BETWEEN = 64;
    size_t looks_left = 4096 + 4 * sort.keys.size(); // pairs of commands compared
    const auto share_pixel = [&](size_t a, size_t b) -> bool {
      if (batches[a].reach.intersect(batches[b].reach).empty()) return false;
      for (int32_t i = sort.first_command[a]; i >= 0; i = sort.next_command[static_cast<size_t>(i)]) {
        const PixelRect& reach = sort.keys[static_cast<size_t>(i)].reach;
        if (reach.intersect(batches[b].reach).empty()) continue;
        for (int32_t j = sort.first_command[b]; j >= 0; j = sort.next_command[static_cast<size_t>(j)]) {
          if (looks_left == 0) return true; // not known: as if they did
          looks_left--;
          if (!reach.intersect(sort.keys[static_cast<size_t>(j)].reach).empty()) return true;
        }
      }
      return false;
    };
    sort.merged_into.assign(count, -1);
    bool merged = false;
    for (size_t at = count; at-- > 0;) {
      int32_t into = sort.next_same[at];
      if (into < 0) continue;
      while (sort.merged_into[static_cast<size_t>(into)] >= 0) into = sort.merged_into[static_cast<size_t>(into)];
      const size_t above = static_cast<size_t>(into);
      if (above - at - 1 > MOST_BETWEEN || looks_left == 0) continue;
      CommandBatch& batch = batches[at];
      CommandBatch& target = batches[above];
      if (!(batch.scissor == target.scissor)) {
        // As canShareScissor: one scissor for both uncovers nothing either had cut away.
        if (batch.proto->exact_scissor || target.proto->exact_scissor) continue;
        const PixelRect own = pixelsOf(batch.scissor), other = pixelsOf(target.scissor);
        const PixelRect both = own.join(other);
        const PixelRect shown = batch.reach.intersect(both), target_shown = target.reach.intersect(both);
        if ((!shown.empty() && !own.contains(shown)) || (!target_shown.empty() && !other.contains(target_shown))) continue;
      }
      bool free = true;
      for (size_t between = at + 1; between < above && free; between++) {
        free = sort.merged_into[between] >= 0 || !share_pixel(at, between);
      }
      if (!free) continue;
      if (!(batch.scissor == target.scissor)) {
        target.clip_bounds = unionBounds(target.clip_bounds, batch.clip_bounds);
        target.scissor = toScissor(target.clip_bounds, surface_size);
      }
      target.reach = target.reach.join(batch.reach);
      target.data_bytes += batch.data_bytes;
      int32_t* end = &sort.first_command[above];
      while (*end >= 0) end = &sort.next_command[static_cast<size_t>(*end)];
      *end = sort.first_command[at];
      sort.merged_into[at] = into;
      merged = true;
    }
    if (!merged) return;

    // The batches that are left move together; `next_same` turns into where each place went.
    size_t kept = 0;
    for (size_t at = 0; at < count; at++) {
      if (sort.merged_into[at] >= 0) continue;
      sort.next_same[at] = static_cast<int32_t>(kept);
      if (kept != at) batches[kept] = std::move(batches[at]);
      kept++;
    }
    batches.resize(kept);
    for (size_t at = 0; at < count; at++) {
      int32_t into = sort.merged_into[at];
      if (into < 0) continue;
      while (sort.merged_into[static_cast<size_t>(into)] >= 0) into = sort.merged_into[static_cast<size_t>(into)];
      sort.next_same[at] = sort.next_same[static_cast<size_t>(into)];
    }
    for (uint32_t& order : sort.orders) {
      order = static_cast<uint32_t>(sort.next_same[order]);
    }
  }

  /// The batch a command was given, where orderBatches left it.
  auto batchOf(const BatchSort::Key& key) -> CommandBatch& {
    return batches[sort.moved ? sort.orders[key.batch] : key.batch];
  }

  /// The third pass of buildBatches: lays the batches out in batch_instances and writes the
  /// instances of the commands into them.
  void writeInstances(std::span<DrawCommand* const> commands) {
    // Batches lie back to back, on 4 byte boundaries (what a vertex buffer offset needs on
    // every backend; every instance is a multiple of 4 bytes): the batches of one type that
    // follow each other are then whole instances apart, and a backend that draws them with a
    // first instance (Vulkan) does not bind the buffer again for each of them.
    uint32_t total = 0;
    for (CommandBatch& batch : batches) {
      batch.data_first = total;
      total += (batch.data_bytes + 3u) & ~3u;
    }
    batch_instances.resize(total);
    for (size_t i = 0; i < commands.size(); i++) {
      writeInstance(batchOf(sort.keys[i]), *commands[i]);
    }
  }

  /// Sends the instances of the batches to the GPU: neighbouring batches in one piece, as
  /// they lie in batch_instances. One long write instead of one per batch - the memory is
  /// write-combined, and a short write followed by anything else is a flush of its own.
  void uploadBatchInstances(TransientBuffer& vertex_buffer) {
    RG_TRACE_SCOPE("regfx::CanvasPrivate::uploadBatchInstances");
    size_t i = 0;
    while (i < batches.size()) {
      if (batches[i].type == CommandType::Path || batches[i].data_used == 0 || batches[i].data_used > MAX_INSTANCE_UPLOAD) {
        ++i;
        continue;
      }
      const uint32_t first = batches[i].data_first;
      uint32_t end = first + batches[i].data_used;
      size_t j = i + 1;
      while (j < batches.size() && batches[j].type != CommandType::Path &&
             batches[j].data_first + batches[j].data_used - first <= MAX_INSTANCE_UPLOAD) {
        if (batches[j].data_used != 0) {
          end = batches[j].data_first + batches[j].data_used;
        }
        ++j;
      }
      const BufferView view = vertex_buffer.emplace(std::span<const uint8_t>(batch_instances.data() + first, end - first), 16);
      if (view.buffer) {
        for (size_t k = i; k < j; ++k) {
          if (batches[k].data_used == 0) continue;
          batches[k].uploaded = BufferView {view.buffer, Range {view.range.offset + (batches[k].data_first - first), batches[k].data_used}};
        }
      }
      i = j;
    }
  }

  /// The stops of a gradient, whichever way it was given them (Gradient::stop_colors or the
  /// eight it holds).
  struct GradientStops {
    const Color* colors = nullptr;
    const float* offsets = nullptr; // null: spread evenly
    size_t count = 0;

    /// Two stops at 0 and 1: a lerp in the shader. Everything else needs a color ramp.
    auto simple() const -> bool {
      return count == 2 && (!offsets || (offsets[0] == 0.0f && offsets[1] == 1.0f));
    }
  };

  static auto stopsOf(const Gradient& gradient) -> GradientStops {
    GradientStops s;
    if (!gradient.stop_colors.empty()) {
      s.colors = gradient.stop_colors.data();
      s.count = gradient.stop_colors.size();
      if (gradient.stop_offsets.size() == s.count) {
        s.offsets = gradient.stop_offsets.data();
      }
    } else {
      s.colors = gradient.colors;
      s.count = std::min<size_t>(gradient.stop_count, 8);
      // Offsets that do not increase mean "not set": spread the stops evenly.
      if (s.count >= 2 && gradient.stops[s.count - 1] > gradient.stops[0]) {
        s.offsets = gradient.stops;
      }
    }
    return s;
  }

  /// The row of the context's ramp texture that holds the stops as `paint` draws them. No
  /// texture when there is no room for it: the gradient is then drawn from its first to its
  /// last color.
  auto gradientRamp(const Paint& paint, const GradientStops& stops) -> GradientRamp {
    ramp_colors.clear();
    for (size_t i = 0; i < stops.count; i++) {
      ramp_colors.push_back(paintColor(paint, stops.colors[i]));
    }
    return context->gradient_cache.get(context, ramp_colors, stops.offsets);
  }

  static auto toSimpleGradient(const Gradient& gradient, const GradientStops& stops, const vec2& half_extent) -> SimpleGradient {
    return SimpleGradient {
        gradient.radial,
        stops.colors[0],
        gradient.start - half_extent,
        (gradient.end - half_extent) - (gradient.start - half_extent),
        stops.colors[stops.count - 1],
    };
  }

  template<class Contents, class Instance>
  void applyFill(Contents& data, Instance& instance, const Paint& paint, const vec2& extent) {
    setColor(instance, paintColor(paint, paint.color));
    data.fragment_ubo.u_fillMode = FM_SOLID;
    if constexpr (requires { data.fragment_ubo.u_ditherScale; }) {
      data.fragment_ubo.u_ditherScale = dither_scale;
    }

    if (auto* gradient = std::get_if<Gradient>(&paint.color_source.fill)) {
      const GradientStops stops = stopsOf(*gradient);
      if (stops.count >= 2) {
        vec2 half_extent = extent * 0.5f;

        auto simple_grad = toSimpleGradient(*gradient, stops, half_extent);
        simple_grad.color = paintColor(paint, simple_grad.color);
        simple_grad.second_color = paintColor(paint, simple_grad.second_color);
        setColor(instance, simple_grad.color);
        data.fragment_ubo.u_fillMode = simple_grad.radial ? FM_RADIAL : FM_LINEAR;
        data.fragment_ubo.u_gradientData.x = simple_grad.start.x;
        data.fragment_ubo.u_gradientData.y = simple_grad.start.y;
        data.fragment_ubo.u_gradientData.z = simple_grad.direction.x;
        data.fragment_ubo.u_gradientData.w = simple_grad.direction.y;
        data.fragment_ubo.u_gradientColor.r = simple_grad.second_color.r;
        data.fragment_ubo.u_gradientColor.g = simple_grad.second_color.g;
        data.fragment_ubo.u_gradientColor.b = simple_grad.second_color.b;
        data.fragment_ubo.u_gradientColor.a = simple_grad.second_color.a;
        // More than a lerp of two colors: a ramp, for the programs that can sample one (the
        // others go from the first color to the last).
        if constexpr (requires { data.s_lut; }) {
          if (!stops.simple()) {
            GradientRamp ramp = gradientRamp(paint, stops);
            if (ramp.texture) {
              data.s_lut = std::move(ramp.texture);
              data.fragment_ubo.u_fillMode |= FM_LUT;
              data.fragment_ubo.u_gradientColor = {ramp.uv.x, ramp.uv.y, ramp.uv.z, 0.0f};
            }
          }
        }
      } else if (stops.count == 1) {
        setColor(instance, paintColor(paint, stops.colors[0]));
      }
    }
  }

  void drawRectBasic(const Paint& paint, const Rect& rect, const Rounding& rounding) {
    Matrix2D transform = current_state.matrix;
    transform.translate(rect.min_x, rect.min_y);

    const vec2 extent {
        rect.max_x - rect.min_x,
        rect.max_y - rect.min_y,
    };

    const auto* texture_fill = std::get_if<TextureFill>(&paint.color_source.fill);
    if (texture_fill && texture_fill->picture && texture_fill->picture->texture) {
      auto& cmd = newCommand<SdfTextureContents>(paint.blend_mode);
      cmd.bounds = inflateBounds(computeBounds(transform, extent), 2.0f);

      auto& sdf = cmd.contents;
      auto& inst = cmd.instance.emplace<sdf_texture::Instance>();

      sdf.s_texture = texture_fill->picture->texture;
      sdf.s_sampler = context->getSampler(texture_fill->sampling);

      setTransform(inst, transform);
      inst.a_bounds = extent;
      inst.a_shape = SHAPE_RECT;
      inst.a_thickness = paint.style == PaintStyle::Stroke ? paint.stroke.width : 0.0f;
      inst.a_rounding = {rounding.tl, rounding.tr, rounding.bl, rounding.br};
      inst.a_uv.x = texture_fill->picture->uv.min.x;
      inst.a_uv.y = texture_fill->picture->uv.min.y;
      inst.a_uv.z = texture_fill->picture->uv.max.x;
      inst.a_uv.w = texture_fill->picture->uv.max.y;

      sdf.vertex_ubo.u_rtMatrix = rt_matrix;

      applyFill(sdf, inst, paint, extent);

      sdf.fragment_ubo.u_blendMode = BM_FILL_AS_ALPHA;
      addCommand(cmd);
    } else {
      const bool stroke = paint.style == PaintStyle::Stroke;
      const float thickness = stroke ? paint.stroke.width : 0.0f;
      if (stroke && mergeBorder(paint, transform, extent, rounding)) return;

      // What the fill is, for a border that may follow it (rememberFill).
      vec4 fill_color {};
      bool solid_over = false;
      bool all_opaque = true; // every part a solid, opaque colour
      const auto setup = [&](SdfColorContents& sdf, sdf_color::Instance& inst) -> bool {
        applyFill(sdf, inst, paint, extent);
        sdf.fragment_ubo.u_blendMode = BM_IGNORE;
        applyDualSource(sdf, paint.blend_mode);
        // A clear colour drawn over what is there changes nothing, on every pixel it reaches.
        if (paint.blend_mode == BlendMode::SrcOver && !sdf.dual_source && sdf.fragment_ubo.u_fillMode == FM_SOLID &&
            inst.a_color.w <= 0.0f) {
          return false;
        }
        if (sdf.dual_source || sdf.fragment_ubo.u_fillMode != FM_SOLID || inst.a_color.w < 1.0f) all_opaque = false;
        fill_color = inst.a_color;
        solid_over = sdf.fragment_ubo.u_fillMode == FM_SOLID && !sdf.dual_source;
        return true;
      };
      uint32_t added = 0;
      const auto emit = [&](const Rect* part, bool inside) {
        added += emitRectPart<SdfColorContents>(paint.blend_mode, transform, extent, rounding, thickness, part, inside, setup) ? 1 : 0;
      };
      // An opaque solid fill hides what is under it (cullBelow): where it is square, all of its
      // pixels; where it is rounded, those inside its corners.
      const bool opaque = paint.style == PaintStyle::Fill && transform.b == 0.0f && transform.c == 0.0f &&
                          (paint.blend_mode == BlendMode::SrcOver || paint.blend_mode == BlendMode::Src);
      const auto cull = [&](const Rect& local) {
        if (!opaque || !all_opaque || added == 0) return;
        const BoundingBox box = computeBounds(transform, local);
        cullBelow({{std::ceil(box.min.x), std::ceil(box.min.y)}, {std::floor(box.max.x), std::floor(box.max.y)}}, added, nullptr);
      };
      const bool square = rounding.tl <= 0.0f && rounding.tr <= 0.0f && rounding.bl <= 0.0f && rounding.br <= 0.0f;

      // A large fill: most of its pixels are well inside the shape, where the coverage is 1
      // and working it out per pixel is the bulk of the fragment shader. The inside goes out
      // as a part of its own that skips it, the edge as four strips around it (one batch,
      // five instances).
      //
      // A large stroke (a border; it lies inside the rect): within its inner edge it covers
      // nothing, and its quad would work a coverage of 0 out for every pixel there, which is
      // most of them. The four strips around that hole are drawn and the hole is not (one
      // batch, four instances). The same pixels either way.
      bool split = false;
      if (paint.style == PaintStyle::Fill || stroke) {
        if (const std::optional<Rect> hole = splitHole(transform, extent, rounding, thickness)) {
          if (!stroke) emit(&*hole, true);
          forEachStrip(*hole, [&](const Rect& strip) { emit(&strip, false); });
          split = true;
          if (!stroke) {
            const float hx = extent.x * 0.5f, hy = extent.y * 0.5f;
            cull(square ? Rect {0.0f, 0.0f, extent.x, extent.y}
                        : Rect {hole->min_x + hx, hole->min_y + hy, hole->max_x + hx, hole->max_y + hy});
          }
        }
      }
      if (!split) emit(nullptr, false);

      if (paint.style == PaintStyle::Fill) {
        if (solid_over && paint.blend_mode == BlendMode::SrcOver) {
          rememberFill(transform, extent, rounding, fill_color, added);
        } else {
          pending_fill.layer = nullptr;
        }
      }
    }
  }

  /// One SDF rect command: the whole shape, or with `part` the piece of it to draw (in its
  /// centered local space); `inside` says that every pixel of the part is fully covered.
  /// `setup` gives it its colour and fill. False if it was culled.
  template<class CONTENTS, class SETUP>
  auto emitRectPart(BlendMode blend_mode, const Matrix2D& transform, const vec2& extent, const Rounding& rounding,
                    float thickness, const Rect* part, bool inside, SETUP&& setup) -> bool {
    auto& cmd = newCommand<CONTENTS>(blend_mode);
    auto& sdf = cmd.contents;
    auto& inst = cmd.instance.template emplace<typename CONTENTS::Instance>();

    setTransform(inst, transform);
    inst.a_bounds = extent;
    if constexpr (requires { inst.a_shape; }) {
      inst.a_shape = SHAPE_RECT;
    }
    inst.a_thickness = thickness;
    inst.a_rounding = {rounding.tl, rounding.tr, rounding.bl, rounding.br};
    if (part) {
      const float hx = extent.x * 0.5f, hy = extent.y * 0.5f;
      // The shader clips in the local space of the rect, whose origin is its corner.
      inst.a_clip = {part->min_x + hx, part->min_y + hy, part->max_x + hx, part->max_y + hy};
      if (inside) {
        inst.a_thickness = -1.0f;
      }
      const Rect local {std::max(part->min_x, -hx) + hx, std::max(part->min_y, -hy) + hy,
                        std::min(part->max_x, hx) + hx, std::min(part->max_y, hy) + hy};
      cmd.bounds = inflateBounds(computeBounds(transform, local), 2.0f);
    } else {
      cmd.bounds = inflateBounds(computeBounds(transform, extent), 2.0f);
    }
    cmd.reach_inset = reachInset(transform, rounding, part && inside);

    sdf.vertex_ubo.u_rtMatrix = rt_matrix;
    // A `setup` that returns false says the part would change nothing: it goes.
    if constexpr (std::is_same_v<decltype(setup(sdf, inst)), bool>) {
      if (!setup(sdf, inst)) {
        dropCommand(cmd);
        return false;
      }
    } else {
      setup(sdf, inst);
    }
    return addCommand(cmd);
  }

  /// The inside part of a split rect (PAPER.md, section 4.1), or nothing if the rect is not
  /// worth splitting. `width` is how far in the inside has to start: 0 for a fill, the width
  /// of a stroke or of the border of a fill. It is the rect inscribed between the corner arcs
  /// of the edge `width` in (its arcs as large as the outer ones at most), two pixels further
  /// in, where the coverage of the shape is exactly 1 and that of the band between the two
  /// edges exactly 0 (INV-2). Axis-aligned only: the parts meet on lines the vertex stage
  /// reproduces exactly (INV-3).
  static auto splitHole(const Matrix2D& transform, const vec2& extent, const Rounding& rounding, float width) -> std::optional<Rect> {
    if (transform.b != 0.0f || transform.c != 0.0f) return std::nullopt;
    const float sx = std::abs(transform.a), sy = std::abs(transform.d);
    const float hx = extent.x * 0.5f, hy = extent.y * 0.5f;
    const float max_r = std::min(std::max({rounding.tl, rounding.tr, rounding.bl, rounding.br, 0.0f}), std::min(hx, hy));
    const float in = max_r * 0.2929f + width;
    const float ix = in + 2.0f / std::max(sx, 1e-6f), iy = in + 2.0f / std::max(sy, 1e-6f);
    const Rect hole {-hx + ix, -hy + iy, hx - ix, hy - iy};
    const float hole_w = hole.max_x - hole.min_x, hole_h = hole.max_y - hole.min_y;
    if (!(hole_w > 0.0f && hole_h > 0.0f && hole_w * sx * hole_h * sy >= SPLIT_FILL_MIN_PIXELS)) return std::nullopt;
    return hole;
  }

  /// The four edge strips around the inside part `hole` of a split rect.
  template<class F>
  static void forEachStrip(const Rect& hole, F&& f) {
    constexpr float BIG = 1e30f;
    f(Rect {-BIG, -BIG, BIG, hole.min_y});              // top
    f(Rect {-BIG, hole.max_y, BIG, BIG});               // bottom
    f(Rect {-BIG, hole.min_y, hole.min_x, hole.max_y}); // left
    f(Rect {hole.max_x, hole.min_y, BIG, hole.max_y});  // right
  }

  // -------------------------------------------------------------------------------------------
  // A fill with a border over it (PAPER.md, section 3.3)
  //
  // A fill and a stroke of the same rect share their outer edge. Drawn as two shapes, each
  // anti-aliased by its own coverage, a pixel the edge cuts in half is 0.5 border + 0.25 fill
  // + 0.25 of what is under it instead of 0.5 border + 0.5 under: a fringe of the fill colour
  // around every bordered box. The stroke that comes right after such a fill is drawn with it
  // as one shape instead (sdf_border), which has no fringe. Nothing is asked of the caller.
  // -------------------------------------------------------------------------------------------

  /// The last fill drawRectBasic recorded, while a border can still be merged into it: its
  /// commands are the last ones of the current segment of `layer`.
  struct PendingFill {
    Layer* layer = nullptr; // null: there is none
    const DrawCommand* last = nullptr;
    size_t segments = 0;  // layer->segments.size() after the fill
    size_t commands = 0;  // ... and the current segment's commands.size()
    uint32_t count = 0;   // the commands of the fill, at the end of that segment
    // The clip state it was drawn under (see clipStateMatches).
    uint32_t clip_first = 0;
    uint32_t clip_count = 0;
    uint64_t clip_serial = 0;
    Rect clip_rect {};
    Matrix2D transform;
    vec2 extent {};
    Rounding rounding;
    vec4 color {}; // as the instances carry it: unpremultiplied, in the working space
  };
  PendingFill pending_fill;
  /// Counts the clip masks set (pushClip, clearClips): two draws with the same clip range of
  /// the stack and the same count were drawn under the same masks.
  uint64_t clip_serial = 0;

  /// A solid source-over fill of a rect was just recorded (`count` commands, maybe 0).
  void rememberFill(const Matrix2D& transform, const vec2& extent, const Rounding& rounding, const vec4& color, uint32_t count) {
    pending_fill.layer = nullptr;
    Layer* layer = current_state.layer;
    if (count == 0 || !layer || layer->segments.empty() || !context->getProgramSdfBorder()) return;
    const Segment& seg = layer->segments.back();
    if (seg.commands.size() < count) return;
    pending_fill.layer = layer;
    pending_fill.last = seg.commands.back();
    pending_fill.segments = layer->segments.size();
    pending_fill.commands = seg.commands.size();
    pending_fill.count = count;
    pending_fill.clip_first = current_state.clip_first;
    pending_fill.clip_count = current_state.clip_count;
    pending_fill.clip_serial = clip_serial;
    pending_fill.clip_rect = current_state.clip_rect;
    pending_fill.transform = transform;
    pending_fill.extent = extent;
    pending_fill.rounding = rounding;
    pending_fill.color = color;
  }

  /// The colour a paint draws with if it is one colour (no gradient, no texture), as an
  /// instance carries it.
  auto solidPaintColor(const Paint& paint) -> std::optional<Color> {
    const auto* texture_fill = std::get_if<TextureFill>(&paint.color_source.fill);
    if (texture_fill && texture_fill->picture && texture_fill->picture->texture) return std::nullopt;
    if (const auto* gradient = std::get_if<Gradient>(&paint.color_source.fill)) {
      const GradientStops stops = stopsOf(*gradient);
      if (stops.count >= 2) return std::nullopt;
      if (stops.count == 1) return paintColor(paint, stops.colors[0]);
    }
    return paintColor(paint, paint.color);
  }

  /// Draws a stroke of a rect together with the fill recorded right before it, if that was a
  /// fill of the same rect (the same transform, size and corners) under the same clip, both
  /// solid and source-over, with nothing recorded in between. The commands of the fill are
  /// taken back and the two go out as one shape. False if they do not merge: the stroke is
  /// then drawn as a shape of its own.
  auto mergeBorder(const Paint& paint, const Matrix2D& transform, const vec2& extent, const Rounding& rounding) -> bool {
    if (!pending_fill.layer || paint.blend_mode != BlendMode::SrcOver || !(paint.stroke.width > 0.0f)) return false;
    const PendingFill fill = pending_fill;
    pending_fill.layer = nullptr;
    if (!fillMatches(fill, transform, extent, rounding)) return false;
    const std::optional<Color> border = solidPaintColor(paint);
    if (!border) return false;

    Segment& seg = fill.layer->segments.back();
    for (uint32_t i = 0; i < fill.count; i++) {
      DrawCommand* cmd = seg.commands.back();
      seg.commands.pop_back();
      dropCommand(*cmd); // the last of its list (nothing was recorded since): it goes
    }
    drawFillWithBorder(transform, extent, rounding, fill.color, *border, paint.stroke.width);
    return true;
  }

  /// Nothing was recorded since `fill`, and a stroke with this geometry under the current
  /// state would be drawn where the fill was.
  auto fillMatches(const PendingFill& fill, const Matrix2D& transform, const vec2& extent, const Rounding& rounding) const -> bool {
    Layer* layer = current_state.layer;
    if (fill.layer != layer || layer->culled || layer->segments.size() != fill.segments) return false;
    const Segment& seg = layer->segments.back();
    if (seg.commands.size() != fill.commands || seg.commands.back() != fill.last) return false;
    if (fill.clip_first != current_state.clip_first || fill.clip_count != current_state.clip_count ||
        fill.clip_serial != clip_serial || fill.clip_rect.min_x != current_state.clip_rect.min_x ||
        fill.clip_rect.min_y != current_state.clip_rect.min_y || fill.clip_rect.max_x != current_state.clip_rect.max_x ||
        fill.clip_rect.max_y != current_state.clip_rect.max_y) {
      return false;
    }
    const Matrix2D& a = fill.transform;
    return a.a == transform.a && a.b == transform.b && a.c == transform.c && a.d == transform.d &&
           a.tx == transform.tx && a.ty == transform.ty && fill.extent.x == extent.x && fill.extent.y == extent.y &&
           fill.rounding.tl == rounding.tl && fill.rounding.tr == rounding.tr && fill.rounding.bl == rounding.bl &&
           fill.rounding.br == rounding.br;
  }

  /// A solid fill `fill` with a solid border `border`, `width` wide inside the rect, source
  /// over. A large one is split as a stroke is: the inside, which only the fill reaches, on the
  /// ordinary program, the edge strips on sdf_border; a small one is one sdf_border shape.
  void drawFillWithBorder(const Matrix2D& transform, const vec2& extent, const Rounding& rounding,
                          const vec4& fill, const Color& border, float width) {
    const auto fill_setup = [&](SdfColorContents& sdf, sdf_color::Instance& inst) {
      inst.a_color = fill;
      sdf.fragment_ubo.u_fillMode = FM_SOLID;
      sdf.fragment_ubo.u_ditherScale = dither_scale;
      sdf.fragment_ubo.u_blendMode = BM_IGNORE;
    };
    const auto border_setup = [&](SdfBorderContents& sdf, sdf_border::Instance& inst) {
      inst.a_color = fill;
      inst.a_border_color = {border.r, border.g, border.b, border.a};
      sdf.fragment_ubo.u_fillMode = FM_SOLID;
      sdf.fragment_ubo.u_ditherScale = dither_scale;
      sdf.fragment_ubo.u_blendMode = BM_IGNORE;
    };
    if (const std::optional<Rect> hole = splitHole(transform, extent, rounding, width)) {
      emitRectPart<SdfColorContents>(BlendMode::SrcOver, transform, extent, rounding, 0.0f, &*hole, true, fill_setup);
      forEachStrip(*hole, [&](const Rect& strip) {
        emitRectPart<SdfBorderContents>(BlendMode::SrcOver, transform, extent, rounding, width, &strip, false, border_setup);
      });
      return;
    }
    emitRectPart<SdfBorderContents>(BlendMode::SrcOver, transform, extent, rounding, width, nullptr, false, border_setup);
  }

  /// Half a texel of an atlas page in uv units: glyph quads are grown by it (see makeGlyphInstance).
  static auto halfTexel(const Texture& atlas_texture) -> vec2 {
    const TextureDesc& texture_desc = atlas_texture.getDesc();
    return vec2(0.5f / texture_desc.size.width, 0.5f / texture_desc.size.height);
  }

  /// The instance of an alpha glyph (all of it but the colour) and its device bounds.
  /// `half_texel`: halfTexel() of the glyph's atlas page.
  static auto makeGlyphInstance(const Matrix2D& glyph_transform, const Glyph& glyph, vec2 half_texel,
                                font_alpha::Instance& inst, vec2& extent) -> BoundingBox {
    // The quad is grown by half a device pixel on each side, and its uv rect by half a texel.
    inst.a_uv.x = glyph.uv.min.x - half_texel.x;
    inst.a_uv.y = glyph.uv.min.y - half_texel.y;
    inst.a_uv.z = glyph.uv.max.x + half_texel.x;
    inst.a_uv.w = glyph.uv.max.y + half_texel.y;

    Matrix2D transform = glyph_transform;

    // A translation, which is what drawGlyphsImpl makes of every glyph but a bitmap strike:
    // a pixel is a unit, and the bounds are the quad's own.
    if (transform.a == 1.0f && transform.d == 1.0f && transform.b == 0.0f && transform.c == 0.0f) {
      transform.tx -= 0.5f;
      transform.ty -= 0.5f;
      extent = vec2(glyph.width + 1.0f, glyph.height + 1.0f);
      setTransform(inst, transform);
      inst.a_bounds = extent;
      BoundingBox bounds;
      bounds.min = {transform.tx, transform.ty};
      bounds.max = {transform.tx + extent.x, transform.ty + extent.y};
      return inflateBounds(bounds, 2.0f);
    }

    // Atlas glyphs are almost always axis aligned: no square roots then.
    const bool axis_aligned = transform.b == 0.0f && transform.c == 0.0f;
    float scale_x = axis_aligned ? std::abs(transform.a) : sqrtf(transform.a * transform.a + transform.b * transform.b);
    float scale_y = axis_aligned ? std::abs(transform.d) : sqrtf(transform.c * transform.c + transform.d * transform.d);
    float offset_x = 0.5f / scale_x;
    float offset_y = 0.5f / scale_y;

    transform.translate(-offset_x, -offset_y);

    extent = vec2(glyph.width + offset_x * 2.0f, glyph.height + offset_y * 2.0f);

    setTransform(inst, transform);
    inst.a_bounds = extent;
    return inflateBounds(computeBounds(transform, extent), 2.0f);
  }

  /// What the glyphs of an atlas page are drawn with.
  auto glyphContents(const Arc<Texture>& atlas_texture) const -> FontAlphaContents {
    FontAlphaContents font_cmd;
    font_cmd.s_texture = atlas_texture;
    font_cmd.s_mask = nullptr;
    font_cmd.vertex_ubo.u_rtMatrix = rt_matrix;
    // The correction makes up for blending in an encoded space; linear surfaces need none.
    font_cmd.fragment_ubo.u_textContrast = working_space.transfer.isLinear() ? -1.0f : TEXT_CONTRAST;
    return font_cmd;
  }

  /// One glyph as a command of its own: a gradient is laid out over each glyph's own box, so
  /// the glyphs of a gradient text share nothing. Everything else goes through GlyphRunRecorder.
  void drawGlyphImpl(const Paint& paint, const Matrix2D& glyph_transform, const Glyph& glyph, const Arc<Texture>& atlas_texture) {
    auto& cmd = newCommand<FontAlphaContents>(paint.blend_mode);

    auto& font_cmd = cmd.contents = glyphContents(atlas_texture);
    auto& inst = cmd.instance.emplace<font_alpha::Instance>();
    vec2 extent;
    cmd.bounds = makeGlyphInstance(glyph_transform, glyph, halfTexel(*atlas_texture), inst, extent);

    applyFill(font_cmd, inst, paint, extent);

    addCommand(cmd);
  }

  /// Collects the alpha glyphs of a text draw into as few commands as their atlas pages allow
  /// (see GlyphRun). Glyphs come in the order they are drawn; whatever else is drawn in
  /// between (a colour glyph) has to be preceded by flush().
  struct GlyphRunRecorder {
    CanvasPrivate& canvas;
    const Paint& paint;
    Matrix2D run_transform; // of the text, for the clip code
    BoundingBox clip;       // glyphs outside it are not recorded at all
    FontAlphaContents fill; // the fill mode of the paint
    font_alpha::Instance prototype {}; // the colour of the paint
    /// The page of the glyphs since the last flush: the atlas holds it for the recording, and
    /// only the command made of them takes a reference of its own.
    const Arc<Texture>* atlas = nullptr;
    vec2 half_texel {}; // of `atlas`
    uint32_t first = 0;
    BoundingBox bounds {};

    GlyphRunRecorder(CanvasPrivate& canvas_in, const Paint& paint_in, const Matrix2D& run_transform_in)
        : canvas(canvas_in), paint(paint_in), run_transform(run_transform_in), clip(canvas_in.getClipBounds()),
          first(static_cast<uint32_t>(canvas_in.glyph_instances.size())) {
      canvas.applyFill(fill, prototype, paint, vec2(1.0f, 1.0f));
    }

    void add(const Matrix2D& glyph_transform, const Glyph& glyph, const Arc<Texture>& atlas_texture) {
      if (&atlas_texture != atlas) {
        flush();
        atlas = &atlas_texture;
        half_texel = halfTexel(*atlas_texture);
      }
      font_alpha::Instance inst = prototype;
      vec2 extent;
      const BoundingBox glyph_bounds = makeGlyphInstance(glyph_transform, glyph, half_texel, inst, extent);
      if (glyph_bounds.max.x <= clip.min.x || glyph_bounds.min.x >= clip.max.x ||
          glyph_bounds.max.y <= clip.min.y || glyph_bounds.min.y >= clip.max.y) {
        return;
      }
      bounds = canvas.glyph_instances.size() == first ? glyph_bounds : unionBounds(bounds, glyph_bounds);
      canvas.glyph_instances.push_back(inst);
    }

    void flush() {
      const uint32_t end = static_cast<uint32_t>(canvas.glyph_instances.size());
      if (end == first) return;
      auto& cmd = canvas.newCommand<FontAlphaContents>(paint.blend_mode);
      cmd.bounds = bounds;
      auto& font_cmd = cmd.contents = canvas.glyphContents(*atlas);
      font_cmd.fragment_ubo.u_fillMode = fill.fragment_ubo.u_fillMode;
      GlyphRun run;
      setTransform(run, run_transform);
      run.first = first;
      run.count = end - first;
      cmd.instance = run;
      // A run the clip took whole leaves nothing behind.
      if (!canvas.addCommand(cmd)) {
        canvas.glyph_instances.resize(first);
      }
      first = static_cast<uint32_t>(canvas.glyph_instances.size());
    }
  };

  /// Color glyphs (emoji) are RGBA images: draw them through the textured-rect pipeline,
  /// modulated by the paint alpha only.
  void drawColorGlyphImpl(const Paint& paint, const Matrix2D& glyph_transform, const Glyph& glyph, const Arc<Texture>& atlas_texture) {
    const vec2 extent(glyph.width, glyph.height);

    auto& cmd = newCommand<SdfTextureContents>(paint.blend_mode);
    cmd.bounds = inflateBounds(computeBounds(glyph_transform, extent), 2.0f);

    auto& sdf = cmd.contents;
    auto& inst = cmd.instance.emplace<sdf_texture::Instance>();

    sdf.s_texture = atlas_texture;
    sdf.s_sampler = context->getSampler(FilterMode::Linear);

    setTransform(inst, glyph_transform);
    inst.a_bounds = extent;
    inst.a_shape = SHAPE_RECT;
    inst.a_thickness = 0.0f;
    inst.a_rounding = {0.0f, 0.0f, 0.0f, 0.0f};
    inst.a_uv.x = glyph.uv.min.x;
    inst.a_uv.y = glyph.uv.min.y;
    inst.a_uv.z = glyph.uv.max.x;
    inst.a_uv.w = glyph.uv.max.y;

    sdf.vertex_ubo.u_rtMatrix = rt_matrix;

    Paint tint;
    tint.color = ColorF(1.0f, 1.0f, 1.0f, paint.color.a);
    tint.blend_mode = paint.blend_mode;
    applyFill(sdf, inst, tint, extent);

    sdf.fragment_ubo.u_blendMode = BM_MULTIPLY;
    addCommand(cmd);
  }

  // ===========================================================================================
  // Effects routing
  // ===========================================================================================

  /// `dual_source` is true when the draw itself can carry a coverage-sensitive blend mode
  /// (an SDF shape on a device with dual-source blending); such a mode then needs no layer.
  static auto needsLayer(const Paint& paint, bool cpu_color_filter_ok, bool dual_source = false) -> bool {
    return paint.image_filter || static_cast<bool>(paint.mask_filter) || isAdvancedBlendMode(paint.blend_mode) ||
           (isCoverageUnsafeBlendMode(paint.blend_mode) && !dual_source) ||
           (paint.color_filter && !cpu_color_filter_ok);
  }

  /// True if an SDF shape draw can blend `mode` in one pass through the dual-source shader.
  auto dualSourceFor(BlendMode mode) const -> bool {
    return dual_source_ok && isCoverageUnsafeBlendMode(mode);
  }

  /// Hands a coverage-sensitive blend mode to the dual-source variant of the SDF program.
  void applyDualSource(SdfColorContents& sdf, BlendMode mode) const {
    if (!dualSourceFor(mode)) return;
    sdf.dual_source = true;
    sdf.fragment_ubo.u_pdBlendMode = static_cast<int>(mode);
  }

  auto ctmScale() const -> float {
    const Matrix2D& m = current_state.matrix;
    return std::sqrt(std::max(std::abs(m.a * m.d - m.b * m.c), 1e-12f));
  }

  auto maskFilterAsImageFilter(const MaskFilter& mf) const -> Arc<ImageFilter> {
    if (!mf) return nullptr;
    const float sigma = mf.respect_ctm ? mf.sigma : mf.sigma / ctmScale();
    auto blur = ImageFilter::Blur(sigma, sigma, TileMode::Decal);
    switch (mf.style) {
      case BlurStyle::Normal: return blur;
      case BlurStyle::Solid: return ImageFilter::Blend(BlendMode::SrcOver, blur, nullptr);
      case BlurStyle::Outer: return ImageFilter::Blend(BlendMode::DstOut, blur, nullptr);
      case BlurStyle::Inner: return ImageFilter::Blend(BlendMode::DstIn, blur, nullptr);
    }
    return blur;
  }

  /// Draws through an isolated layer that carries the paint's blend mode and filters.
  template<class F>
  void withImplicitLayer(const Paint& paint, const BoundingBox& device_hint, bool cpu_color_filter_ok, F&& draw,
                         const Rect* input_bounds = nullptr) {
    RG_TRACE_SCOPE("regfx::CanvasPrivate::withImplicitLayer");
    if (isCoverageUnsafeBlendMode(paint.blend_mode) && !paint.image_filter && !paint.mask_filter) {
      // Source and its coverage go to two layers; the composite then blends only where the
      // shape is: lerp(dst, blend(src, dst), coverage).
      const fx::FRect hint = toFRect(device_hint);
      Paint inner = paint;
      inner.blend_mode = BlendMode::SrcOver;
      Arc<ColorFilter> composite_cf;
      if (paint.color_filter && !cpu_color_filter_ok) {
        composite_cf = paint.color_filter;
        inner.color_filter = nullptr;
      }
      auto isolated = [&](const Paint& p, PixelFormat format) -> Layer* {
        pushLayer(LayerRec {}, &hint, format);
        state_stack.back().composite = false;
        Layer* layer = current_state.layer;
        draw(p);
        restoreTop();
        return layer;
      };
      Layer* content = isolated(inner, layer_format);
      Paint white = inner;
      white.color = RG_WHITE;
      white.color_source = {};
      white.color_filter = nullptr;
      // Only coverage is needed: a single channel is enough.
      Layer* coverage = isolated(white, PixelFormat::R8Unorm);
      if (!content->culled && !coverage->culled) {
        compositeWithCoverage(*content, *coverage, paint.blend_mode, composite_cf);
      }
      return;
    }
    LayerRec rec;
    rec.blend_mode = paint.blend_mode;
    Arc<ImageFilter> filter = maskFilterAsImageFilter(paint.mask_filter);
    if (paint.image_filter) {
      filter = ImageFilter::Compose(paint.image_filter, filter);
    }
    Paint inner = paint;
    inner.blend_mode = BlendMode::SrcOver;
    inner.image_filter = nullptr;
    inner.mask_filter = {};
    if (paint.color_filter && !cpu_color_filter_ok) {
      inner.color_filter = nullptr;
      if (filter) {
        filter = ImageFilter::Compose(filter, ImageFilter::ColorFilter(paint.color_filter));
      } else {
        rec.color_filter = paint.color_filter;
      }
    }
    rec.image_filter = std::move(filter);
    if (input_bounds) {
      rec.bounds = *input_bounds;
    }
    const fx::FRect hint = toFRect(device_hint);
    pushLayer(rec, &hint);
    draw(inner);
    restoreTop();
  }

  auto strokeOutset(const Paint& paint) const -> float {
    return paint.style == PaintStyle::Stroke ? paint.stroke.width : 0.0f;
  }

  /// Src with an opaque solid paint equals SrcOver (coverage-weighted), which needs no layers.
  static auto reduceBlendMode(const Paint& paint) -> std::optional<Paint> {
    if (paint.blend_mode != BlendMode::Src || paint.color.a < 1.0f || paint.color_filter) return std::nullopt;
    if (paint.color_source.fill.index() != 0) return std::nullopt; // texture fill
    const GradientStops stops = stopsOf(std::get<Gradient>(paint.color_source.fill));
    for (size_t i = 0; i < stops.count; i++) {
      if (stops.colors[i].a < 1.0f) {
        return std::nullopt;
      }
    }
    Paint p = paint;
    p.blend_mode = BlendMode::SrcOver;
    return p;
  }

  /// Everything recorded into `layer` so far is replaced by `color` (premultiplied, working
  /// space): the layer's first pass clears to it, which costs the GPU next to nothing.
  static void replaceLayerContents(Layer& layer, const Color& color) {
    layer.clear_color = color;
    // Everything drawn so far is gone; the room it was recorded in is kept.
    layer.segments.resize(1);
    layer.segments.front().reset();
    layer.has_backdrop = false;
  }

  /// A plain rect that replaces what is under it rather than blending with it: Src or Clear
  /// (a compositor wiping what it is about to redraw) or an opaque fill (a background).
  ///
  /// Over the whole of its target it is the target's clear: what was recorded before it can
  /// no longer be seen and is dropped, and the pass starts with a clear instead of loading
  /// the texture and drawing over all of it.
  ///
  /// Over a part of it, with edges on pixel boundaries, Src and Clear need no coverage: the
  /// rect is drawn without blending and cut by its own scissor, by the plain program. (The
  /// general route for these modes is the dual-source program, or two layers without it.)
  ///
  /// Returns false if the rect is not one of these; nothing was recorded then.
  /// Fills with at least this many pixels inside are split into inside and edge (see
  /// the rect draw): below it the four extra instances cost more than the pixels save.
  static constexpr float SPLIT_FILL_MIN_PIXELS = 4096.0f;

  auto drawReplacingRect(const Paint& paint, const Rect& rect, const Rounding& rounding) -> bool {
    const bool replaces = paint.blend_mode == BlendMode::Src || paint.blend_mode == BlendMode::Clear;
    const bool opaque = paint.blend_mode == BlendMode::SrcOver && paint.color.a >= 1.0f;
    if (!replaces && !opaque) return false;
    if (paint.style != PaintStyle::Fill || paint.mask_filter || paint.image_filter || paint.color_filter) return false;
    if (rounding.tl != 0.0f || rounding.tr != 0.0f || rounding.bl != 0.0f || rounding.br != 0.0f) return false;
    // (A gradient of one stop is a solid fill of that stop's colour, not of the paint's: it
    // goes the general way, which knows.)
    const auto* gradient = std::get_if<Gradient>(&paint.color_source.fill);
    if (!gradient || stopsOf(*gradient).count >= 1) return false;

    Layer* layer = current_state.layer;
    const Matrix2D& m = current_state.matrix;
    if (!layer || layer->culled || m.b != 0.0f || m.c != 0.0f) return false;
    if (!clipsAreScissorOnly()) return false;

    const BoundingBox clip = getClipBounds();
    const BoundingBox region = intersectBounds(computeBounds(m, rect), clip);
    if (isEmptyBounds(region)) return false;
    const Color color = paint.blend_mode == BlendMode::Clear ? Color {0.0f, 0.0f, 0.0f, 0.0f} : premulColor(toWorking(paint.color));

    const fx::FRect target = layer->rect.intersect(surfaceRect());
    if (region.min.x <= target.l && region.min.y <= target.t && region.max.x >= target.r && region.max.y >= target.b) {
      replaceLayerContents(*layer, color);
      return true;
    }
    if (!replaces) return false;

    auto on_pixel = [](float v) { return std::abs(v - std::round(v)) < 1e-3f; };
    if (!on_pixel(region.min.x) || !on_pixel(region.min.y) || !on_pixel(region.max.x) || !on_pixel(region.max.y)) return false;
    const BoundingBox exact {{std::round(region.min.x), std::round(region.min.y)}, {std::round(region.max.x), std::round(region.max.y)}};

    // A pixel past the edge so that the coverage is 1 on every pixel the scissor leaves.
    Matrix2D transform;
    transform.translate(exact.min.x - 1.0f, exact.min.y - 1.0f);
    const vec2 extent {exact.max.x - exact.min.x + 2.0f, exact.max.y - exact.min.y + 2.0f};

    auto& cmd = newCommand<SdfColorContents>(BlendMode::Src);
    cmd.bounds = inflateBounds(exact, 3.0f);
    auto& sdf = cmd.contents;
    auto& inst = cmd.instance.emplace<sdf_color::Instance>();
    setTransform(inst, transform);
    inst.a_bounds = extent;
    inst.a_shape = SHAPE_RECT;
    inst.a_thickness = 0.0f;
    inst.a_rounding = {0.0f, 0.0f, 0.0f, 0.0f};
    sdf.vertex_ubo.u_rtMatrix = rt_matrix;
    // Unpremultiplied, as the instance carries it; the shader premultiplies.
    setColor(inst, paint.blend_mode == BlendMode::Clear ? Color {0.0f, 0.0f, 0.0f, 0.0f} : toWorking(paint.color));
    sdf.fragment_ubo.u_fillMode = FM_SOLID;
    sdf.fragment_ubo.u_blendMode = BM_IGNORE;
    if (!addCommand(cmd)) return true;
    cmd.clip_bounds = intersectBounds(cmd.clip_bounds, exact);
    cmd.scissor = toScissor(cmd.clip_bounds, surface_size);
    cmd.exact_scissor = true;
    // It replaces every pixel of its scissor, whatever its colour (see cullBelow).
    cullBelow(cmd, cmd.clip_bounds);
    return true;
  }

  void drawRectImpl(const Paint& paint, const Rect& rect, const Rounding& rounding) {
    RG_TRACE_SCOPE("regfx::CanvasPrivate::drawRectImpl");
    if (drawReplacingRect(paint, rect, rounding)) return;
    if (auto reduced = reduceBlendMode(paint)) {
      drawRectImpl(*reduced, rect, rounding);
      return;
    }
    const auto* texture_fill = std::get_if<TextureFill>(&paint.color_source.fill);
    const bool has_texture = texture_fill && texture_fill->picture && texture_fill->picture->texture;
    const auto* gradient = std::get_if<Gradient>(&paint.color_source.fill);
    const bool has_gradient = gradient && stopsOf(*gradient).count >= 2;

    if (paint.mask_filter && !paint.image_filter && !isAdvancedBlendMode(paint.blend_mode) && !has_texture &&
        !has_gradient && paint.style == PaintStyle::Fill) {
      drawBlurredRRect(paint, rect, rounding);
      return;
    }
    if (needsLayer(paint, !has_texture, !has_texture && dual_source_ok)) {
      const float o = strokeOutset(paint);
      const Rect r {rect.min_x - o, rect.min_y - o, rect.max_x + o, rect.max_y + o};
      withImplicitLayer(paint, inflateBounds(computeBounds(current_state.matrix, r), 2.0f), !has_texture,
                        [&](const Paint& inner) { drawRectImpl(inner, rect, rounding); });
      return;
    }
    drawRectBasic(paint, rect, rounding);
  }

  // ===========================================================================================
  // Paths
  // ===========================================================================================

  /// Row of a local -> fill-space map, re-expressed on device coordinates.
  static auto fillRow(const Matrix2D& inv, float rx, float ry, float rt) -> vec4 {
    return {rx * inv.a + ry * inv.b, rx * inv.c + ry * inv.d, rx * inv.tx + ry * inv.ty + rt, 0.0f};
  }

  void drawPathImpl(const Paint& paint, const Path& path) {
    RG_TRACE_SCOPE("regfx::CanvasPrivate::drawPathImpl");
    // (Nothing here may look inside the path: a draw that repeats last frame's is recognized
    // without touching its data. A path that has data but no verbs is sorted out by the store.)
    if (!context || !context->getProgramPath() || !path.getData()) {
      return;
    }
    if (auto reduced = reduceBlendMode(paint)) {
      drawPathImpl(*reduced, path);
      return;
    }
    const Matrix2D& m = current_state.matrix;
    const bool stroked = paint.style == PaintStyle::Stroke;
    const auto* texture_fill = std::get_if<TextureFill>(&paint.color_source.fill);
    const bool has_texture = texture_fill && texture_fill->picture && texture_fill->picture->texture;
    const auto* gradient = std::get_if<Gradient>(&paint.color_source.fill);
    const bool dual = dualSourceFor(paint.blend_mode) && context->getProgramPathDual() != nullptr;
    if (needsLayer(paint, !has_texture, dual)) {
      // Miter tips and square caps reach past half the stroke width.
      float o = 0.0f;
      if (stroked) {
        o = paint.stroke.width * 0.5f * (paint.stroke.join == Join::Miter ? std::max(paint.stroke.miter_limit, 1.42f) : 1.42f);
      }
      const Rect pb = path.getBounds();
      const Rect r {pb.min_x - o, pb.min_y - o, pb.max_x + o, pb.max_y + o};
      withImplicitLayer(paint, inflateBounds(computeBounds(m, r), 2.0f), !has_texture,
                        [&](const Paint& inner) { drawPathImpl(inner, path); });
      return;
    }

    Layer* layer = current_state.layer;
    if (!layer || layer->culled) return;
    const BoundingBox clip = getClipBounds();
    const int32_t cl = static_cast<int32_t>(std::floor(clip.min.x)), ct = static_cast<int32_t>(std::floor(clip.min.y));
    const int32_t cr = static_cast<int32_t>(std::ceil(clip.max.x)), cb = static_cast<int32_t>(std::ceil(clip.max.y));
    if (cr <= cl || cb <= ct) return;

    // One entry per draw in the frame's list (see PathStore): compared with last frame's
    // draw at the same position, tiled later - and only if it changed.
    const GradientStops stops = gradient ? stopsOf(*gradient) : GradientStops {};
    const bool plain_fill = !has_texture && !dual && stops.count == 0;
    const Color solid = plain_fill ? paintColor(paint, paint.color) : Color {};
    const float white[4] = {1.0f, 1.0f, 1.0f, paint.color.a};
    const float solid_color[4] = {solid.r, solid.g, solid.b, solid.a};
    const int32_t clip_px[4] = {cl, ct, cr, cb};
    holdPathFrame();
    uint32_t draw_index = 0;
    float dev[4];
    const bool visible = context->getPathStore().record(path_frame, path, m, stroked ? &paint.stroke : nullptr,
                                                        plain_fill ? solid_color : white, clip_px, draw_index, dev);
    Segment& seg = layer->segments.back();
    DrawCommand* last = seg.commands.empty() ? nullptr : seg.commands.back();
    PathSpan* last_span = last && last->type == CommandType::Path ? &std::get<PathSpan>(last->instance) : nullptr;
    const bool contiguous = last_span && last_span->first + last_span->count == draw_index;
    if (!visible) {
      // It still has its entry: keep the run of draws of the previous command unbroken.
      if (contiguous) {
        last_span->count++;
      }
      return;
    }
    // What the path can change, not cut to the clip. The clip only drops tiles that lie wholly
    // outside it: a tile across its edge is drawn whole, and only the scissor stops it there.
    // Bounds cut to the clip told the batcher the draw lay inside its scissor, and a batch drew
    // it under a wider one (canShareScissor) -- past the clip, onto pixels a partial redraw had
    // not cleared, where antialiased edges and translucent fills built up frame after frame.
    const BoundingBox bounds {{std::floor(dev[0]), std::floor(dev[1])}, {std::ceil(dev[2]), std::ceil(dev[3])}};

    // Runs of plain solid paths (icons, glyph outlines, illustrations) extend the previous
    // command instead of recording a new one: the per-draw cost is then one list entry.
    if (plain_fill && contiguous && current_state.clip_count == 0 && last->blend_mode == paint.blend_mode &&
        last->clip.count == 0 && last->clip_bounds == clip) {
      const auto& last_pc = contentsOf<PathContents>(*last);
      if (last_pc.fragment_ubo.u_fillMode == FM_SOLID && !last_pc.dual_source) {
        last_span->count++;
        last->bounds.join(bounds);
        seg.markDirty(toFRect(bounds));
        return;
      }
    }

    auto& cmd = newCommand<PathContents>(paint.blend_mode);
    auto& pc = cmd.contents;
    pc.vertex_ubo.u_rtMatrix = rt_matrix;
    pc.fragment_ubo.u_fillMode = FM_SOLID;

    // Fill. The color is per instance; gradients and textures are evaluated in device space
    // through u_fillMatrix, so they need no per-path uniforms beyond it.
    Color color = paintColor(paint, paint.color);
    if (has_texture || stops.count >= 2) {
      Matrix2D inv = m;
      if (!inv.invert()) {
        dropCommand(cmd);
        return;
      }
      if (has_texture) {
        const UV& uv = texture_fill->picture->uv;
        const Rect pb = path.getBounds();
        const float pw = std::max(pb.width(), 1e-6f), ph = std::max(pb.height(), 1e-6f);
        const float su = (uv.max.x - uv.min.x) / pw, sv = (uv.max.y - uv.min.y) / ph;
        pc.vertex_ubo.u_fillMatrix0 = fillRow(inv, su, 0.0f, uv.min.x - pb.min_x * su);
        pc.vertex_ubo.u_fillMatrix1 = fillRow(inv, 0.0f, sv, uv.min.y - pb.min_y * sv);
        pc.fragment_ubo.u_fillMode = FM_TEXTURE;
        pc.fragment_ubo.u_texClamp = {std::min(uv.min.x, uv.max.x), std::min(uv.min.y, uv.max.y),
                                      std::max(uv.min.x, uv.max.x), std::max(uv.min.y, uv.max.y)};
        pc.s_texture = texture_fill->picture->texture;
        pc.s_sampler = context->getSampler(texture_fill->sampling);
        color = {1.0f, 1.0f, 1.0f, paint.color.a};
      } else {
        const Point d = gradient->end - gradient->start;
        const float len2 = d.x * d.x + d.y * d.y;
        if (len2 > 0.0f) {
          if (gradient->radial) {
            const float inv_r = 1.0f / std::sqrt(len2);
            pc.vertex_ubo.u_fillMatrix0 = fillRow(inv, inv_r, 0.0f, -gradient->start.x * inv_r);
            pc.vertex_ubo.u_fillMatrix1 = fillRow(inv, 0.0f, inv_r, -gradient->start.y * inv_r);
          } else {
            pc.vertex_ubo.u_fillMatrix0 = fillRow(inv, d.x / len2, d.y / len2, -(gradient->start.x * d.x + gradient->start.y * d.y) / len2);
          }
        }
        pc.fragment_ubo.u_fillMode = gradient->radial ? FM_RADIAL : FM_LINEAR;
        // Two stops at the ends are a lerp of two uniforms; anything else is a ramp, bound
        // where a texture fill has its texture.
        if (!stops.simple()) {
          GradientRamp ramp = gradientRamp(paint, stops);
          if (ramp.texture) {
            pc.s_texture = std::move(ramp.texture);
            pc.s_sampler = context->getSampler(FilterMode::Linear);
            pc.fragment_ubo.u_fillMode |= FM_LUT;
            pc.fragment_ubo.u_texClamp = {ramp.uv.x, ramp.uv.y, ramp.uv.z, 0.0f};
          }
        }
        if ((pc.fragment_ubo.u_fillMode & FM_LUT) == 0) {
          const Color c0 = paintColor(paint, stops.colors[0]);
          const Color c1 = paintColor(paint, stops.colors[stops.count - 1]);
          pc.fragment_ubo.u_stopColors[0] = {c0.r, c0.g, c0.b, c0.a};
          pc.fragment_ubo.u_stopColors[1] = {c1.r, c1.g, c1.b, c1.a};
        }
        pc.fragment_ubo.u_ditherScale = dither_scale;
        color = {1.0f, 1.0f, 1.0f, paint.color.a};
      }
    } else if (stops.count == 1) {
      color = paintColor(paint, stops.colors[0]);
    }
    if (dual) {
      pc.dual_source = true;
      pc.fragment_ubo.u_pdBlendMode = static_cast<int>(paint.blend_mode);
    }

    if (!plain_fill) {
      // The instance color of a gradient / texture / one-stop fill is only known here.
      PathDraw& d = path_frame.draws[draw_index];
      if (d.color[0] != color.r || d.color[1] != color.g || d.color[2] != color.b || d.color[3] != color.a) {
        d.color[0] = color.r;
        d.color[1] = color.g;
        d.color[2] = color.b;
        d.color[3] = color.a;
        path_frame.exact = false;
      }
    }

    cmd.bounds = bounds;
    PathSpan span_ref;
    span_ref.first = draw_index;
    span_ref.count = 1;
    cmd.instance = span_ref;
    addCommand(cmd);
  }

  /// Borrows the context's path frame for this canvas (once per recording).
  void holdPathFrame() {
    if (path_frame_held) return;
    path_frame = std::move(context->path_frame);
    context->path_frame = PathFrame {};
    context->path_frame_lent = true;
    path_frame.begin();
    path_frame_held = true;
  }

  /// Turns the recorded path draws into tile instances (PathStore::resolve) and points every
  /// path command at its instances. Runs once, at the start of encodeCommands.
  void resolvePaths() {
    RG_TRACE_SCOPE("regfx::CanvasPrivate::resolvePaths");
    if (!path_frame_held) return;
    Arc<Texture> texture = context->getPathStore().resolve(context, path_frame, context->getFrameIndex());
    const std::vector<uint32_t>& starts = path_frame.starts;
    auto& path_commands = commandList<PathContents>();
    for (size_t i = 0; i < path_commands.size(); i++) {
      TypedCommand<PathContents>& cmd = path_commands[i];
      PathSpan& span = std::get<PathSpan>(cmd.instance);
      if (texture && span.first + span.count < starts.size()) {
        span.inst_first = starts[span.first];
        span.inst_count = starts[span.first + span.count] - span.inst_first;
      } else {
        span.inst_count = 0;
      }
      cmd.contents.s_segments = texture;
    }
  }

  /// Everything that was recorded and the state it was recorded in (Canvas::reset).
  void resetAll() {
    state_stack.clear();
    current_state = {};
    clipBoundsChanged();
    clip_stack.clear();
    folded_clips.clear();
    surface = nullptr;
    surface_size = {};
    rt_matrix = {};
    clearRecording();
    recycleInstances();
    next_clip_mask_id = 1;
  }

  /// Points the canvas at `next` (null: at none) and tells both contexts.
  void attach(ContextPrivate* next) {
    if (next == context) return;
    dropLinearRoot();
    if (context) std::erase(context->clients, this);
    forgetContextObjects();
    context = next;
    if (context) context->clients.push_back(this);
  }

  /// The context is being destroyed: what was recorded names its textures, buffers and path
  /// memory, and the path frame that was taken from it has nowhere to go back to.
  void contextGone() final {
    context = nullptr; // (first: nothing below hands anything back to it)
    forgetContextObjects();
    dropLinearRoot();
    resetAll();
    dual_source_available = false;
    dual_source_ok = false;
  }

  /// Hands the path frame back to the context for the next canvas.
  void recycleInstances() {
    if (!path_frame_held) return;
    if (context) {
      context->path_frame = std::move(path_frame);
      context->path_frame_lent = false;
    }
    path_frame = PathFrame {};
    path_frame_held = false;
  }

  // ===========================================================================================
  // Analytic shadows
  // ===========================================================================================

  void emitShadow(const Rect& box, const Rounding& box_r, const Rect& shape, const Rounding& shape_r, float sigma,
                  int mode, Color color, BlendMode blend) {
    if (color.a <= 0.0f) return;
    const Point c = box.center();
    Matrix2D transform = current_state.matrix;
    transform.translate(c.x, c.y);
    const float scale = ctmScale();
    // A blur under ~0.4 px is just the anti-aliased edge.
    sigma = std::max(sigma, 0.4f / std::max(scale, 1e-6f));

    shadow::Instance inst {};
    setTransform(inst, transform);
    inst.a_box = {box.width() * 0.5f, box.height() * 0.5f, sigma, static_cast<float>(mode)};
    inst.a_boxRounding = {box_r.tl, box_r.tr, box_r.bl, box_r.br};
    const Point sc = shape.center();
    inst.a_shadow = {sc.x - c.x, sc.y - c.y, std::max(shape.width() * 0.5f, 0.0f), std::max(shape.height() * 0.5f, 0.0f)};
    inst.a_shadowRounding = {shape_r.tl, shape_r.tr, shape_r.bl, shape_r.br};
    inst.a_color = {color.r, color.g, color.b, color.a};

    const float pad = 1.5f / std::max(scale, 1e-6f);
    const float ext = 3.0f * sigma;
    Rect quad;
    const Rect box_local {-box.width() * 0.5f, -box.height() * 0.5f, box.width() * 0.5f, box.height() * 0.5f};
    const Rect shadow_local {inst.a_shadow.x - inst.a_shadow.z - ext, inst.a_shadow.y - inst.a_shadow.w - ext,
                             inst.a_shadow.x + inst.a_shadow.z + ext, inst.a_shadow.y + inst.a_shadow.w + ext};
    if (mode == SHADOW_MODE_INSET || mode == SHADOW_MODE_INNER) {
      quad = box_local;
    } else if (mode == SHADOW_MODE_SOLID) {
      quad = {std::min(box_local.min_x, shadow_local.min_x), std::min(box_local.min_y, shadow_local.min_y),
              std::max(box_local.max_x, shadow_local.max_x), std::max(box_local.max_y, shadow_local.max_y)};
    } else {
      quad = shadow_local;
    }
    quad = {quad.min_x - pad, quad.min_y - pad, quad.max_x + pad, quad.max_y + pad};
    const auto emit = [&](const Rect& q) {
      inst.a_quad = {q.min_x, q.min_y, q.max_x, q.max_y};
      auto& cmd = newCommand<ShadowContents>(blend);
      cmd.bounds = inflateBounds(computeBounds(transform, q), 1.0f);
      auto& sh = cmd.contents;
      sh.vertex_ubo.u_rtMatrix = rt_matrix;
      cmd.instance = inst;
      addCommand(cmd);
    };

    // A shadow clipped to its box draws nothing inside the box, and under a card that is most
    // of the quad: leave the middle out and draw the frame around it as four strips (one
    // batch). The hole stays where the box coverage is exactly 1 -- inside the rect inscribed
    // between the corner arcs, two pixels in -- so the shader returns 0 there anyway. Only for
    // axis-aligned transforms: the strips meet on shared lines the vertex stage reproduces
    // bit for bit (see shadow.vert.hlsl), which holds for horizontal and vertical edges only.
    const Matrix2D& ctm = current_state.matrix;
    if ((mode == SHADOW_MODE_OUTER_CLIP || mode == SHADOW_MODE_OUTER) && blend == BlendMode::SrcOver &&
        ctm.b == 0.0f && ctm.c == 0.0f && ctm.a != 0.0f && ctm.d != 0.0f) {
      const float sx = std::abs(ctm.a), sy = std::abs(ctm.d);
      const float max_r = std::min(std::max({box_r.tl, box_r.tr, box_r.bl, box_r.br, 0.0f}),
                                   std::min(box_local.max_x, box_local.max_y));
      const float corner_inset = max_r * 0.2929f; // 1 - 1/sqrt(2)
      const float ix = corner_inset + 2.0f / sx, iy = corner_inset + 2.0f / sy;
      const Rect hole {std::max(box_local.min_x + ix, quad.min_x), std::max(box_local.min_y + iy, quad.min_y),
                       std::min(box_local.max_x - ix, quad.max_x), std::min(box_local.max_y - iy, quad.max_y)};
      const float hole_w = hole.max_x - hole.min_x, hole_h = hole.max_y - hole.min_y;
      if (hole_w > 0.0f && hole_h > 0.0f && hole_w * sx * hole_h * sy >= 1024.0f &&
          hole_w * hole_h >= 0.15f * (quad.max_x - quad.min_x) * (quad.max_y - quad.min_y)) {
        if (hole.min_y > quad.min_y) {
          emit({quad.min_x, quad.min_y, quad.max_x, hole.min_y});
        }
        if (hole.max_y < quad.max_y) {
          emit({quad.min_x, hole.max_y, quad.max_x, quad.max_y});
        }
        if (hole.min_x > quad.min_x) {
          emit({quad.min_x, hole.min_y, hole.min_x, hole.max_y});
        }
        if (hole.max_x < quad.max_x) {
          emit({hole.max_x, hole.min_y, quad.max_x, hole.max_y});
        }
        return;
      }
    }
    emit(quad);
  }

  void drawBlurredRRect(const Paint& paint, const Rect& rect, const Rounding& rounding) {
    const MaskFilter& mf = paint.mask_filter;
    const float sigma = mf.respect_ctm ? mf.sigma : mf.sigma / ctmScale();
    int mode = SHADOW_MODE_NORMAL;
    switch (mf.style) {
      case BlurStyle::Normal: mode = SHADOW_MODE_NORMAL; break;
      case BlurStyle::Solid: mode = SHADOW_MODE_SOLID; break;
      case BlurStyle::Outer: mode = SHADOW_MODE_OUTER; break;
      case BlurStyle::Inner: mode = SHADOW_MODE_INNER; break;
    }
    emitShadow(rect, rounding, rect, rounding, sigma, mode, paintColor(paint, paint.color), paint.blend_mode);
  }

  void drawBoxShadowImpl(const RRect& box, const BoxShadow& s) {
    RG_TRACE_SCOPE("regfx::CanvasPrivate::drawBoxShadowImpl");
    const float sigma = std::max(s.blur_radius, 0.0f) * 0.5f;
    Rect shape = box.rect;
    Rounding r = box.rounding;
    const float spread = s.inset ? -s.spread : s.spread;
    shape = {shape.min_x - spread + s.offset.x, shape.min_y - spread + s.offset.y,
             shape.max_x + spread + s.offset.x, shape.max_y + spread + s.offset.y};
    if (shape.max_x < shape.min_x) {
      shape.min_x = shape.max_x = (shape.min_x + shape.max_x) * 0.5f;
    }
    if (shape.max_y < shape.min_y) {
      shape.min_y = shape.max_y = (shape.min_y + shape.max_y) * 0.5f;
    }
    auto adjust = [&](float v) { return v > 0.0f ? std::max(v + spread, 0.0f) : 0.0f; };
    r = {adjust(r.tl), adjust(r.tr), adjust(r.bl), adjust(r.br)};
    const int mode = s.inset ? SHADOW_MODE_INSET : (s.clip_to_box ? SHADOW_MODE_OUTER_CLIP : SHADOW_MODE_NORMAL);
    emitShadow(box.rect, box.rounding, shape, r, sigma, mode, toWorking(s.color), BlendMode::SrcOver);
  }

  // ===========================================================================================
  // Image draws
  // ===========================================================================================

  struct ImageDraw {
    Arc<Texture> texture;
    Arc<Sampler> sampler;
    Matrix2D transform;          // local -> device; local rect is [0, bounds]
    vec2 bounds;
    Rounding rounding;
    float uv0[3] = {1, 0, 0};    // local -> uv
    float uv1[3] = {0, 1, 0};
    vec4 clamp {-1e9f, -1e9f, 1e9f, 1e9f};
    Color color {1, 1, 1, 1};    // unpremultiplied: rgb used by alpha-only, a = opacity
    image::FragmentUBO ubo;
    BlendMode blend = BlendMode::SrcOver;
    // Coverage composite: mask texture replaces clip masks (the content is already clipped).
    Arc<Texture> coverage;
    vec4 coverage_uv0;
    vec4 coverage_uv1;
    // Composite of a filtered layer: sampled from the filter result at encode time.
    Layer* deferred_filter = nullptr;
  };

  // Last image color space -> working space transform (images of one space come in runs).
  std::optional<ColorSpace> xform_src;
  ColorXformGpu xform_gpu;

  /// The headroom pictures are fitted into where they are drawn now: the surface's, narrowed by
  /// limitHeadroom(). 0 for none.
  auto targetHeadroom() const -> float {
    const float surface_limit = props.hdr_headroom;
    const float state_limit = current_state.headroom_limit;
    if (!(surface_limit > 0.0f)) return state_limit;
    if (!(state_limit > 0.0f)) return surface_limit;
    return std::min(surface_limit, state_limit);
  }

  /// How bright a picture can be, as a multiple of SDR white: what it says, else what its
  /// curve and its texels allow (see ImageInfo::headroom). 0 for no known peak.
  auto contentHeadroom(const ImagePrivate& image) const -> float {
    if (image.info.headroom > 0.0f) return image.info.headroom;
    const TransferFunction& tf = image.info.color_space.transfer;
    // As the image program decodes them: PQ with 1.0 at the surface's SDR white, HLG with 1.0
    // at its reference white.
    if (tf.kind == TransferFunction::Kind::PQ) return 10000.0f / std::max(props.sdr_white_nits, 1.0f);
    if (tf.kind == TransferFunction::Kind::HLG) return tf.toLinear(1.0f);
    const ColorType type = image.info.color_type;
    if (type == ColorType::RGBA_F16 || type == ColorType::RGBA_F32) return 0.0f;
    const PixelFormat format = image.gpu_format;
    if (format == PixelFormat::R16G16B16A16Float || format == PixelFormat::R32G32B32A32Float) return 0.0f;
    return 1.0f;
  }

  auto makeColorXform(const ColorSpace& src, float content_headroom, ColorXformGpu& out) -> bool {
    const float target = targetHeadroom();
    const bool fit = NeedsHeadroomToneMap(content_headroom, target);
    if (src == working_space && !fit) return false;
    if (!xform_src || *xform_src != src) {
      fx::xformToGpu(src, working_space, props.sdr_white_nits, 1.0f, xform_gpu);
      xform_src = src;
    }
    out = xform_gpu;
    // The headroom rides in the gamut rows' spare w (image.frag.hlsl): not part of the cached
    // transform, since the limit changes with the state and the peak with the picture.
    out.gamut[1].w = fit ? content_headroom : 0.0f;
    out.gamut[2].w = fit ? target : 0.0f;
    return true;
  }

  /// A plain rect on pixel boundaries has no edge to anti-alias: it is drawn as exactly its
  /// pixels, marked as all inside (see image::Instance::a_clip), and the fragment shader
  /// skips the edge coverage. That is every layer, plane and unrounded picture put down 1:1.
  ///
  /// (Splitting a rounded picture into inside and edge strips, as large fills are, does not
  /// pay: five commands cost more on the CPU than the pixels save on the GPU.)
  /// (Takes the textures and the sampler out of `d`.)
  void addImageDraw(ImageDraw& d) {
    if (!d.texture) return;
    const Matrix2D& m = d.transform;
    const Rounding& r = d.rounding;
    if (m.b == 0.0f && m.c == 0.0f && !d.coverage && !d.deferred_filter && r.tl == 0.0f && r.tr == 0.0f && r.bl == 0.0f &&
        r.br == 0.0f) {
      const BoundingBox box = computeBounds(m, d.bounds);
      if (isPixelAligned(box.min.x) && isPixelAligned(box.min.y) && isPixelAligned(box.max.x) && isPixelAligned(box.max.y)) {
        const float hx = d.bounds.x * 0.5f, hy = d.bounds.y * 0.5f;
        const Rect all {-hx, -hy, hx, hy};
        addImagePart(d, &all, true);
        return;
      }
    }
    addImagePart(d, nullptr, false);
  }

  void addImagePart(ImageDraw& d, const Rect* part, bool inside) {
    const TextureDesc& td = d.texture->getDesc();
    d.ubo.u_texSize = {static_cast<float>(td.size.width), static_cast<float>(td.size.height),
                       1.0f / static_cast<float>(td.size.width), 1.0f / static_cast<float>(td.size.height)};
    auto& cmd = newCommand<ImageContents>(d.blend);
    cmd.bounds = inflateBounds(computeBounds(d.transform, d.bounds), 2.0f);
    cmd.deferred_filter = d.deferred_filter;

    auto& ic = cmd.contents;
    ic.s_texture = std::move(d.texture);
    ic.s_sampler = std::move(d.sampler);
    ic.vertex_ubo.u_rtMatrix = rt_matrix;
    ic.fragment_ubo.setHead(d.ubo);
    ic.fragment_ubo.color = imageColorUniforms(d.ubo);

    image::Instance inst {};
    setTransform(inst, d.transform);
    inst.a_bounds = d.bounds;
    inst.a_rounding = {d.rounding.tl, d.rounding.tr, d.rounding.bl, d.rounding.br};
    inst.a_uvMatrix0 = {d.uv0[0], d.uv0[1], d.uv0[2]};
    inst.a_uvMatrix1 = {d.uv1[0], d.uv1[1], d.uv1[2]};
    inst.a_clamp = d.clamp;
    inst.a_color = {d.color.r, d.color.g, d.color.b, d.color.a};
    if (part) {
      const float hx = d.bounds.x * 0.5f, hy = d.bounds.y * 0.5f;
      inst.a_clip = {part->min_x + hx, part->min_y + hy, part->max_x + hx, part->max_y + hy};
      if (inside) {
        inst.a_rounding.x = -1.0f;
      }
      const Rect local {std::max(part->min_x, -hx) + hx, std::max(part->min_y, -hy) + hy,
                        std::min(part->max_x, hx) + hx, std::min(part->max_y, hy) + hy};
      cmd.bounds = inflateBounds(computeBounds(d.transform, local), 2.0f);
    }
    cmd.reach_inset = reachInset(d.transform, d.rounding, part && inside);
    cmd.instance = inst;

    // A rect on pixel boundaries under clips a scissor does writes whole pixels only (see
    // addImageDraw): the fixed-function form of the Porter-Duff modes is exact on it, and it
    // needs no copy of the destination. That is a compositor's present: one draw with Src.
    const bool whole_pixels = part && inside && clipsAreScissorOnly();
    if (isAdvancedBlendMode(d.blend) || (isCoverageUnsafeBlendMode(d.blend) && !whole_pixels)) {
      // Destination read: copy what is under the draw, blend in the shader, write with Src.
      Layer* layer = current_state.layer;
      const fx::FRect region = layer && !layer->culled
                                   ? toFRect(cmd.bounds).intersect(toFRect(getClipBounds())).intersect(layer->rect).roundOut()
                                   : fx::FRect {};
      Arc<Texture> copy;
      if (!region.empty()) {
        copy = context->acquireTransientTarget(
            {static_cast<uint32_t>(region.width()), static_cast<uint32_t>(region.height())}, layer->format);
      }
      if (!copy) {
        dropCommand(cmd);
        return;
      }
      layer->needs_readback = true;
      readSegment(*layer, region).copies.push_back({copy, region});
      const float cw = static_cast<float>(copy->getDesc().size.width);
      const float ch = static_cast<float>(copy->getDesc().size.height);
      ic.s_dst = copy;
      ic.fragment_ubo.u_flags |= IMG_DST_READ;
      ic.fragment_ubo.u_blendMode = static_cast<int32_t>(d.blend);
      ic.fragment_ubo.u_dstXform = {1.0f / cw, 1.0f / ch, -region.l / cw, -region.t / ch};
      cmd.blend_mode = BlendMode::Src;
    }
    if (d.coverage) {
      Layer* layer = current_state.layer;
      if (!layer || layer->culled) {
        dropCommand(cmd);
        return;
      }
      ic.s_mask = std::move(d.coverage);
      ic.vertex_ubo.u_maskMatrix0 = d.coverage_uv0;
      ic.vertex_ubo.u_maskMatrix1 = d.coverage_uv1;
      ic.fragment_ubo.u_flags |= IMG_MASK | IMG_MASK_COVERAGE;
      cmd.clip = {};
      cmd.clip_bounds = getClipBounds();
      cmd.scissor = toScissor(cmd.clip_bounds, surface_size);
      if (isEmptyBounds(intersectBounds(cmd.clip_bounds, cmd.bounds))) {
        dropCommand(cmd);
        return;
      }
      Segment& seg = layer->segments.back();
      seg.markDirty(toFRect(intersectBounds(cmd.bounds, cmd.clip_bounds)));
      seg.commands.push_back(&cmd);
      return;
    }
    addCommand(cmd);
  }

  /// Segment whose pass may be preceded by a read of `region` of the layer (a destination
  /// copy or the backdrop of a child layer): the current one if its pass writes nothing under
  /// the region (reads that do not overlap what was drawn since the last one share a pass),
  /// a fresh one otherwise.
  static auto readSegment(Layer& layer, const fx::FRect& region) -> Segment& {
    // Reads run before their segment's pass. The first pass of an offscreen layer is the one
    // that clears it, so a copy taken in the first segment would read stale texels; a backdrop
    // layer is an exception (its content is encoded before the first segment), as is a root
    // layer that keeps the surface contents.
    const bool first_pass_clears = layer.offscreen || layer.clear_color.has_value();
    const bool resolved = layer.segments.size() > 1 || layer.has_backdrop || !first_pass_clears;
    if (resolved && layer.segments.back().isClearOf(region)) return layer.segments.back();
    layer.segments.emplace_back();
    return layer.segments.back();
  }

  /// Image draw of a device-space region of a texture whose texel (0, 0) is device (ox, oy).
  auto deviceTextureDraw(const Arc<Texture>& texture, const fx::FRect& rect, float ox, float oy, FilterMode filter,
                         const Arc<ColorFilter>& color_filter) -> ImageDraw {
    const float tw = static_cast<float>(texture->getDesc().size.width);
    const float th = static_cast<float>(texture->getDesc().size.height);
    ImageDraw d;
    d.texture = texture;
    d.sampler = samplerFor(filter, MipmapMode::None, WrapMode::ClampToEdge, WrapMode::ClampToEdge);
    d.transform = Matrix2D(1, 0, 0, 1, rect.l, rect.t);
    d.bounds = {rect.width(), rect.height()};
    d.uv0[0] = 1.0f / tw;
    d.uv0[1] = 0.0f;
    d.uv0[2] = (rect.l - ox) / tw;
    d.uv1[0] = 0.0f;
    d.uv1[1] = 1.0f / th;
    d.uv1[2] = (rect.t - oy) / th;
    // A color filter longer than one pass loses its extra stages here.
    if (color_filter) {
      color_filter->getPrivate()->toGpu(d.ubo.u_cf);
    }
    return d;
  }

  void compositeWithCoverage(const Layer& content, const Layer& coverage, BlendMode mode, const Arc<ColorFilter>& cf) {
    ImageDraw d = deviceTextureDraw(content.texture, content.rect, content.ox, content.oy, FilterMode::Nearest, cf);
    const float cw = static_cast<float>(coverage.texture->getDesc().size.width);
    const float ch = static_cast<float>(coverage.texture->getDesc().size.height);
    d.blend = mode;
    d.coverage = coverage.texture;
    d.coverage_uv0 = {1.0f / cw, 0.0f, -coverage.ox / cw, 0.0f};
    d.coverage_uv1 = {0.0f, 1.0f / ch, -coverage.oy / ch, 0.0f};
    addImageDraw(d);
  }

  /// The samplers of the context, by what samplerFor is asked for.
  std::array<Arc<Sampler>, 2 * 3 * 3 * 3> sampler_table;

  void forgetContextObjects() {
    sampler_table.fill(nullptr);
  }

  auto samplerFor(FilterMode filter, MipmapMode mip, WrapMode wx, WrapMode wy) -> Arc<Sampler> {
    SamplerDesc d;
    d.min_filter = filter;
    d.mag_filter = filter;
    d.mipmap_mode = mip;
    d.wrap_s = wx;
    d.wrap_t = wy;
    // There are few of them and every picture asks for one: the context is asked once each.
    const size_t at = static_cast<size_t>(filter) + 2 * (static_cast<size_t>(mip) + 3 * (static_cast<size_t>(wx) + 3 * static_cast<size_t>(wy)));
    if (at >= sampler_table.size()) return context->getSampler(d);
    if (!sampler_table[at]) sampler_table[at] = context->getSampler(d);
    return sampler_table[at];
  }

  static auto wrapFor(TileMode t) -> WrapMode {
    switch (t) {
      case TileMode::Repeat: return WrapMode::Repeat;
      case TileMode::Mirror: return WrapMode::MirrorRepeat;
      default: return WrapMode::ClampToEdge;
    }
  }

  /// `src` is in display pixels of the image (after orientation). With `tiled`, `local`
  /// maps image display pixels to local coordinates and `src` is ignored.
  void drawImageImpl(const Arc<Image>& image, const Rect& src, const Rect& dst, const Rounding& rounding,
                     const SamplingOptions& sampling, const Paint* paint_in, bool strict,
                     TileMode tile_x = TileMode::Clamp, TileMode tile_y = TileMode::Clamp, const Matrix2D* local = nullptr) {
    RG_TRACE_SCOPE("regfx::CanvasPrivate::drawImageImpl");
    if (!image || !context) return;
    if (dst.width() <= 0.0f || dst.height() <= 0.0f) return;
    if (!local && (src.width() <= 0.0f || src.height() <= 0.0f)) return;
    const Paint& paint = paint_in ? *paint_in : default_image_paint;

    // Paint effects that need a layer.
    // Any blend mode is handled by the image shader itself (destination read with the shape
    // coverage); only filters, or a color filter too long for one pass, need a layer.
    ColorFilterGpu cf_gpu;
    const bool cf_ok = !paint.color_filter || paint.color_filter->getPrivate()->toGpu(cf_gpu);
    if (paint.image_filter || paint.mask_filter || !cf_ok) {
      // Clamp extends the image's edge, not the unused area of a larger plane
      // texture. Bound the source layer to the image before the filter reads it.
      const auto* filter = paint.image_filter ? paint.image_filter->getPrivate() : nullptr;
      const bool bounded_blur = filter && filter->kind == ImageFilterKind::Blur
          && filter->tile == TileMode::Clamp && !paint.mask_filter
          && current_state.matrix.b == 0.0f && current_state.matrix.c == 0.0f;
      withImplicitLayer(paint, inflateBounds(computeBounds(current_state.matrix, dst), 2.0f), cf_ok,
                        [&](const Paint& inner) { drawImageImpl(image, src, dst, rounding, sampling, &inner, strict, tile_x, tile_y, local); },
                        bounded_blur ? &dst : nullptr);
      return;
    }

    ImagePrivate* ip = image->getPrivate();
    Arc<Texture> texture = ip->prepare(context, image);
    if (!texture) return;

    // (The texture and the sampler are handed on, not copied, down to the command: a copy
    // is two locked writes to a counter, and there were five of them to a picture.)
    ImageDraw d;
    d.texture = std::move(texture);
    d.blend = paint.blend_mode;
    d.transform = current_state.matrix;
    d.transform.translate(dst.min_x, dst.min_y);
    d.bounds = {dst.width(), dst.height()};
    d.rounding = rounding;

    // local [0, dst] -> display px
    Matrix2D to_display;
    if (local) {
      Matrix2D inv = *local;
      if (!inv.invert()) return;
      Matrix2D shift;
      shift.translate(dst.min_x, dst.min_y);
      to_display = inv * shift;
    } else {
      to_display = Matrix2D(src.width() / dst.width(), 0.0f, 0.0f, src.height() / dst.height(), src.min_x, src.min_y);
    }
    // display px -> stored uv
    // (A picture stored upright - nearly every one - is not sent through orientationToUv:
    // the same numbers, without a call that hands them back through memory.)
    Matrix2D to_uv;
    if (ip->orientation == Orientation::TopLeft) {
      to_uv = Matrix2D(1.0f / static_cast<float>(ip->storedWidth()), 0.0f, 0.0f, 1.0f / static_cast<float>(ip->storedHeight()), 0.0f, 0.0f);
    } else {
      float o0[3], o1[3];
      orientationToUv(ip->orientation, static_cast<float>(ip->storedWidth()), static_cast<float>(ip->storedHeight()), o0, o1);
      to_uv = Matrix2D(o0[0], o1[0], o0[1], o1[1], o0[2], o1[2]);
    }
    const Matrix2D m = to_uv * to_display;
    d.uv0[0] = m.a;
    d.uv0[1] = m.c;
    d.uv0[2] = m.tx;
    d.uv1[0] = m.b;
    d.uv1[1] = m.d;
    d.uv1[2] = m.ty;

    const float tw = static_cast<float>(ip->storedWidth());
    const float th = static_cast<float>(ip->storedHeight());
    if (local) {
      // Tile modes are given in display axes; the texture is sampled in stored axes.
      if (ip->swapsAxes()) {
        std::swap(tile_x, tile_y);
      }
      if (tile_x == TileMode::Decal) {
        d.ubo.u_flags |= IMG_DECAL_X;
      }
      if (tile_y == TileMode::Decal) {
        d.ubo.u_flags |= IMG_DECAL_Y;
      }
      d.clamp = {0.0f, 0.0f, 1.0f, 1.0f};
    } else if (strict) {
      const Point c0 = to_uv.mapPoint({src.min_x, src.min_y});
      const Point c1 = to_uv.mapPoint({src.max_x, src.max_y});
      vec4 r {std::min(c0.x, c1.x), std::min(c0.y, c1.y), std::max(c0.x, c1.x), std::max(c0.y, c1.y)};
      const float hx = 0.5f / tw, hy = 0.5f / th;
      r.x = std::min(r.x + hx, (r.x + r.z) * 0.5f);
      r.z = std::max(r.z - hx, r.x);
      r.y = std::min(r.y + hy, (r.y + r.w) * 0.5f);
      r.w = std::max(r.w - hy, r.y);
      d.clamp = r;
      // Clamp only matters if the draw can actually sample outside src.
      if (!(r.x <= hx * 1.01f && r.y <= hy * 1.01f && r.z >= 1.0f - hx * 1.01f && r.w >= 1.0f - hy * 1.01f)) {
        d.ubo.u_flags |= IMG_CLAMP;
      }
    }

    // Sampling
    FilterMode filter = FilterMode::Linear;
    MipmapMode mip = MipmapMode::None;
    switch (sampling.quality) {
      case FilterQuality::Nearest: filter = FilterMode::Nearest; break;
      case FilterQuality::Linear: break;
      case FilterQuality::Mipmap:
        if (image->hasMipmaps()) {
          mip = MipmapMode::Linear;
          d.ubo.u_flags |= IMG_MIPMAP;
        }
        break;
      case FilterQuality::Cubic:
        d.ubo.u_flags |= IMG_CUBIC;
        d.ubo.u_cubic = {sampling.cubic.B, sampling.cubic.C, 0.0f, 0.0f};
        if (image->hasMipmaps()) {
          mip = MipmapMode::Linear;
          d.ubo.u_flags |= IMG_MIPMAP;
        }
        break;
    }
    // The reduction filter picks its mip level itself and has to know where the chain ends.
    d.ubo.u_cubic.z = static_cast<float>(std::max(d.texture->getDesc().mip_levels, 1u) - 1);
    // And how bright a filtered texel may come out: a float texture holds light above SDR white,
    // which the overshoot clamp of the cubic and reducing filters must not cut back to 1.
    {
      const PixelFormat texel_format = d.texture->getDesc().pixel_format;
      const bool extended = texel_format == PixelFormat::R16G16B16A16Float || texel_format == PixelFormat::R32G32B32A32Float;
      d.ubo.u_cubic.w = extended ? 65504.0f : 0.0f;
    }
    d.sampler = samplerFor(filter, mip, local ? wrapFor(tile_x) : WrapMode::ClampToEdge, local ? wrapFor(tile_y) : WrapMode::ClampToEdge);

    // Color
    if (ip->alpha_only) {
      d.ubo.u_flags |= IMG_ALPHA_ONLY;
      d.color = paintColor(paint, paint.color);
    } else {
      d.color = {1.0f, 1.0f, 1.0f, paint.color.a};
      if (ip->gray) {
        d.ubo.u_flags |= IMG_GRAY;
      }
      if (ip->opaque && !ip->gray) {
        d.ubo.u_flags |= IMG_OPAQUE;
      }
      if (makeColorXform(ip->info.color_space, contentHeadroom(*ip), d.ubo.u_xform)) {
        d.ubo.u_flags |= IMG_XFORM;
      }
      if (paint.color_filter) {
        d.ubo.u_cf = cf_gpu;
      }
    }
    if ((d.ubo.u_flags & IMG_MIPMAP) && !local && !reducedCopiesOff()) {
      const Arc<Texture> stored = d.texture;
      useReducedCopy(d, ip, stored, src, dst);
    }
    addImageDraw(d);
  }

  auto reducedCopiesOff() const -> bool {
    // REGFX_IMAGE_REDUCED_COPIES=0: every picture is reduced on every frame, as it was. For
    // comparing the two.
    static const bool off = [] {
      const char* env = std::getenv("REGFX_IMAGE_REDUCED_COPIES");
      return env && env[0] == '0';
    }();
    return off;
  }

  /// A picture drawn much smaller than it is -- a cover, a thumbnail -- is reduced by the image
  /// program on every frame: a Catmull-Rom kernel stretched over the texels a pixel covers, a
  /// few dozen taps a pixel (sampleReduced in image.frag.hlsl). Drawn where it sits still, or
  /// only moves, the same reduction comes out every time; it is made once instead, into a
  /// texture of the size the picture is drawn at, and `d` draws that 1:1. The pixels are the
  /// same as reduced in place, but for where they fall: the copy is sampled on the picture's
  /// own pixel grid, which a picture placed between pixels then reads with a bilinear tap.
  ///
  /// Only where it pays: an upright picture with no tiling, reduced along an axis, at a size
  /// lists show pictures at. The copy keeps the picture's own encoding: what `d` does
  /// after sampling -- opacity, the colour transform, a colour filter -- it still does.
  void useReducedCopy(ImageDraw& d, ImagePrivate* ip, const Arc<Texture>& texture, const Rect& src, const Rect& dst) {
    const Matrix2D& m = current_state.matrix;
    if (m.b != 0.0f || m.c != 0.0f || m.a <= 0.0f || m.d <= 0.0f) return;
    if (ip->alpha_only || ip->gray) return;
    if (ip->gpu_format != PixelFormat::R8G8B8A8Unorm && ip->gpu_format != PixelFormat::B8G8R8A8Unorm) return;
    const float dev_w = dst.width() * m.a, dev_h = dst.height() * m.d;
    // Not reduced along either axis: the image program does not reduce it either.
    if (dev_w >= src.width() && dev_h >= src.height()) return;
    const uint32_t w = static_cast<uint32_t>(std::lround(dev_w));
    const uint32_t h = static_cast<uint32_t>(std::lround(dev_h));
    constexpr uint32_t MAX_SIDE = 1024;
    if (w < 4 || h < 4 || w > MAX_SIDE || h > MAX_SIDE) return;

    // What the reduction itself depends on: the clamp, and an opaque picture read as opaque.
    const uint32_t flags = IMG_MIPMAP | (static_cast<uint32_t>(d.ubo.u_flags) & (IMG_CLAMP | IMG_OPAQUE));
    ReducedImageKey key;
    key.shared = ip->shared.get();
    key.width = w;
    key.height = h;
    key.src[0] = src.min_x;
    key.src[1] = src.min_y;
    key.src[2] = src.max_x;
    key.src[3] = src.max_y;
    key.orientation = static_cast<uint8_t>(ip->orientation);
    key.flags = flags;

    auto& cache = context->reduced_images;
    std::shared_ptr<ReducedImage> entry;
    if (auto it = cache.find(key); it != cache.end()) {
      entry = it->second;
    } else {
      // A bound on what the copies hold: past it, pictures are reduced on every frame again
      // until the ones not drawn any more are let go of.
      constexpr size_t MAX_PIXELS = 16u << 20;
      if (context->reduced_image_pixels + size_t(w) * h > MAX_PIXELS) return;
      // And on how many are made in one frame: a picture whose size is animated would want a
      // new one on every frame, and is reduced in place instead once a frame has made its share.
      constexpr uint32_t MAX_NEW_PER_FRAME = 48;
      if (context->reduced_images_frame != context->getFrameIndex()) {
        context->reduced_images_frame = context->getFrameIndex();
        context->reduced_images_made = 0;
      }
      if (context->reduced_images_made >= MAX_NEW_PER_FRAME) return;
      context->reduced_images_made++;
      TextureDesc desc;
      desc.size = {w, h};
      desc.pixel_format = ip->gpu_format;
      desc.usage = RG_TEXTURE_USAGE_RENDER_TARGET | RG_TEXTURE_USAGE_SHADER_READ;
      desc.label = "regfx.image.reduced";
      Arc<Texture> copy = context->getDevice()->createTexture(desc);
      if (!copy) return;
      entry = std::make_shared<ReducedImage>();
      entry->owner = ip->shared;
      entry->texture = std::move(copy);
      context->reduced_image_pixels += size_t(w) * h;
      cache.emplace(key, entry);
    }
    entry->last_used = context->getFrameIndex();

    if (!entry->rendered) {
      bool queued = false;
      for (const ImageReduction& r : image_reductions) {
        if (r.entry == entry) queued = true;
      }
      if (!queued) {
        // The picture drawn into the copy as `d` would have drawn it onto the target: local
        // [0, w] x [0, h] of the copy is local [0, dst] of `d`.
        ImageReduction r;
        r.entry = entry;
        r.contents.s_texture = texture;
        r.contents.s_sampler = d.sampler;
        r.contents.fragment_ubo.u_flags = static_cast<int32_t>(flags);
        r.contents.fragment_ubo.u_cubic = d.ubo.u_cubic;
        r.contents.fragment_ubo.u_lodBias = d.ubo.u_lodBias;
        const TextureDesc& td = texture->getDesc();
        r.contents.fragment_ubo.u_texSize = {static_cast<float>(td.size.width), static_cast<float>(td.size.height),
                                             1.0f / static_cast<float>(td.size.width), 1.0f / static_cast<float>(td.size.height)};
        const float sx = dst.width() / static_cast<float>(w), sy = dst.height() / static_cast<float>(h);
        image::Instance& inst = r.instance;
        inst = {};
        setTransform(inst, Matrix2D());
        inst.a_bounds = {static_cast<float>(w), static_cast<float>(h)};
        inst.a_uvMatrix0 = {d.uv0[0] * sx, d.uv0[1] * sy, d.uv0[2]};
        inst.a_uvMatrix1 = {d.uv1[0] * sx, d.uv1[1] * sy, d.uv1[2]};
        inst.a_clamp = d.clamp;
        inst.a_color = {1.0f, 1.0f, 1.0f, 1.0f};
        // All of it inside: a rect on pixel boundaries (see addImageDraw).
        inst.a_clip = {0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h)};
        inst.a_rounding = {-1.0f, 0.0f, 0.0f, 0.0f};
        image_reductions.push_back(std::move(r));
      }
    }

    // `d` draws the copy now, texel for pixel.
    d.texture = entry->texture;
    d.sampler = samplerFor(FilterMode::Linear, MipmapMode::None, WrapMode::ClampToEdge, WrapMode::ClampToEdge);
    d.ubo.u_flags &= ~(IMG_CUBIC | IMG_MIPMAP | IMG_CLAMP | IMG_DECAL_X | IMG_DECAL_Y);
    d.uv0[0] = 1.0f / dst.width();
    d.uv0[1] = 0.0f;
    d.uv0[2] = 0.0f;
    d.uv1[0] = 0.0f;
    d.uv1[1] = 1.0f / dst.height();
    d.uv1[2] = 0.0f;
    d.clamp = {-1e9f, -1e9f, 1e9f, 1e9f};
  }

  /// Makes the reduced copies the canvas drew and nothing had made yet (useReducedCopy). After
  /// the uploads: a copy reads its picture, which may have been uploaded just now.
  void encodeImageReductions(CommandBuffer* cmd, TransientBuffer& vertex_buffer) {
    for (ImageReduction& r : image_reductions) {
      const Arc<Texture>& target = r.entry->texture;
      const TextureDesc& desc = target->getDesc();
      RenderPassDesc pass_desc = {};
      pass_desc.color_attachment.texture = target;
      pass_desc.color_attachment.load_op = LoadOp::Clear;
      pass_desc.color_attachment.clear_color = Color {0.0f, 0.0f, 0.0f, 0.0f};
      RenderPassEncoder* pass = cmd->beginRenderPass(pass_desc);
      if (!pass) continue;
      Viewport viewport;
      viewport.x = 0;
      viewport.y = 0;
      viewport.width = desc.size.width;
      viewport.height = desc.size.height;
      pass->setViewport(viewport);
      pass->setScissor({0, 0, static_cast<uint16_t>(desc.size.width), static_cast<uint16_t>(desc.size.height)});
      pass->setVertexBuffer(context->getPositiveQuadVertex());
      pass->setIndexBuffer(context->getPositiveQuadIndex());
      pass->setIndexType(IndexType::UInt16);
      pass->setElementCount(6);
      // As the masks are drawn (encodeCommands): GL renders bottom up.
      const float W = static_cast<float>(desc.size.width), H = static_cast<float>(desc.size.height);
      const vec4 rt = isGl() ? vec4 {2.0f / W, 2.0f / H, -1.0f, -1.0f} : vec4 {2.0f / W, -2.0f / H, -1.0f, 1.0f};
      ColorAttachmentDesc color_desc;
      color_desc.pixel_format = desc.pixel_format;
      color_desc.blending_enabled = false;
      PassBinder binder(pass);
      r.contents.render(context, binder, rt, color_desc, uniform_writer, vertex_buffer,
                        std::span<const image::Instance>(&r.instance, 1), BufferView {});
      cmd->endRenderPass(pass);
      r.entry->rendered = true;
    }
    image_reductions.clear();
  }

  // ===========================================================================================
  // Layers
  // ===========================================================================================

  auto pushLayer(const LayerRec& rec, const fx::FRect* device_hint, PixelFormat format = PixelFormat::Unknown) -> uint32_t {
    SaveRecord record;
    record.state = current_state;
    record.alpha = std::clamp(rec.alpha, 0.0f, 1.0f);
    record.blend_mode = rec.blend_mode;
    record.color_filter = rec.color_filter;

    Layer* parent = current_state.layer;
    Layer* L = newLayer();
    L->parent = parent;
    L->format = format == PixelFormat::Unknown ? layer_format : format;

    fx::prepareFilterImages(context, rec.image_filter.get());
    fx::prepareFilterImages(context, rec.backdrop.get());

    const Matrix2D& ctm = current_state.matrix;
    fx::FRect clip = toFRect(getClipBounds());
    // Filters need input from around the visible region.
    const Point outset = fx::filterInputOutset(rec.image_filter.get(), ctm);
    fx::FRect content = clip.outset(outset.x, outset.y).intersect(surfaceRect());
    if (rec.bounds) {
      content = content.intersect(toFRect(computeBounds(ctm, *rec.bounds)));
    }
    if (device_hint) {
      content = content.intersect(device_hint->outset(outset.x, outset.y));
    }
    content = content.roundOut().intersect(surfaceRect());

    const bool reads_backdrop = rec.backdrop || rec.init_with_previous;
    if (!parent || parent->culled || content.empty() || (record.alpha <= 0.0f && !reads_backdrop)) {
      L->culled = true;
    } else {
      L->rect = content;
      L->texture = context->acquireTransientTarget(
          {static_cast<uint32_t>(content.width()) + 2, static_cast<uint32_t>(content.height()) + 2}, L->format);
      if (!L->texture) {
        L->culled = true;
      } else {
        L->ox = content.l - 1.0f;
        L->oy = content.t - 1.0f;
      }
    }

    if (!L->culled) {
      if (rec.image_filter) {
        L->filter = rec.image_filter;
        L->filter_ctm = ctm;
      }
      if (reads_backdrop) {
        L->has_backdrop = true;
        L->backdrop = rec.backdrop;
        L->backdrop_tile = rec.backdrop_tile;
        L->backdrop_ctm = ctm;
        L->backdrop_sdr = rec.backdrop && rec.backdrop_sdr;
        parent->needs_readback = true;
        // What is under the layer must be resolved before the backdrop is read. Like a dst
        // copy, the read joins the current pass if that pass draws nothing under it, so
        // backdrops that follow each other (a toolbar and a tab bar over one page) end the
        // parent's pass once instead of once each. (One pixel more than is read: a filtered
        // fetch at the edge of the region reaches into the next texel.)
        readSegment(*parent, L->rect.outset(1.0f, 1.0f)).deps.push_back(L);
        L->dep_of_parent = true;
      }
    }

    record.layer = L;
    state_stack.push_back(std::move(record));
    current_state.layer = L;
    if (rec.image_filter) {
      current_state.clip_rect = {content.l, content.t, content.r, content.b};
      clearClips();
    }
    clipBoundsChanged();
    return static_cast<uint32_t>(state_stack.size() - 1);
  }

  void restoreTop() {
    RG_TRACE_SCOPE("regfx::CanvasPrivate::restoreTop");
    SaveRecord record = std::move(state_stack.back());
    state_stack.pop_back();
    current_state = record.state;
    clipBoundsChanged();
    // The masks of the state that ends here go; those it was saved with are still below.
    clip_stack.resize(current_state.clip_first + current_state.clip_count);
    if (clip_stack.empty()) {
      folded_clips.clear();
    }
    if (record.layer) {
      finishLayer(record.layer, record);
    }
  }

  void restoreTo(size_t count) {
    while (state_stack.size() > count) {
      restoreTop();
    }
  }

  void finishLayer(Layer* L, const SaveRecord& record) {
    RG_TRACE_SCOPE("regfx::CanvasPrivate::finishLayer");
    if (L->culled) return;
    Layer* parent = current_state.layer;
    if (!parent || parent->culled) return;
    if (!L->dep_of_parent) {
      parent->segments.back().deps.push_back(L);
    }
    if (!record.composite) return;

    fx::FxImage source = layerImage(*L);
    if (L->filter) {
      const fx::FRect limit = toFRect(getClipBounds());
      const Point outset = fx::filterInputOutset(L->filter.get(), L->filter_ctm);
      L->filter_limit = limit.outset(outset.x, outset.y).intersect(surfaceRect());
      const fx::FRect out = fx::filterOutputBounds(L->filter.get(), L->rect, L->filter_ctm, limit).roundOut().intersect(limit.roundOut());
      if (out.empty()) {
        L->filter = nullptr; // nothing visible: still render (deps), but don't composite
        return;
      }
      L->filter_out_rect = out;
      // The result texture is unknown until the graph runs: record the draw over `out` (the
      // promised output bounds) and bind the real texture and uv at encode time.
      source.content = out;
    }
    if (record.alpha <= 0.0f || source.content.empty()) return;
    ImageDraw d = deviceTextureDraw(source.texture, source.content, source.ox, source.oy, FilterMode::Linear, record.color_filter);
    d.color = {1, 1, 1, record.alpha};
    d.blend = record.blend_mode;
    if (L->filter) {
      d.deferred_filter = L;
    }
    addImageDraw(d);
  }

  // ===========================================================================================
  // Encoding
  // ===========================================================================================

  /// Blend state of a batch: a dual-source batch reads its second output as a blend factor.
  static auto batchColorDesc(const CommandBatch& batch, PixelFormat target_format) -> ColorAttachmentDesc {
    const bool dual_source =
        (batch.type == CommandType::SdfColor && contentsOf<SdfColorContents>(*batch.proto).dual_source) ||
        (batch.type == CommandType::Path && contentsOf<PathContents>(*batch.proto).dual_source);
    if (dual_source) return fx::dualSourceColorDesc(batch.blend_mode, target_format);
    return fx::blendModeToColorDesc(batch.blend_mode, target_format);
  }

  auto targetMap(const Layer& L) const -> fx::TargetMap {
    return fx::TargetMap(*L.texture, L.offscreen && isGl());
  }

  auto layerScissor(const fx::TargetMap& map, const Layer& L, const BoundingBox& clip) const -> Scissor {
    const fx::FRect r = toFRect(clip).intersect(L.rect);
    if (r.empty()) return {0, 0, 0, 0};
    return map.scissor(r.l - L.ox, r.t - L.oy, r.r - L.ox, r.b - L.oy);
  }

  auto baseFxContext(CommandBuffer* cmd) -> fx::FxContext {
    fx::FxContext ctx;
    ctx.context = context;
    ctx.cmd = cmd;
    // Filter intermediates are half float: an 8-bit pyramid bands visibly once a dim gradient
    // is upsampled 16-32x. The final write into an 8-bit target is dithered instead.
    ctx.format = PixelFormat::R16G16B16A16Float;
    ctx.flip_offscreen = isGl();
    ctx.dither = props.dither;
    ctx.linear = working_space.transfer.isLinear();
    ctx.limit = surfaceRect();
    return ctx;
  }

  static auto layerImage(const Layer& L) -> fx::FxImage {
    fx::FxImage img;
    img.texture = L.texture;
    img.ox = L.ox;
    img.oy = L.oy;
    img.content = L.rect;
    return img;
  }

  auto ditherFor(PixelFormat f) const -> float {
    return props.dither ? fx::ditherScaleFor(f) : 0.0f;
  }

  /// Binds the filter result of `cmd.deferred_filter` into the recorded composite draw.
  /// Returns false if there is nothing to composite and the command should be dropped.
  auto resolveDeferredComposite(DrawCommand& cmd, PixelFormat target_format) const -> bool {
    const Layer& L = *cmd.deferred_filter;
    const fx::FxImage& r = L.filter_result;
    if (!r || L.filter_out_rect.empty()) return false;
    auto* inst = std::get_if<image::Instance>(&cmd.instance);
    if (cmd.type != CommandType::Image || !inst) return false;
    ImageContents* contents = &contentsOf<ImageContents>(cmd);

    const float tw = r.texW();
    const float th = r.texH();
    contents->s_texture = r.texture;
    contents->fragment_ubo.u_texSize = {tw, th, 1.0f / tw, 1.0f / th};
    // The quad covers filter_out_rect (recorded); map it back to the result's texels.
    const fx::FRect& rect = L.filter_out_rect;
    inst->a_uvMatrix0 = {r.sx / tw, 0.0f, (rect.l - r.ox) * r.sx / tw};
    inst->a_uvMatrix1 = {0.0f, r.sy / th, (rect.t - r.oy) * r.sy / th};
    // Preserve a clamped filter's edge during reconstruction too. Decal would
    // fade the B-spline taps toward the transparent padding of the pooled target.
    if (r.edge == TileMode::Clamp) {
      // Inset by half a texel, collapsing to the centre when the content is narrower than one.
      const float hx = 0.5f / tw, hy = 0.5f / th;
      vec4 c {r.u(r.content.l), r.v(r.content.t), r.u(r.content.r), r.v(r.content.b)};
      c.x = std::min(c.x + hx, (c.x + c.z) * 0.5f);
      c.z = std::max(c.z - hx, c.x);
      c.y = std::min(c.y + hy, (c.y + c.w) * 0.5f);
      c.w = std::max(c.w - hy, c.y);
      inst->a_clamp = c;
      contents->fragment_ubo.u_flags |= IMG_CLAMP;
    } else {
      inst->a_clamp = {r.u(r.content.l), r.v(r.content.t), r.u(r.content.r), r.v(r.content.b)};
      contents->fragment_ubo.u_flags |= IMG_DECAL_X | IMG_DECAL_Y;
    }
    // A reduced-resolution result (a blur pyramid level) is upsampled with a B-spline, like
    // the copy this draw replaces did.
    if (r.sx < 0.75f || r.sy < 0.75f) {
      contents->fragment_ubo.u_flags |= IMG_BSPLINE;
    }
    // Only a filtered result of higher precision needs dithering on its way into an 8-bit
    // target; a pass-through result is already in the layer's own format, and so is a blur
    // that needed no pyramid (it has dithered itself, see blurImage).
    if (r.texture != L.texture && r.texture->getDesc().pixel_format != target_format) {
      contents->fragment_ubo.u_ditherScale = ditherFor(target_format);
    }
    return true;
  }

  /// Runs `filter` on `src` and writes the result over `target` (cleared outside it).
  void resolveFilter(fx::FxContext& ctx, const ImageFilter* filter, const fx::FxImage& src, const fx::FxImage& target) {
    const fx::FxImage result = fx::evaluateFilter(ctx, filter, src);
    if (!result) {
      runClear(ctx, target);
      return;
    }
    fx::EffectParams p;
    // Only a filtered (F16) result needs dithering on its way into an 8-bit target.
    if (result.texture != src.texture && result.texture->getDesc().pixel_format != target.texture->getDesc().pixel_format) {
      p.dither_scale = ditherFor(target.texture->getDesc().pixel_format);
    }
    fx::runEffect(ctx, target, result, p);
  }

  void encodeBackdrop(CommandBuffer* cmd, Layer& L) {
    fx::FxContext ctx = baseFxContext(cmd);
    ctx.ctm = L.backdrop_ctm;
    const Point outset = fx::filterInputOutset(L.backdrop.get(), L.backdrop_ctm);
    ctx.limit = L.rect.outset(outset.x, outset.y).intersect(surfaceRect().outset(outset.x, outset.y));
    // What is under the layer, extended past its bounds by the tile mode so edge pixels are
    // filtered against plausible content instead of transparency.
    fx::FxImage src = layerImage(*L.parent);
    src.content = L.rect.intersect(L.parent->rect);
    src.edge = L.backdrop_tile;
    if (src.content.empty()) {
      runClear(ctx, layerImage(L));
      return;
    }
    // Before the filter, not after: a blur spreads a highlight's light far over what is next to it.
    if (L.backdrop_sdr && L.parent->texture->getDesc().pixel_format == PixelFormat::R16G16B16A16Float) {
      if (fx::FxImage held = fx::makeTarget(ctx, src.content)) {
        // A matrix stage ends in 0..1, whatever the matrix.
        ColorFilterGpu clamp;
        ColorFilter::Matrix(ColorMatrix {})->getPrivate()->toGpu(clamp);
        fx::EffectParams p;
        p.color_filter = &clamp;
        fx::runEffect(ctx, held, src, p);
        held.edge = src.edge;
        src = held;
      }
    }
    resolveFilter(ctx, L.backdrop.get(), src, layerImage(L));
  }

  void runClear(fx::FxContext& ctx, const fx::FxImage& target) {
    RenderPassDesc rp;
    rp.color_attachment.texture = target.texture;
    rp.color_attachment.load_op = LoadOp::Clear;
    rp.color_attachment.clear_color = Color {0, 0, 0, 0};
    rp.render_area = fx::TargetMap(*target.texture, ctx.flip_offscreen)
                         .clearArea((target.content.l - target.ox) * target.sx, (target.content.t - target.oy) * target.sy,
                                    (target.content.r - target.ox) * target.sx, (target.content.b - target.oy) * target.sy);
    RenderPassEncoder* pass = ctx.cmd->beginRenderPass(rp);
    if (pass) {
      ctx.cmd->endRenderPass(pass);
    }
  }

  void encodeLayer(CommandBuffer* cmd, Layer& L) {
    RG_TRACE_SCOPE("regfx::CanvasPrivate::encodeLayer");
    if (L.culled || !L.texture) return;
    auto& vertex_buffer = context->getTransientVertexBuffer();
    const PixelFormat target_format = L.texture->getDesc().pixel_format;
    const fx::TargetMap map = targetMap(L);
    const vec4 rt = map.rtMatrix(L.ox, L.oy);

    bool first_pass = true;
    if (L.has_backdrop) {
      encodeBackdrop(cmd, L);
      first_pass = false;
    }

    for (Segment& seg : L.segments) {
      for (Layer* dep : seg.deps) {
        encodeLayer(cmd, *dep);
      }
      // Child layers are encoded, so their filter results exist now.
      std::erase_if(seg.commands, [&](DrawCommand* c) {
        return c->deferred_filter && !resolveDeferredComposite(*c, target_format);
      });
      for (const DstCopyOp& copy : seg.copies) {
        fx::FxContext ctx = baseFxContext(cmd);
        fx::FxImage dst;
        dst.texture = copy.dst;
        dst.ox = copy.rect.l;
        dst.oy = copy.rect.t;
        dst.content = copy.rect;
        fx::EffectParams p;
        p.tile = TileMode::Clamp;
        fx::runEffect(ctx, dst, layerImage(L), p);
      }
      if (seg.commands.empty() && !first_pass) continue;

      buildBatches(seg.commands);
      uploadBatchInstances(vertex_buffer);

      // First pass of an offscreen layer starts transparent; the root keeps the surface
      // contents unless the canvas was cleared, its linear picture (linear_root) included.
      RenderPassDesc desc = {};
      desc.color_attachment.texture = L.texture;
      const bool clear = first_pass && (L.clear_color.has_value() || (L.offscreen && !L.keeps_contents));
      desc.color_attachment.load_op = clear ? LoadOp::Clear : LoadOp::Load;
      desc.color_attachment.clear_color = L.clear_color.value_or(Color {0, 0, 0, 0});
      first_pass = false;

      // The scissors of the batches, and with them what the pass draws over. A pass that
      // keeps the target's contents tells the backend, so that a tile-based GPU loads and
      // stores those tiles only (a small update of a large surface, the pass after a
      // backdrop or a dst copy). A pass that clears writes the layer's part of its texture,
      // which for a pooled texture is not all of it (TargetMap::clearArea).
      pass_scissors.resize(batches.size());
      uint32_t area_l = UINT32_MAX, area_t = UINT32_MAX, area_r = 0, area_b = 0;
      for (size_t i = 0; i < batches.size(); i++) {
        const Scissor s = batches[i].data_used == 0 ? Scissor {} : layerScissor(map, L, batches[i].clip_bounds);
        pass_scissors[i] = s;
        if (s.width == 0 || s.height == 0) continue;
        area_l = std::min<uint32_t>(area_l, s.x);
        area_t = std::min<uint32_t>(area_t, s.y);
        area_r = std::max<uint32_t>(area_r, static_cast<uint32_t>(s.x) + s.width);
        area_b = std::max<uint32_t>(area_b, static_cast<uint32_t>(s.y) + s.height);
      }
      if (clear) {
        desc.render_area = map.clearArea(L.rect.l - L.ox, L.rect.t - L.oy, L.rect.r - L.ox, L.rect.b - L.oy);
      } else {
        // Nothing to draw and nothing to clear: no pass.
        if (area_r == 0) continue;
        desc.render_area = {static_cast<uint16_t>(area_l), static_cast<uint16_t>(area_t),
                            static_cast<uint16_t>(area_r - area_l), static_cast<uint16_t>(area_b - area_t)};
      }
      RenderPassEncoder* render_pass = cmd->beginRenderPass(desc);
      if (!render_pass) continue;

      render_pass->setViewport(map.viewport());
      render_pass->setVertexBuffer(context->getPositiveQuadVertex());
      render_pass->setIndexBuffer(context->getPositiveQuadIndex());
      render_pass->setIndexType(IndexType::UInt16);
      render_pass->setElementCount(6);
      PassBinder binder(render_pass);
      for (size_t batch_index = 0; batch_index < batches.size(); batch_index++) {
        const auto& batch = batches[batch_index];
        const Scissor scissor = pass_scissors[batch_index];
        if (scissor.width == 0 || scissor.height == 0) continue;
        const ColorAttachmentDesc color_desc = batchColorDesc(batch, target_format);
        render_pass->setScissor(scissor);
        const uint8_t* const data = batch_instances.data() + batch.data_first;
        visitContents(*batch.proto, [&]<typename T0>(const T0& contents) {
          using Instance = typename std::decay_t<T0>::Instance;
          if constexpr (std::is_same_v<std::decay_t<T0>, PathContents>) {
            const size_t range_count = batch.data_used / sizeof(PathRange);
            for (size_t i = 0; i < range_count; i++) {
              PathRange range;
              memcpy(&range, data + i * sizeof(PathRange), sizeof(PathRange));
              contents.render(context, binder, rt, color_desc, uniform_writer, vertex_buffer,
                              std::span<const path::Instance>(path_frame.instances.data() + range.first, range.count), BufferView {});
            }
            return;
          }
          std::span<const Instance> instances(reinterpret_cast<const Instance*>(data), batch.data_used / sizeof(Instance));
          contents.render(context, binder, rt, color_desc, uniform_writer, vertex_buffer, instances, batch.uploaded);
        });
      }
      cmd->endRenderPass(render_pass);
    }

    if (L.filter) {
      fx::FxContext ctx = baseFxContext(cmd);
      ctx.ctm = L.filter_ctm;
      ctx.limit = L.filter_limit;
      L.filter_result = fx::evaluateFilter(ctx, L.filter.get(), layerImage(L));
      // The composite quad and saved clip limit the output. Keep the filter's
      // sampling content intact: upsampling reads past a damage edge, and
      // cropping here makes decal sampling fade it toward transparent.
    }
  }
};

void drawGlyphsImpl(CanvasPrivate* canvas, const Paint& paint, const Font& font, Point origin,
                    std::span<const uint32_t> glyphs, std::span<const Point> positions) {
  RG_TRACE_SCOPE("regfx::drawGlyphsImpl");
  if (!font) return;
  if (!canvas->context) return;
  if (auto reduced = CanvasPrivate::reduceBlendMode(paint)) {
    drawGlyphsImpl(canvas, *reduced, font, origin, glyphs, positions);
    return;
  }
  if (CanvasPrivate::needsLayer(paint, true) && !glyphs.empty()) {
    // Bounds from the pen positions padded by the em size (cheap and conservative).
    float x0 = 1e30f, y0 = 1e30f, x1 = -1e30f, y1 = -1e30f;
    const size_t n = std::min(glyphs.size(), positions.size());
    for (size_t i = 0; i < n; i++) {
      x0 = std::min(x0, positions[i].x);
      y0 = std::min(y0, positions[i].y);
      x1 = std::max(x1, positions[i].x);
      y1 = std::max(y1, positions[i].y);
    }
    const float pad = font.size * 1.5f + 2.0f;
    const Rect local {origin.x + x0 - pad, origin.y + y0 - pad, origin.x + x1 + pad, origin.y + y1 + pad};
    canvas->withImplicitLayer(paint, CanvasPrivate::computeBounds(canvas->current_state.matrix, local), true,
                              [&](const Paint& inner) { drawGlyphsImpl(canvas, inner, font, origin, glyphs, positions); });
    return;
  }
  FontManager* font_mgr = canvas->context->getFontManager();
  if (!font_mgr) return;
  const size_t count = std::min(glyphs.size(), positions.size());
  if (count == 0) return;
  Matrix2D base_transform = canvas->current_state.matrix;
  base_transform.translate(origin.x, origin.y);
  const float scale_x = length(vec2(base_transform.a, base_transform.b));
  const float scale_y = length(vec2(base_transform.c, base_transform.d));
  if (scale_x <= 0.0f || scale_y <= 0.0f) return;
  const float scale = std::max(scale_x, scale_y);

  // Atlas glyphs are bitmaps made for the pixel grid: they are only right for upright,
  // uniformly scaled text. Everything else - rotation, skew, anisotropic scale, strokes, very
  // large glyphs and FontMode::Path - draws the outlines with the path renderer.
  const float tolerance = 1e-4f * scale;
  const bool upright = std::abs(base_transform.b) <= tolerance && std::abs(base_transform.c) <= tolerance &&
                       base_transform.a > 0.0f && base_transform.d > 0.0f &&
                       std::abs(scale_x - scale_y) <= 1e-3f * scale;
  constexpr float MAX_ATLAS_GLYPH_SIZE = 256.0f;
  const bool scalable = font.face->isScalable();
  const bool as_paths =
      scalable && (font.mode == FontMode::Path ||
                   (font.mode != FontMode::Color && (paint.style == PaintStyle::Stroke || !upright ||
                                                     font.size * scale > MAX_ATLAS_GLYPH_SIZE)));
  constexpr float STEPS = static_cast<float>(RG_FONT_SUBPIXEL_STEPS);

  if (as_paths) {
    const GlyphRunSource source(font);
    if (!source) return;
    const Matrix2D saved = canvas->current_state.matrix;
    for (size_t i = 0; i < count; ++i) {
      const Path* outline = source.outline(glyphs[i]);
      if (!outline || outline->isEmpty()) continue;
      Matrix2D glyph_transform = base_transform;
      glyph_transform.translate(positions[i].x, positions[i].y);
      if (upright) {
        // Same quarter-pixel grid as the atlas glyphs. It also lets the path cache reuse a
        // glyph's tiles between positions.
        glyph_transform.tx = std::round(glyph_transform.tx * STEPS) / STEPS;
        glyph_transform.ty = std::round(glyph_transform.ty * STEPS) / STEPS;
      }
      canvas->current_state.matrix = glyph_transform;
      canvas->drawPathImpl(paint, *outline);
    }
    canvas->current_state.matrix = saved;
    return;
  }

  // Only a translation is left of the matrix: the scale goes into the raster size.
  // Each pen coordinate is split into a whole pixel and one of RG_FONT_SUBPIXEL_STEPS offsets
  // rendered into the glyph bitmap, so text moves smoothly. Hinted glyphs are fitted to pixel
  // rows and bitmap strikes have no variants: those snap to whole pixels.
  const bool subpixel_x = scalable && font.mode != FontMode::Color;
  const bool subpixel_y = subpixel_x && font.hinting == FontHinting::None;
  auto split = [](float device, bool subpixel, uint8_t& step) -> float {
    step = 0;
    if (!subpixel) return std::round(device);
    // floor(x + 0.5) on the step grid: one floor instead of floor + round.
    const float snapped = std::floor(device * STEPS + 0.5f);
    const float pixel = std::floor(snapped * (1.0f / STEPS));
    step = static_cast<uint8_t>(static_cast<int32_t>(snapped - pixel * STEPS));
    return pixel;
  };
  // The sized font instance is the same for the whole run: look it up once.
  // COLR glyphs that ask for the text color get the paint's (its alpha tints the whole glyph).
  const GlyphRunSource source(*font_mgr, font, scale, ColrForeground(paint.color));
  if (!source) return;
  // A gradient paints every glyph's own box, so its glyphs stay commands of their own.
  const auto* gradient = std::get_if<Gradient>(&paint.color_source.fill);
  const bool per_glyph_fill = gradient && CanvasPrivate::stopsOf(*gradient).count >= 2;
  CanvasPrivate::GlyphRunRecorder run(*canvas, paint, base_transform);
  for (size_t i = 0; i < count; ++i) {
    const Point device = base_transform.mapPoint(positions[i]);
    uint8_t step_x = 0;
    uint8_t step_y = 0;
    const float pixel_x = split(device.x, subpixel_x, step_x);
    const float pixel_y = split(device.y, subpixel_y, step_y);
    const Glyph& glyph = source.glyph(glyphs[i], step_x, step_y);
    if (glyph.width <= 0 || glyph.height <= 0) continue;
    const Arc<Texture>& atlas_texture = FontManagerInternal::atlasPage(*font_mgr, glyph.atlas_mode, glyph.atlas_page);
    if (!atlas_texture) continue;
    Matrix2D glyph_transform;
    if (glyph.scale != 1.0f) {
      // Bitmap strike: no subpixel variants, scale the bitmap to the requested size.
      glyph_transform.translate(device.x + glyph.bearing_x, pixel_y - glyph.bearing_y);
      glyph_transform.scale(glyph.scale, glyph.scale);
    } else {
      glyph_transform.translate(pixel_x + glyph.bearing_x, pixel_y - glyph.bearing_y);
    }
    if (glyph.is_color) {
      run.flush(); // what was drawn before it stays under it
      canvas->drawColorGlyphImpl(paint, glyph_transform, glyph, atlas_texture);
    } else if (per_glyph_fill) {
      canvas->drawGlyphImpl(paint, glyph_transform, glyph, atlas_texture);
    } else {
      run.add(glyph_transform, glyph, atlas_texture);
    }
  }
  run.flush();
}

void drawTextImpl(CanvasPrivate* canvas, const Paint& paint, const Font& font, const Point& pos, std::string_view text) {
  RG_TRACE_SCOPE("regfx::drawTextImpl");
  if (!font || text.empty()) return;
  if (!canvas->context) return;
  FontManager* font_mgr = canvas->context->getFontManager();
  if (!font_mgr) return;
  const ShapedText& shaped = text::ShapeTextCached(font, text, {}, TextDirection::Auto, {});
  drawGlyphsImpl(canvas, paint, font, pos, shaped.glyphs, shaped.positions);
}

Canvas::Canvas()
    : pimpl(New<CanvasPrivate>(heapAlloc())) {}
Canvas::~Canvas() {
  pimpl->recycleInstances();
  pimpl->attach(nullptr);
  Delete(heapAlloc(), pimpl);
}

void Canvas::setContext(Context* context) {
  ContextPrivate* next = context ? context->getPrivate() : nullptr;
  if (next != pimpl->context && pimpl->context) {
    // What was recorded names the textures, buffers and path memory of the context it was
    // recorded with: none of it can be encoded with another one.
    reset();
  }
  pimpl->attach(next);
  pimpl->clipBoundsChanged();
  pimpl->dual_source_available = pimpl->context && pimpl->context->getProgramSdfColorDual() != nullptr;
  pimpl->dual_source_ok = pimpl->dual_source_available;
}
auto Canvas::getContext() const -> Context* {
  return pimpl->context ? pimpl->context->getOwner() : nullptr;
}

void Canvas::setSurface(Arc<Texture> surface, const SurfaceProps& props) {
  pimpl->setSurface(std::move(surface), props);
}

auto Canvas::getSurface() const -> Arc<Texture> {
  return pimpl->surface;
}

auto Canvas::getSurfaceProps() const -> const SurfaceProps& {
  return pimpl->props;
}

void Canvas::reset() {
  pimpl->resetAll();
}

void Canvas::encodeCommands(CommandBuffer* command_encoder) {
  RG_TRACE_SCOPE("regfx::Canvas::encodeCommands");
  if (!pimpl->surface || !command_encoder || !pimpl->root || !pimpl->context) {
    return;
  }

  // Layers left open are composited, like an implicit restoreToCount(0).
  pimpl->restoreTo(0);

  auto& uniform_buffer = pimpl->context->getTransientUniformBuffer();
  auto& vertex_buffer = pimpl->context->getTransientVertexBuffer();
  pimpl->uniform_writer.begin(uniform_buffer);

  for (const auto& render_task : pimpl->gpu_mask_renders) {
    RenderPassDesc mask_pass_desc = {};
    mask_pass_desc.color_attachment.texture = render_task.texture;
    mask_pass_desc.color_attachment.load_op = LoadOp::Clear;
    mask_pass_desc.color_attachment.clear_color = Color {0.0f, 0.0f, 0.0f, 0.0f};

    RenderPassEncoder* mask_pass = command_encoder->beginRenderPass(mask_pass_desc);
    if (!mask_pass) continue;

    Viewport mask_viewport;
    mask_viewport.x = 0;
    mask_viewport.y = 0;
    mask_viewport.width = render_task.width;
    mask_viewport.height = render_task.height;
    mask_pass->setViewport(mask_viewport);
    mask_pass->setScissor({0, 0, static_cast<uint16_t>(render_task.width), static_cast<uint16_t>(render_task.height)});

    mask_pass->setVertexBuffer(pimpl->context->getPositiveQuadVertex());
    mask_pass->setIndexBuffer(pimpl->context->getPositiveQuadIndex());
    mask_pass->setIndexType(IndexType::UInt16);
    mask_pass->setElementCount(6);

    ColorAttachmentDesc mask_color_desc;
    mask_color_desc.pixel_format = render_task.texture->getDesc().pixel_format;
    mask_color_desc.blending_enabled = false;

    mask_pass->setPipeline(pimpl->context->getPipelineCache().getPipeline(RenderPipelineDesc {
        .program = pimpl->context->getProgramSdfColor(),
        .color_desc = mask_color_desc,
        .primitive_mode = PrimitiveMode::Triangle,
    }));

    // The transform takes the rect to the pixels of the mask texture, like every other draw's
    // takes it to the pixels of its target: the vertex stage works the width of the
    // anti-aliased edge out of the transform alone (LocalPixelSteps in sdf_shape.hlsl), so a
    // scale may not hide in u_rtMatrix. The mask is `px_x` by `px_y` texels per local unit.
    const float px_x = static_cast<float>(render_task.width) / render_task.w_local_padded;
    const float px_y = static_cast<float>(render_task.height) / render_task.h_local_padded;
    const Matrix2D draw_transform(px_x, 0.0f, 0.0f, px_y,
                                  (render_task.rect.min_x - render_task.x_start_local_padded) * px_x,
                                  (render_task.rect.min_y - render_task.y_start_local_padded) * px_y);
    vec2 extent = {render_task.rect.max_x - render_task.rect.min_x, render_task.rect.max_y - render_task.rect.min_y};

    sdf_color::Instance inst = {};
    setTransform(inst, draw_transform);
    inst.a_bounds = extent;
    inst.a_shape = SHAPE_RECT;
    inst.a_thickness = 0.0f;
    inst.a_rounding = {render_task.rounding.tl, render_task.rounding.tr, render_task.rounding.bl, render_task.rounding.br};
    setColor(inst, Color {1.0f, 1.0f, 1.0f, 1.0f});

    sdf_color::VertexUBO vertex_ubo = {};
    const float W = static_cast<float>(render_task.width);
    const float H = static_cast<float>(render_task.height);
    vertex_ubo.u_rtMatrix.x = 2.0f / W;
    vertex_ubo.u_rtMatrix.z = -1.0f;
    if (pimpl->isGl()) {
      vertex_ubo.u_rtMatrix.y = 2.0f / H;
      vertex_ubo.u_rtMatrix.w = -1.0f;
    } else {
      vertex_ubo.u_rtMatrix.y = -2.0f / H;
      vertex_ubo.u_rtMatrix.w = 1.0f;
    }

    sdf_color::FragmentUBO fragment_ubo = {};
    fragment_ubo.u_fillMode = FM_SOLID;
    fragment_ubo.u_useMask = false;

    mask_pass->bindTexture(sdf_color::s_mask, pimpl->context->getDummyTexture());
    mask_pass->bindTexture(sdf_color::s_lut, pimpl->context->getDummyTexture());
    mask_pass->bindUniform(sdf_color::Vertex_UBO, uniform_buffer.emplaceUniform(vertex_ubo));
    mask_pass->bindUniform(sdf_color::Fragment_UBO, uniform_buffer.emplaceUniform(fragment_ubo));

    auto instance_view = vertex_buffer.emplace(std::span(reinterpret_cast<const uint8_t*>(&inst), sizeof(inst)));
    mask_pass->setInstanceBuffer(instance_view);
    mask_pass->setInstanceCount(1);
    mask_pass->draw();

    command_encoder->endRenderPass(mask_pass);
  }

  pimpl->gpu_mask_renders.clear();
  pimpl->context->getClipMaskCache()->purgeUnused(pimpl->context, pimpl->context->getFrameIndex());

  // Paths: tile what is new, then send new segments to the GPU before any pass draws them.
  pimpl->resolvePaths();
  if (pimpl->path_frame_held) {
    pimpl->context->getPathStore().flush(pimpl->context, command_encoder, pimpl->context->getFrameIndex());
  }

  pimpl->context->uploadDirty(command_encoder);
  pimpl->encodeImageReductions(command_encoder, vertex_buffer);

  // Root target: the surface itself, or an intermediate when the root is read back (backdrops,
  // advanced blending) and the surface can't be sampled, or when the output needs an encode
  // pass (PQ / HLG / scaled scRGB).
  Layer& root = *pimpl->root;
  const bool surface_readable = (pimpl->surface->getDesc().usage & RG_TEXTURE_USAGE_SHADER_READ) != 0;
  const bool use_intermediate = pimpl->output_transform || (root.needs_readback && (pimpl->isGl() || !surface_readable));
  if (use_intermediate) {
    if (pimpl->output_transform) {
      root.texture = pimpl->ensureLinearRoot(command_encoder);
      root.keeps_contents = true;
    } else {
      root.texture = pimpl->context->acquireTransientTarget(pimpl->surface_size, pimpl->root_format);
    }
    root.offscreen = true;
  }
  if (!root.texture) {
    root.texture = pimpl->surface;
    root.offscreen = false;
  }
  root.ox = 0.0f;
  root.oy = 0.0f;
  pimpl->encodeLayer(command_encoder, root);
  pimpl->uniform_writer.end();

  if (root.texture != pimpl->surface) {
    fx::FxContext ctx = pimpl->baseFxContext(command_encoder);
    fx::FxImage src = CanvasPrivate::layerImage(root);
    // Without a clear the canvas content goes over whatever the surface already holds.
    const bool replaces_surface = root.clear_color.has_value() || pimpl->output_transform;
    fx::FxImage dst;
    dst.texture = pimpl->surface;
    dst.content = pimpl->surfaceRect();
    fx::EffectParams p;
    p.tile = TileMode::Clamp;
    p.target_is_offscreen = false;
    ColorXformGpu xform;
    if (pimpl->output_transform) {
      const ColorSpace& out_cs = pimpl->props.color_space;
      // scRGB: 1.0 == 80 nits, so SDR white sits at sdr_white / 80.
      const float scale = out_cs.transfer.isLinear() ? pimpl->linearWhiteScale() : 1.0f;
      fx::xformToGpu(pimpl->working_space, out_cs, pimpl->props.sdr_white_nits, scale, xform);
      p.xform = &xform;
      p.dither_scale = pimpl->ditherFor(pimpl->surface->getDesc().pixel_format);
    }
    if (replaces_surface) {
      p.pipeline_blend = BlendMode::Src;
      p.load = LoadOp::DontCare;
    } else {
      p.pipeline_blend = BlendMode::SrcOver;
      p.load = LoadOp::Load;
    }
    fx::runEffect(ctx, dst, src, p);
  }
}

void Canvas::clearColor(const Color& color) {
  Layer* layer = pimpl->current_state.layer ? pimpl->current_state.layer : pimpl->root;
  if (!layer) return;
  CanvasPrivate::replaceLayerContents(*layer, premulColor(pimpl->toWorking(color)));
}


auto Canvas::save() -> uint32_t {
  SaveRecord record;
  record.state = pimpl->current_state;
  pimpl->state_stack.push_back(std::move(record));
  return static_cast<uint32_t>(pimpl->state_stack.size() - 1);
}

void Canvas::restore(uint32_t pos) {
  RG_TRACE_SCOPE("regfx::Canvas::restore");
  if (pos < pimpl->state_stack.size()) {
    pimpl->restoreTo(pos);
  }
}

void Canvas::restore() {
  RG_TRACE_SCOPE("regfx::Canvas::restore");
  if (!pimpl->state_stack.empty()) {
    pimpl->restoreTop();
  }
}

auto Canvas::saveLayer(const LayerRec& rec) -> uint32_t {
  RG_TRACE_SCOPE("regfx::Canvas::saveLayer");
  if (!pimpl->surface || !pimpl->context) return save();
  return pimpl->pushLayer(rec, nullptr);
}

auto Canvas::saveLayer(std::optional<Rect> bounds, const Paint* paint) -> uint32_t {
  RG_TRACE_SCOPE("regfx::Canvas::saveLayer");
  LayerRec rec;
  rec.bounds = bounds;
  if (paint) {
    rec.alpha = paint->color.a;
    rec.blend_mode = paint->blend_mode;
    rec.color_filter = paint->color_filter;
    rec.image_filter = paint->image_filter;
    if (paint->mask_filter) {
      rec.image_filter = ImageFilter::Compose(paint->image_filter, pimpl->maskFilterAsImageFilter(paint->mask_filter));
    }
  }
  return saveLayer(rec);
}

auto Canvas::saveLayerAlpha(std::optional<Rect> bounds, float alpha) -> uint32_t {
  LayerRec rec;
  rec.bounds = bounds;
  rec.alpha = alpha;
  return saveLayer(rec);
}

void Canvas::limitHeadroom(float headroom) {
  if (!std::isfinite(headroom) || headroom <= 0.0f) return;
  float& limit = pimpl->current_state.headroom_limit;
  limit = limit > 0.0f ? std::min(limit, headroom) : headroom;
}

auto Canvas::getHeadroomLimit() const -> float {
  return pimpl->targetHeadroom();
}

auto Canvas::getSaveCount() const -> uint32_t {
  return static_cast<uint32_t>(pimpl->state_stack.size());
}

auto Canvas::getTransform() const -> Matrix2D {
  return pimpl->current_state.matrix;
}

void Canvas::translate(float dx, float dy) {
  Matrix2D tm;
  tm.tx = dx;
  tm.ty = dy;
  concat(tm);
}

void Canvas::scale(float sx, float sy) {
  Matrix2D sm;
  sm.a = sx;
  sm.d = sy;
  concat(sm);
}

void Canvas::skew(float kx, float ky) {
  Matrix2D wm;
  wm.c = kx; // skew x by y
  wm.b = ky; // skew y by x
  concat(wm);
}

void Canvas::rotate(float angle) {
  Matrix2D rm;
  rm.a = regfx_cos(angle);
  rm.b = regfx_sin(angle);
  rm.c = -rm.b;
  rm.d = rm.a;
  concat(rm);
}

void Canvas::concat(const Matrix2D& matrix) {
  pimpl->current_state.matrix = pimpl->current_state.matrix * matrix;
}

void Canvas::clipRect(const Rect& rect, ClipOp clip_op) {
  RG_TRACE_SCOPE("regfx::Canvas::clipRect");
  pimpl->applyClipMask(rect, {}, clip_op);
}

void Canvas::clipRoundedRect(const RRect& rrect, ClipOp clip_op) {
  RG_TRACE_SCOPE("regfx::Canvas::clipRoundedRect");
  pimpl->applyClipMask(rrect.rect, CanvasPrivate::fitRounding(rrect.rect, rrect.rounding), clip_op);
}

void Canvas::clipPath(const Path& path, ClipOp clip_op) {
  RG_TRACE_SCOPE("regfx::Canvas::clipPath");
  pimpl->clipPathImpl(path, clip_op);
}

void Canvas::drawRect(const Paint& paint, const Rect& rect) {
  RG_TRACE_SCOPE("regfx::Canvas::drawRect");
  pimpl->drawRectImpl(paint, rect, {});
}

void Canvas::drawRoundedRect(const Paint& paint, const RRect& rrect) {
  RG_TRACE_SCOPE("regfx::Canvas::drawRoundedRect");
  pimpl->drawRectImpl(paint, rrect.rect, CanvasPrivate::fitRounding(rrect.rect, rrect.rounding));
}

void Canvas::drawCircle(const Paint& paint, Point center, float radius) {
  RG_TRACE_SCOPE("regfx::Canvas::drawCircle");
  pimpl->drawRectImpl(paint, Rect::MakeXYWH(center.x - radius, center.y - radius, radius * 2, radius * 2), Rounding(radius));
}

void Canvas::drawPath(const Paint& paint, const Path& path) {
  RG_TRACE_SCOPE("regfx::Canvas::drawPath");
  pimpl->drawPathImpl(paint, path);
}

void Canvas::drawBoxShadow(const RRect& box, const BoxShadow& shadow) {
  RG_TRACE_SCOPE("regfx::Canvas::drawBoxShadow");
  pimpl->drawBoxShadowImpl(box, shadow);
}

void Canvas::drawImage(const Arc<Image>& image, Point pos, const SamplingOptions& sampling, const Paint* paint) {
  if (!image) return;
  const float w = static_cast<float>(image->width());
  const float h = static_cast<float>(image->height());
  pimpl->drawImageImpl(image, Rect {0, 0, w, h}, Rect::MakeXYWH(pos.x, pos.y, w, h), {}, sampling, paint, false);
}

void Canvas::drawImageRect(const Arc<Image>& image, const Rect& dst, const SamplingOptions& sampling, const Paint* paint) {
  RG_TRACE_SCOPE("regfx::Canvas::drawImageRect");
  if (!image) return;
  const float w = static_cast<float>(image->width());
  const float h = static_cast<float>(image->height());
  pimpl->drawImageImpl(image, Rect {0, 0, w, h}, dst, {}, sampling, paint, false);
}

void Canvas::drawImageRect(const Arc<Image>& image, const Rect& src, const Rect& dst, const SamplingOptions& sampling,
                           const Paint* paint, SrcRectConstraint constraint) {
  RG_TRACE_SCOPE("regfx::Canvas::drawImageRect");
  pimpl->drawImageImpl(image, src, dst, {}, sampling, paint, constraint == SrcRectConstraint::Strict);
}

void Canvas::drawImageRRect(const Arc<Image>& image, const Rect& src, const RRect& dst, const SamplingOptions& sampling,
                            const Paint* paint) {
  RG_TRACE_SCOPE("regfx::Canvas::drawImageRRect");
  pimpl->drawImageImpl(image, src, dst.rect, CanvasPrivate::fitRounding(dst.rect, dst.rounding), sampling, paint, true);
}

void Canvas::drawImageNine(const Arc<Image>& image, const IRect& center, const Rect& dst, FilterMode filter, const Paint* paint) {
  if (!image) return;
  const float w = static_cast<float>(image->width());
  const float h = static_cast<float>(image->height());
  const float cl = std::clamp(static_cast<float>(center.left), 0.0f, w);
  const float cr = std::clamp(static_cast<float>(center.right), cl, w);
  const float ct = std::clamp(static_cast<float>(center.top), 0.0f, h);
  const float cb = std::clamp(static_cast<float>(center.bottom), ct, h);
  const float sx[4] = {0.0f, cl, cr, w};
  const float sy[4] = {0.0f, ct, cb, h};
  // Fixed borders shrink proportionally when the destination is smaller than them.
  auto split = [](float d0, float d1, float a, float b, float out[4]) {
    const float avail = d1 - d0;
    const float fixed = a + b;
    const float k = fixed > avail && fixed > 0.0f ? avail / fixed : 1.0f;
    out[0] = d0;
    out[1] = d0 + a * k;
    out[2] = d1 - b * k;
    out[3] = d1;
  };
  float dx[4], dy[4];
  split(dst.min_x, dst.max_x, cl, w - cr, dx);
  split(dst.min_y, dst.max_y, ct, h - cb, dy);
  const SamplingOptions sampling = filter == FilterMode::Nearest ? SamplingOptions::Nearest() : SamplingOptions::Linear();
  for (int j = 0; j < 3; j++) {
    for (int i = 0; i < 3; i++) {
      const Rect s {sx[i], sy[j], sx[i + 1], sy[j + 1]};
      const Rect d {dx[i], dy[j], dx[i + 1], dy[j + 1]};
      if (s.width() <= 0.0f || s.height() <= 0.0f || d.width() <= 0.0f || d.height() <= 0.0f) continue;
      pimpl->drawImageImpl(image, s, d, {}, sampling, paint, true);
    }
  }
}

void Canvas::drawImageTiled(const Arc<Image>& image, const Rect& dst, TileMode tile_x, TileMode tile_y,
                            const Matrix2D& local, const SamplingOptions& sampling, const Paint* paint) {
  pimpl->drawImageImpl(image, Rect {}, dst, {}, sampling, paint, false, tile_x, tile_y, &local);
}

void Canvas::drawText(const Paint& paint, const Font& font, const Point& pos, std::string_view text) {
  drawTextImpl(pimpl, paint, font, pos, text);
}

void Canvas::drawText(const Paint& paint, const Font& font, const Point& pos, std::u32string_view text) {
  std::string utf8;
  utf8.reserve(text.size());
  for (char32_t cp : text) {
    AppendUtf8(utf8, cp);
  }
  drawTextImpl(pimpl, paint, font, pos, utf8);
}

void Canvas::drawGlyphs(const Paint& paint, const Font& font, Point origin,
                        std::span<const uint32_t> glyphs, std::span<const Point> positions) {
  RG_TRACE_SCOPE("regfx::Canvas::drawGlyphs");
  drawGlyphsImpl(pimpl, paint, font, origin, glyphs, positions);
}

void Canvas::drawParagraph(const Paragraph& paragraph, Point offset) {
  RG_TRACE_SCOPE("regfx::Canvas::drawParagraph");
  paragraph.paint(*this, offset);
}

void Canvas::setGridCellSize(uint32_t cell_size) {
  pimpl->sort.grid.setCellSize(cell_size);
}

auto Canvas::getGridCellSize() const -> uint32_t {
  return pimpl->sort.grid.cell_size;
}

} // namespace regfx
