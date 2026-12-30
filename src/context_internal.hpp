#pragma once

#include <atlas.hpp>
#include <regfx/context.hpp>
#include <cstring>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

#include "clip_mask_cache.hpp"
#include "path_store.hpp"
#include <shaders.hpp>

namespace regfx {

class Image;

/// One pool of GPU textures for everything that is allocated per frame or per cache entry:
/// canvas layers, filter intermediates, destination copies and clip masks. Keeping a single
/// pool means one recycling policy and one memory budget instead of a separate idle list (and
/// a separate cap) per subsystem.
///
/// A texture handed out by acquire() must be returned with release() before it can be reused;
/// a released texture is only handed out again a frame later, so commands recorded earlier in
/// the frame that still reference it keep seeing their own content.
class TexturePool {
public:
  struct Request {
    Size size;
    PixelFormat format = PixelFormat::R8G8B8A8Unorm;
    uint32_t usage = RG_TEXTURE_USAGE_RENDER_TARGET | RG_TEXTURE_USAGE_SHADER_READ;
    std::optional<Color> optimized_clear_color;
    const char* label = "PooledTexture";
    /// Exact size match (no rounding up): for textures whose whole surface is uploaded from
    /// the CPU or sampled without a size-aware uv transform.
    bool exact = false;
  };

  auto acquire(Device* device, const Request& request, uint64_t frame) -> Arc<Texture>;
  void release(Arc<Texture> texture, uint64_t frame);
  /// Drops idle textures that are too old or over the memory budget.
  void trim(uint64_t frame);
  void clear() { idle.clear(); idle_bytes = 0; }

  auto idleBytes() const -> size_t { return idle_bytes; }

private:
  struct Idle {
    Arc<Texture> texture;
    uint64_t last_used = 0;
    size_t bytes = 0;
  };

  std::vector<Idle> idle;
  size_t idle_bytes = 0;
};

/// A row of the gradient ramp texture: u = t * uv.x + uv.y, v = uv.z.
struct GradientRamp {
  Arc<Texture> texture; // null: there is no room for another ramp
  vec4 uv {};
};

/// The colors of every gradient that is not a lerp of two (see Gradient): one row of a
/// half float texture each, RAMP_WIDTH texels from t = 0 to t = 1, sampled with a linear
/// filter. One texture for all of them, so that gradients share batches and nothing is made
/// per gradient but a row.
///
/// A gradient is found by its stops (the colors as they are drawn, in the working space). A
/// row that was not drawn from in the frame being recorded goes to the next new gradient;
/// when every row is in use the texture is replaced by one twice as tall.
class GradientCache {
public:
  static constexpr uint32_t RAMP_WIDTH = 256;
  static constexpr uint32_t FIRST_ROWS = 16;
  static constexpr uint32_t MAX_ROWS = 1024;

  /// `offsets`: null for evenly spread stops, else colors.size() offsets, increasing.
  auto get(ContextPrivate* context, std::span<const Color> colors, const float* offsets) -> GradientRamp;
  /// Records the uploads of the rows made since the last call (ContextPrivate::uploadDirty).
  void upload(ContextPrivate* context, BlitPassEncoder* blit_pass);
  /// Forgets every ramp (Context::trimMemory). Not while rows wait for their upload.
  void purge();

  auto textureBytes() const -> size_t { return static_cast<size_t>(rows) * RAMP_WIDTH * 8; }

private:
  struct Entry {
    std::vector<float> key; // count, offsets (if any), colors
    uint64_t last_used = 0;
  };
  struct Pending {
    Arc<Texture> texture;
    uint32_t row = 0;
    std::vector<uint16_t> texels; // RAMP_WIDTH * 4 half floats
  };

  auto rampOf(uint32_t row) const -> GradientRamp;

  Arc<Texture> texture;
  uint32_t rows = 0;
  std::vector<Entry> entries; // by row
  std::unordered_multimap<uint64_t, uint32_t> by_hash;
  uint32_t last_row = UINT32_MAX; // the row of the last hit: gradients come in runs
  std::vector<Pending> pending;
  std::vector<float> key; // scratch
};

struct AsyncUpload {
  Arc<Resource> resource;
  Arc<CommandBuffer> cmd_buffer;
  Arc<Fence> fence;
};

class DrawableSVG;

/// The rasterized drawables (SVG documents at the sizes and colours they are drawn with).
/// They are atlas entries like glyphs: one that is not drawn any more gives its room to
/// another, and the atlas starts over when most of it has gone stale (Atlas::trim).
class DrawableCache {
public:
  Atlas color_atlas;
  /// The drawables that are alive. They hold it weakly (a drawable may outlive the context)
  /// and take themselves out; the cache tells them when the atlas has started over, so that
  /// none of them keeps a page of the old one alive.
  struct Registry {
    std::vector<DrawableSVG*> live;
  };
  std::shared_ptr<Registry> registry = std::make_shared<Registry>();
  uint64_t next_item_id = 1;

  explicit DrawableCache(Device* device)
      : color_atlas(device, PixelFormat::R8G8B8A8Unorm, "DrawableCache") {}
};

/// Everything a Context owns. regfx's own sources work with this type directly (via
/// Context::getPrivate()); the public Context only forwards the embedder-facing subset.
/// A picture drawn much smaller than it is, reduced once to the size it is drawn at (see
/// CanvasPrivate::reducedCopy): the reduction filter of the image program is a few dozen taps
/// a pixel, too many to run on every frame for a picture that sits still or scrolls.
struct ReducedImageKey {
  const void* shared = nullptr; // ImagePrivate::Shared: the pixels
  uint32_t width = 0, height = 0;
  float src[4] = {}; // the part of the picture, in its display pixels
  uint8_t orientation = 0;
  uint32_t flags = 0; // the image program flags the copy was reduced with

  auto operator==(const ReducedImageKey& o) const -> bool {
    return shared == o.shared && width == o.width && height == o.height && src[0] == o.src[0] && src[1] == o.src[1] &&
           src[2] == o.src[2] && src[3] == o.src[3] && orientation == o.orientation && flags == o.flags;
  }
};

struct ReducedImageKeyHash {
  auto operator()(const ReducedImageKey& k) const -> size_t {
    size_t h = std::hash<const void*> {}(k.shared);
    const auto mix = [&](uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); };
    mix((uint64_t(k.width) << 32) | k.height);
    for (float f : k.src) {
      uint32_t bits;
      std::memcpy(&bits, &f, sizeof(bits));
      mix(bits);
    }
    mix((uint64_t(k.orientation) << 32) | k.flags);
    return h;
  }
};

struct ReducedImage {
  std::weak_ptr<void> owner; // the pixels: the copy goes with them
  Arc<Texture> texture;
  uint64_t last_used = 0;
  /// Its pass has been recorded into a command buffer that was encoded; until then each canvas
  /// that draws it records the pass again.
  bool rendered = false;
};

/// Something that points at a context without owning it (a canvas). The context tells it
/// when it goes away, so that what outlives the context does not write into freed memory.
class ContextClient {
public:
  virtual void contextGone() = 0;

protected:
  ~ContextClient() = default;
};

class ContextPrivate {
public:
  Context* owner = nullptr; // the public facade that owns this
  /// The canvases whose context this is (Canvas::setContext), see ContextClient.
  std::vector<ContextClient*> clients;
  Device* device = nullptr;
  FontManager* font_manager = nullptr;
  DrawableCache drawable_cache;
  /// What createSvg makes without being told (Context::setSvgRendering).
  SvgRendering svg_rendering = SvgRendering::Paths;
  PipelineCache pipeline_cache;
  TransientBuffer uniform_buffer;
  TransientBuffer vertex_buffer;
  TransientBuffer index_buffer;
  /// Copy sources of small texture uploads (new atlas entries), see stageUpload().
  TransientBuffer upload_buffer;
  Arc<Program> font_alpha;
  Arc<Program> sdf_color;
  Arc<Program> sdf_color_ds; // dual-source variant, only when the device supports it
  /// A fill with its border as one shape; optional: without it the two are drawn apart.
  Arc<Program> sdf_border;
  Arc<Program> sdf_texture;
  Arc<Program> image;
  Arc<Program> image_plain;
  Arc<Program> shadow;
  Arc<Program> fx_blur;
  Arc<Program> fx_morph;
  Arc<Program> fx_effect;
  std::vector<uint8_t> fx_runtime_vert; // the resource, for createFilterProgram; empty: none
  Arc<Program> path;    // optional: without it Canvas::drawPath draws nothing
  Arc<Program> path_ds; // dual-source variant, only when the device supports it
  PathStore path_store;
  /// The path draws of the last frame and their instances (see PathStore). The canvas that is
  /// being recorded takes it and hands it back when it is reset or destroyed.
  PathFrame path_frame;
  /// A canvas has taken path_frame and draws from the path store's page.
  bool path_frame_lent = false;
  BufferView positive_quad_verts;
  BufferView positive_quad_inds;
  std::vector<Arc<Fence>> unused_fences;
  std::vector<Arc<CommandBuffer>> unused_buffers;
  std::vector<AsyncUpload> uploads;
  Arc<Texture> dummy_texture;
  Arc<Texture> simple_edge_mask;
  ClipMaskCache mask_cache;
  std::unordered_map<ReducedImageKey, std::shared_ptr<ReducedImage>, ReducedImageKeyHash> reduced_images;
  size_t reduced_image_pixels = 0;
  uint64_t reduced_images_frame = 0; // the frame reduced_images_made counts for
  uint32_t reduced_images_made = 0;
  GradientCache gradient_cache;

  std::unordered_map<uint32_t, Arc<Sampler>> samplers; // key: packed filter / mip / wrap modes
  /// The plain samplers of getSampler(FilterMode), which every batch binds one or two of.
  Arc<Sampler> filter_samplers[4];

  TexturePool texture_pool;
  std::vector<Arc<Texture>> used_targets; // transient targets of the frame being recorded
  uint64_t pool_frame = 0;

  std::vector<Arc<Resource>> garbage[TRANSIENT_FRAME_SLOTS];
  uint8_t garbage_slot = 0;
  std::vector<Arc<Image>> pending_images;

  /// Host-visible buffers image uploads are staged in, cut into pieces: the images of a
  /// frame share a few large ones instead of each making (and destroying) its own. One is
  /// busy until the GPU is done with the frame that read it (as long as garbage is kept),
  /// then idle, and cut up again.
  struct Staging {
    Arc<Buffer> buffer;
    size_t size = 0;
    size_t used = 0;
    uint64_t last_used = 0;
  };
  std::vector<Staging> staging_busy[TRANSIENT_FRAME_SLOTS];
  std::vector<Staging> staging_idle;

  explicit ContextPrivate(Device* device);

  // --- Resources (also exposed by Context) --------------------------------------------------

  auto createRenderProgram(Resources resources, ErrorCallback error_callback, std::string_view vert_name, std::string_view frag_name, std::string_view label) -> Arc<Program>;
  auto createComputeProgram(Resources resources, ErrorCallback error_callback, std::string_view compute_name, std::string_view label) -> Arc<Program>;
  auto createFilterProgram(Resources resources, ErrorCallback error_callback, std::string_view frag_name) -> Arc<FilterProgram>;
  auto createObjects(Resources resources, ErrorCallback error_callback) -> bool;
  auto createTexture(TextureDesc desc, ByteView pixels) -> Arc<Texture>;
  void uploadTexture(Texture* texture, ByteView pixels);
  void uploadTextureRegion(Texture* texture, uint32_t x, uint32_t y, Size size, ByteView pixels, uint32_t src_pitch = 0, CommandBuffer* cmd = nullptr, Fence* fence = nullptr);
  auto createSvg(std::string_view svg_document) -> Arc<Drawable>;
  auto createSvg(std::string_view svg_document, SvgRendering rendering) -> Arc<Drawable>;
  auto getSampler(FilterMode mode) -> Arc<Sampler>;
  auto getSampler(const SamplerDesc& desc) -> Arc<Sampler>;

  auto getDevice() const -> Device* { return device; }
  auto getOwner() const -> Context* { return owner; }
  void setFontManager(FontManager* ftmgr) { font_manager = ftmgr; }
  auto getFontManager() const -> FontManager* { return font_manager; }
  auto getPipelineCache() -> PipelineCache& { return pipeline_cache; }

  // --- Frame machinery ----------------------------------------------------------------------

  void processEvents();
  void uploadDirty(CommandBuffer* command_encoder);
  void resetTransientsBuffers();
  void trimMemory();

  /// Render target (RENDER_TARGET | SHADER_READ) from the pool, at least `size` large (sizes
  /// are bucketed so animated layers reuse textures). Released at resetTransientsBuffers().
  auto acquireTransientTarget(Size size, PixelFormat format) -> Arc<Texture>;
  /// Pooled texture that outlives the frame; the caller releases it with releaseTexture().
  auto acquireRetainedTexture(const TexturePool::Request& request) -> Arc<Texture>;
  void releaseTexture(Arc<Texture> texture);

  /// Frame counter advanced by resetTransientsBuffers(); shared by every Canvas so caches age
  /// correctly even when a Canvas is created per frame.
  auto getFrameIndex() const -> uint64_t { return pool_frame; }
  /// Keeps `resource` alive until the GPU is done with the current frame.
  void deferRelease(Arc<Resource> resource);
  /// `size` bytes of a host-visible TRANSFER_SRC buffer for an upload recorded in the current
  /// frame, at an offset that is a multiple of 512 (what D3D12 places a texture copy at). The
  /// memory returns to the pool by itself; its contents are whatever was left there.
  auto acquireStaging(size_t size) -> BufferView;
  /// A copy of `bytes` in host-visible TRANSFER_SRC memory, at an offset that is a multiple
  /// of 512, for an upload recorded in the current frame. Small pieces share the pages of a
  /// transient buffer; a large one goes through acquireStaging().
  auto stageUpload(std::span<const uint8_t> bytes) -> BufferView;
  /// Uploads the image's pixels in the next uploadDirty().
  void scheduleImageUpload(Arc<Image> image);

  auto getPositiveQuadVertex() const -> BufferView { return positive_quad_verts; }
  auto getPositiveQuadIndex() const -> BufferView { return positive_quad_inds; }
  auto getClipMaskCache() -> ClipMaskCache* { return &mask_cache; }
  /// Lets go of the reduced copies of pictures not drawn for a while, or let go of. `all`:
  /// every one of them (trimMemory).
  void purgeReducedImages(bool all);

  auto getTransientUniformBuffer() -> TransientBuffer& { return uniform_buffer; }
  auto getTransientVertexBuffer() -> TransientBuffer& { return vertex_buffer; }
  auto getTransientIndexBuffer() -> TransientBuffer& { return index_buffer; }

  auto getDummyTexture() const -> const Arc<Texture>& { return dummy_texture; }
  auto getSimpleEdgeMask() const -> const Arc<Texture>& { return simple_edge_mask; }

  auto getProgramFontAlpha() const -> const Arc<Program>& { return font_alpha; }
  auto getProgramSdfColor() const -> const Arc<Program>& { return sdf_color; }
  /// Dual-source variant of the SDF program; null when the device has no dual-source blending.
  auto getProgramSdfColorDual() const -> const Arc<Program>& { return sdf_color_ds; }
  /// Fill with border (sdf_border.*.rgsh); null in a resource bundle made before it.
  auto getProgramSdfBorder() const -> const Arc<Program>& { return sdf_border; }
  auto getProgramSdfTexture() const -> const Arc<Program>& { return sdf_texture; }
  auto getProgramImage() const -> const Arc<Program>& { return image; }
  auto getProgramImagePlain() const -> const Arc<Program>& { return image_plain; }
  auto getProgramShadow() const -> const Arc<Program>& { return shadow; }
  auto getProgramFxBlur() const -> const Arc<Program>& { return fx_blur; }
  auto getProgramFxMorph() const -> const Arc<Program>& { return fx_morph; }
  auto getProgramFxEffect() const -> const Arc<Program>& { return fx_effect; }
  /// Path rasterizer program; null if the embedder's resources do not contain path.*.rgsh.
  auto getProgramPath() const -> const Arc<Program>& { return path; }
  auto getProgramPathDual() const -> const Arc<Program>& { return path_ds; }
  auto getPathStore() -> PathStore& { return path_store; }
};

} // namespace regfx
