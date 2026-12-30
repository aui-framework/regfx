#pragma once

#include <regfx/backend.hpp>

namespace regfx {

/// Returns the size of the resource `res_name` (0: there is none) and, unless `buffer` is null,
/// writes its bytes there.
///
/// A shader NAME.rgsh is asked for as "<backend>/NAME.rgsh" first, the layout of prebuilt/ and of
/// share/regfx/shaders (backend: gl, gles, vulkan, d3d12, metal, webgpu), then as NAME.rgsh.
using ResourceProc = size_t (*)(void* context, std::string_view res_name, uint8_t* buffer);

struct REGFX_API Resources {
  void* context = nullptr;
  ResourceProc proc = nullptr;
};

class FilterProgram;
class FontManager;
class Image;

class TransientBufferPrivate;

/// How many frames the memory of a frame lasts (uniforms, vertices, indices, uploads; what a
/// frame let go of): what was written in a frame is written over in the frame that many
/// Context::resetTransientsBuffers() later. The context counts frames and knows nothing of the
/// GPU, so it is the caller that sees to it that the GPU has run a frame by then; see
/// Context::resetTransientsBuffers().
inline constexpr uint8_t TRANSIENT_FRAME_SLOTS = 3;

class REGFX_API TransientBuffer {
private:
  TransientBufferPrivate* pimpl;

public:
  TransientBuffer(Device* device, BufferUsageFlags usage, size_t alignment = 16);
  ~TransientBuffer();

  TransientBuffer(const TransientBuffer&) = delete;
  auto operator=(const TransientBuffer&) -> TransientBuffer& = delete;

  template<class T>
  auto emplaceUniform(const T& uniform) -> BufferView {
    return emplace(ByteView(reinterpret_cast<const uint8_t*>(&uniform), sizeof(T)), alignof(T));
  }

  /// Copies the bytes into the memory of the frame, at an offset that is a multiple of
  /// `alignment` and of the buffer's own. An empty view when there is no memory for them.
  auto emplace(ByteView buffer, size_t alignment = 0) -> BufferView;

  auto getMinimumUniformAlignment() const -> size_t;

  void reset();

  /// Lets go of every page nothing was written to since the last reset(). Only when the GPU
  /// is done with the frames submitted so far (see Context::trimMemory).
  void trim();
};

class PipelineCachePrivate;

class REGFX_API PipelineCache {
private:
  PipelineCachePrivate* pimpl;

public:
  explicit PipelineCache(Device* device);
  ~PipelineCache();

  PipelineCache(const PipelineCache&) = delete;
  auto operator=(const PipelineCache&) -> PipelineCache& = delete;

  auto getPipeline(const RenderPipelineDesc& desc) -> const Arc<Pipeline>&;
};

class Canvas;

class REGFX_API Drawable : public Resource {
public:
  virtual auto getSize() const -> Point = 0;

  virtual void draw(Canvas& canvas, Point pos, Color current_color) = 0;
};

class ContextPrivate;

/// How Context::createSvg draws a document.
enum class SvgRendering : uint8_t {
  /// lunasvg rasterizes it on the CPU, at each size and colour it is drawn with, into an atlas
  /// the canvas draws from.
  Raster,
  /// The canvas draws its paths on the GPU (drawPath, clipPath, saveLayer for group opacity
  /// and masks), recorded once per colour: sharp at any scale, no raster per size. A document
  /// with what has no path form here - text, images, patterns, reflected or repeated
  /// gradients, a radial gradient with a focal point of its own - is rasterized as with Raster.
  Paths,
};

/// Entry point of the library: owns the shader programs, the texture / pipeline caches and the
/// per-frame transient resources that Canvas draws through.
///
/// Everything regfx needs internally lives on ContextPrivate (src/context_internal.hpp); this
/// class is the embedder-facing surface.
class REGFX_API Context final {
private:
  ContextPrivate* pimpl;

public:
  // NOLINTNEXTLINE(readability-identifier-naming)
  static auto Create(Device* device) -> Context*;

  ~Context();

  Context(const Context&) = delete;
  auto operator=(const Context&) -> Context& = delete;

  /// regfx's own internals. Stable only within one build of the library.
  auto getPrivate() const -> ContextPrivate*;

  auto createRenderProgram(Resources resources, ErrorCallback error_callback, std::string_view vert_name, std::string_view frag_name, std::string_view label) -> Arc<Program>;

  auto createComputeProgram(Resources resources, ErrorCallback error_callback, std::string_view compute_name, std::string_view label) -> Arc<Program>;

  /// The fragment stage `frag_name` of an application filter (ImageFilter::Runtime), written
  /// with include/regfx/shaders/filter.hlsl. Null, and reported, when the resource has no stage
  /// for the device or its bindings are not those of the header; null, and not reported, when
  /// there is no such resource or createObjects did not find fx_runtime.vert.rgsh.
  auto createFilterProgram(Resources resources, ErrorCallback error_callback, std::string_view frag_name) -> Arc<FilterProgram>;

  /// Loads the built-in shader programs and shared resources. Call once, before drawing.
  auto createObjects(Resources resources, ErrorCallback error_callback) -> bool;

  auto createTexture(TextureDesc desc, ByteView pixels) -> Arc<Texture>;

  void uploadTexture(Texture* texture, ByteView pixels);

  void uploadTextureRegion(Texture* texture, uint32_t x, uint32_t y, Size size, ByteView pixels, uint32_t src_pitch = 0, CommandBuffer* cmd = nullptr, Fence* fence = nullptr);

  auto createPicture(Arc<Texture> texture, UV uv = {}) -> Arc<Picture>;

  /// Makes the texture of a raster image now and schedules its upload into the next encoded
  /// frame, as its first draw would. The CPU pixels are dropped once that frame is recorded
  /// (unless ImageOptions::retain_pixels) rather than kept until the image is first drawn,
  /// which for an image made ahead of being shown may be never. False if the device cannot
  /// hold it; nothing to do for an image already uploaded or wrapping a texture.
  auto prepareImage(const Arc<Image>& image) -> bool;

  /// prepareImage, answering with the texture the image is drawn from: made now, and filled by
  /// the next frame encoded with this context. For a texture sampled through a Picture (a
  /// TextureFill) by that frame. Null if the device cannot hold the image.
  auto prepareImageTexture(const Arc<Image>& image) -> Arc<Texture>;

  auto getDevice() const -> Device*;

  void setFontManager(FontManager* ftmgr);

  auto getFontManager() const -> FontManager*;

  /// Draws as getSvgRendering() says.
  auto createSvg(std::string_view svg_document) -> Arc<Drawable>;
  auto createSvg(std::string_view svg_document, SvgRendering rendering) -> Arc<Drawable>;

  /// What createSvg(svg_document) makes from now on. SvgRendering::Paths by default.
  void setSvgRendering(SvgRendering rendering);
  auto getSvgRendering() const -> SvgRendering;

  auto getSampler(FilterMode mode) -> Arc<Sampler>;
  /// Cached sampler for any description (created on first use).
  auto getSampler(const SamplerDesc& desc) -> Arc<Sampler>;

  /// Pipeline cache, for drawing custom geometry alongside a Canvas.
  auto getPipelineCache() const -> PipelineCache&;

  /// Uniform ring buffer of the frame, for drawing custom geometry alongside a Canvas.
  auto getTransientUniformBuffer() -> TransientBuffer&;

  /// Vertex and index memory of the frame, for drawing custom geometry alongside a Canvas.
  /// What is written there stays as it is until the GPU has run the frame it was written
  /// in, unlike a buffer of one's own written again every frame: the frame before may still
  /// be reading that one.
  auto getTransientVertexBuffer() -> TransientBuffer&;
  auto getTransientIndexBuffer() -> TransientBuffer&;

  /// Recycles finished upload command buffers and fences. Call once per frame.
  void processEvents();

  /// Ends the frame: the transient buffers and pooled render targets are recycled.
  ///
  /// The memory the next frame writes is that of the frame TRANSIENT_FRAME_SLOTS calls ago,
  /// whether or not the GPU has run that frame: the caller waits for it first. One swapchain
  /// that waits for its frame before last does so already. Several that draw with one
  /// context do not: each waits for its own frames, and that many frames of the others go by
  /// meanwhile, so they wait here for the frames that wrote the slot that comes round,
  /// whichever of them drew those.
  void resetTransientsBuffers();

  /// Lets go, at once, of everything that is only kept to make the next frame cheaper: pooled
  /// render targets, clip masks, the glyph and drawable atlases, tiled paths, upload and
  /// transient buffers. For a memory warning of the system, or an application that goes to the
  /// background. What the next frame needs is made again as it is drawn (glyphs rasterized,
  /// paths tiled), so that frame is as slow as a first one.
  ///
  /// Call it between frames - after the frame's command buffer was submitted and
  /// resetTransientsBuffers() was called - on the thread that renders. It waits for the GPU
  /// to finish what was submitted, which is what makes it safe to free the memory right away
  /// instead of a few frames later.
  ///
  /// Not let go: pipelines and shader programs (making them again stalls a frame for far
  /// longer than their memory is worth), images and textures the application holds, and the
  /// tiled paths of a Canvas that is still alive with a recording - Canvas::reset() first.
  void trimMemory();

private:
  explicit Context(ContextPrivate* pimpl);
};

} // namespace regfx
