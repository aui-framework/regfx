#pragma once

#include <string>
#include <span>
#include <vector>
#include <optional>
#include <regfx/core.hpp>

namespace regfx {

enum class PixelFormat : uint8_t {
  Unknown = 0,

  Stencil8,

  // 8 bpp
  R8Unorm,

  // 16 bpp
  R16Unorm,
  R8G8Unorm,

  // 32 bpp
  R16G16Unorm,
  R16G16Uint,
  R8G8B8A8Unorm,
  R8G8B8A8UnormSrgb,
  B8G8R8A8Unorm,
  B8G8R8A8UnormSrgb,
  R10G10B10A2Unorm,
  B10G10R10A2Unorm,

  // 64 bpp
  R16G16B16A16Unorm,
  R16G16B16A16Uint,
  R16G16B16A16Float,

  // 128 bpp
  R32G32B32A32Float,
};

enum class FilterMode : uint8_t {
  Nearest,
  Linear,
};

enum class WrapMode : uint8_t {
  Repeat,
  MirrorRepeat,
  ClampToEdge,
};

enum class MipmapMode : uint8_t {
  None,
  Nearest,
  Linear,
};

enum class StorageMode : uint8_t {
  HostVisible,
  DevicePrivate,
  DeviceTransient,
};

enum BufferUsageFlags : uint32_t {
  RG_BUFFER_USAGE_NONE = 0,
  RG_BUFFER_USAGE_TRANSFER_SRC = 1 << 0,
  RG_BUFFER_USAGE_TRANSFER_DST = 1 << 1,
  RG_BUFFER_USAGE_VERTEX = 1 << 2,
  RG_BUFFER_USAGE_INDEX = 1 << 3,
  RG_BUFFER_USAGE_UNIFORM = 1 << 4,
  RG_BUFFER_USAGE_STORAGE = 1 << 5,
};

struct REGFX_API BufferDesc {
  size_t size = 0;
  uint32_t usage = RG_BUFFER_USAGE_NONE;
  StorageMode mode = StorageMode::HostVisible;
  std::string label;
};

enum TextureUsageFlags : uint32_t {
  RG_TEXTURE_USAGE_NONE = 0,
  RG_TEXTURE_USAGE_SHADER_READ = 1 << 0,
  RG_TEXTURE_USAGE_RENDER_TARGET = 1 << 1,
  RG_TEXTURE_USAGE_STORAGE = 1 << 2,
};

struct REGFX_API TextureDesc {
  Size size;
  PixelFormat pixel_format = PixelFormat::Unknown;
  uint32_t mip_levels = 1;
  uint32_t usage = RG_TEXTURE_USAGE_SHADER_READ;
  std::optional<Color> optimized_clear_color = {};
  std::string label;
};

struct REGFX_API SamplerDesc {
  FilterMode min_filter = FilterMode::Linear;
  FilterMode mag_filter = FilterMode::Linear;
  MipmapMode mipmap_mode = MipmapMode::None;
  WrapMode wrap_s = WrapMode::ClampToEdge;
  WrapMode wrap_t = WrapMode::ClampToEdge;
  WrapMode wrap_r = WrapMode::ClampToEdge;
  float min_lod = 0.0f;
  float max_lod = 1000.0f;
  std::string label;
};

using ErrorCallbackProc = void (*)(void* context, std::string_view str);

struct REGFX_API ErrorCallback {
  void* context = nullptr;
  ErrorCallbackProc proc = nullptr;
};

enum class Ownership : uint8_t {
  Borrowed, // You should ensure that lifetime of resource longer that lifetime of wrapped texture
  Transfer,
};

enum class BackendType : uint8_t {
  OpenGL,
  OpenGLES,
  DirectX12,
  Metal,
  Vulkan,
  WebGPU,
  Custom = 100,
};

enum class VertexFormat : uint8_t {
  Float,
  Float2,
  Float3,
  Float4,
  Int,
  Int2,
  Int3,
  Int4,
  UInt,
  UInt2,
  UInt3,
  UInt4,
};

// OpenGL and other GAPI has differences in instancing, so we created unified system
enum class VertexBinding : uint8_t {
  Geometry,
  Instance,
};

struct REGFX_API VertexAttribute {
  uint32_t location;
  VertexFormat format;
  uint32_t offset;
  bool normalized;
  VertexBinding binding;

  constexpr VertexAttribute()
      : location(0), format(VertexFormat::Float), offset(0), normalized(false), binding(VertexBinding::Geometry) {}

  constexpr VertexAttribute(uint32_t l, VertexFormat f, size_t off, bool norm = false, VertexBinding binding = VertexBinding::Geometry)
      : location(l), format(f), offset(off), normalized(norm), binding(binding) {}
};

enum class BindingType : uint8_t {
  CombinedImageSampler,
  UniformBuffer,
  StorageBuffer,
};

enum class ShaderVisibility : uint8_t {
  ALL = 0,
  VERTEX = 1,
  FRAGMENT = 2,
  COMPUTE = 3,
};

struct REGFX_API Binding {
  uint8_t binding;
  BindingType type;
  ShaderVisibility visibility;
  uint32_t size = 0;
  std::string_view name;
};

struct REGFX_API ShaderLayout {
  uint32_t geometry_stride = 0;
  uint32_t instance_stride = 0;
  std::span<const VertexAttribute> attributes;
  std::span<const Binding> bindings;
};

// Top-left origin on every backend (the edge where clip-space y = +1 lands).
struct REGFX_API Viewport {
  uint16_t x = 0;
  uint16_t y = 0;
  uint16_t width = 0;
  uint16_t height = 0;
};

struct REGFX_API Scissor {
  uint16_t x = 0;
  uint16_t y = 0;
  uint16_t width = 0;
  uint16_t height = 0;
};

struct REGFX_API Range {
  size_t offset = 0;
  size_t length = 0;

  constexpr void join(const Range& other) {
    if (length == 0) {
      offset = other.offset;
      length = other.length;
      return;
    }
    if (other.length == 0) {
      return;
    }
    size_t end = offset + length;
    size_t other_end = other.offset + other.length;
    offset = (offset < other.offset) ? offset : other.offset;
    length = ((end > other_end) ? end : other_end) - offset;
  }
};

enum class IndexType : uint8_t {
  None,
  UInt16,
  UInt32,
};

enum class PrimitiveMode : uint8_t {
  Triangle,
  TriangleStrip,
};

enum class BlendFactor : uint8_t {
  Zero,
  One,
  SrcColor,
  OneMinusSrcColor,
  DstColor,
  OneMinusDstColor,
  SrcAlpha,
  OneMinusSrcAlpha,
  DstAlpha,
  OneMinusDstAlpha,
  ConstantColor,
  OneMinusConstantColor,
  ConstantAlpha,
  OneMinusConstantAlpha,
  SrcAlphaSaturate,
  // Second fragment output (dual-source blending), see DeviceFeatures::dual_source_blending.
  // The *Color factors are only valid for the color channels, the *Alpha ones only for alpha.
  Src1Color,
  OneMinusSrc1Color,
  Src1Alpha,
  OneMinusSrc1Alpha,
};

enum class BlendOp : uint8_t {
  Add,
  Subtract,
  ReverseSubtract,
  Min,
  Max,
};

enum class CompareFunc : uint8_t {
  Never,
  Less,
  Equal,
  LessEqual,
  Greater,
  NotEqual,
  GreaterEqual,
  Always,
};

enum class StencilOp : uint8_t {
  Keep,
  Zero,
  Replace,
  IncrementClamp,
  DecrementClamp,
  Invert,
  IncrementWrap,
  DecrementWrap,
};

struct REGFX_API StencilFaceDesc {
  CompareFunc compare_func = CompareFunc::Always;
  StencilOp stencil_fail_op = StencilOp::Keep;
  StencilOp depth_fail_op = StencilOp::Keep;
  StencilOp pass_op = StencilOp::Keep;
  uint8_t read_mask = 0xFF;
  uint8_t write_mask = 0xFF;

  constexpr auto operator==(const StencilFaceDesc& other) const -> bool {
    return compare_func == other.compare_func &&
           stencil_fail_op == other.stencil_fail_op &&
           depth_fail_op == other.depth_fail_op &&
           pass_op == other.pass_op &&
           read_mask == other.read_mask &&
           write_mask == other.write_mask;
  }
};

struct REGFX_API StencilAttachmentDesc {
  PixelFormat pixel_format = PixelFormat::Unknown;
  bool enabled = false;
  StencilFaceDesc front = {};
  StencilFaceDesc back = {};

  constexpr auto operator==(const StencilAttachmentDesc& other) const -> bool {
    return pixel_format == other.pixel_format &&
           enabled == other.enabled &&
           front == other.front &&
           back == other.back;
  }
};

struct REGFX_API ColorAttachmentDesc {
  PixelFormat pixel_format = PixelFormat::Unknown;

  bool blending_enabled = false;

  BlendFactor src_color_blend_factor = BlendFactor::SrcAlpha;
  BlendOp color_blend_op = BlendOp::Add;
  BlendFactor dst_color_blend_factor = BlendFactor::OneMinusSrcAlpha;

  BlendFactor src_alpha_blend_factor = BlendFactor::SrcAlpha;
  BlendOp alpha_blend_op = BlendOp::Add;
  BlendFactor dst_alpha_blend_factor = BlendFactor::OneMinusSrcAlpha;

  /// False: the pipeline leaves the attachment as it is, whatever the fragment stage writes
  /// (or does not write) to it.
  bool write_enabled = true;

  constexpr auto operator==(const ColorAttachmentDesc& other) const -> bool {
    return pixel_format == other.pixel_format
        && write_enabled == other.write_enabled
        && blending_enabled == other.blending_enabled
        && src_color_blend_factor == other.src_color_blend_factor
        && color_blend_op == other.color_blend_op
        && dst_color_blend_factor == other.dst_color_blend_factor
        && src_alpha_blend_factor == other.src_alpha_blend_factor
        && alpha_blend_op == other.alpha_blend_op
        && dst_alpha_blend_factor == other.dst_alpha_blend_factor;
  }
};

/// Optional capabilities of a device. Everything regfx needs works without them.
struct REGFX_API DeviceFeatures {
  /// A fragment shader may write a second color that blend factors can reference (SRC1).
  /// Lets the coverage-sensitive Porter-Duff modes be drawn in one pass instead of through
  /// two offscreen layers (see regfx::isCoverageUnsafeBlendMode).
  bool dual_source_blending = false;
  /// BlitPassEncoder::copyTextureToTextureLevel works. With it the mips of an image are made
  /// on the GPU instead of on the CPU before the upload.
  bool texture_level_copy = false;
  /// A render pass may have a second color attachment (RenderPassDesc::color_attachment1).
  bool second_color_attachment = false;
  /// The second color attachment is blended as the first is (OpenGL: one blend state for all
  /// of them): a pipeline that writes to it has to blend both alike, or not write to it. A
  /// pipeline that does not write to it may blend the first as it likes.
  bool second_color_attachment_shared_blend = false;
  /// Device::readTexture works: the pixels of a texture can be copied back to the CPU. A
  /// device wrapped around an RHI that offers no such copy leaves it off, and readTexture
  /// then refuses (returns false) without touching anything.
  bool texture_readback = false;
};

/// What Device::readTexture hands back: level 0 of the texture, rows top to bottom, packed
/// tightly (`row_bytes` == width * bytes per pixel of `pixel_format`), in the texture's own
/// format. Nothing is converted: a B8G8R8A8 texture comes back as BGRA bytes.
struct REGFX_API TextureReadback {
  Size size;
  PixelFormat pixel_format = PixelFormat::Unknown;
  size_t row_bytes = 0;
  std::vector<uint8_t> pixels;
};

struct REGFX_API MemoryInfo {
  size_t min_uniform_alignment;
  size_t row_alignment;
};

class REGFX_API Texture : public Resource {
public:
  virtual auto getDesc() const -> const TextureDesc& = 0;
};

class REGFX_API Sampler : public Resource {
public:
  virtual auto getDesc() const -> const SamplerDesc& = 0;
};

using ByteView = std::span<const uint8_t>;

class REGFX_API Buffer : public Resource {
public:
  /// Writes `data` at `offset` of a host-visible buffer.
  virtual void copyHostBuffer(size_t offset, ByteView data) = 0;

  /// The buffer's memory, if it stays mapped for the buffer's whole life (a host-visible
  /// buffer on backends that support it), else null. Writing through it is equivalent to
  /// copyHostBuffer and, unlike it, may be done from several threads at once.
  virtual auto getMappedData() -> uint8_t* { return nullptr; }
};

struct REGFX_API BufferView {
  Arc<Buffer> buffer;
  Range range;

  explicit operator bool() const noexcept {
    return buffer && range.length > 0;
  }
};

struct REGFX_API RenderProgramDesc {
  ByteView vertex_code;
  ByteView fragment_code;
  std::string_view vertex_entrypoint;
  std::string_view fragment_entrypoint;
  ShaderLayout layout;
  std::string_view label;
};

struct REGFX_API ComputeProgramDesc {
  ByteView compute_code;
  std::string_view compute_entrypoint;
  ShaderLayout layout;
  std::string_view label;
  uint32_t local_size[3] = {0, 0, 0};
};

class REGFX_API Program : public Resource {
public:
};

struct REGFX_API RenderPipelineDesc {
  Arc<Program> program;
  ColorAttachmentDesc color_desc = {};
  /// The second color attachment, for a pass that has one (RenderPassDesc::color_attachment1);
  /// PixelFormat::Unknown for a pass that has not. It takes the fragment stage's second
  /// output (SV_Target1). A pipeline is only used in passes with the attachments it declares.
  /// Dual-source blending (BlendFactor::Src1*) has only one attachment.
  ColorAttachmentDesc color_desc1 = {.pixel_format = PixelFormat::Unknown, .write_enabled = false};
  StencilAttachmentDesc stencil_desc = {};
  PrimitiveMode primitive_mode = PrimitiveMode::Triangle;
};

struct REGFX_API ComputePipelineDesc {
  Arc<Program> program;
};

class REGFX_API Pipeline : public Resource {
public:
};

enum class LoadOp : uint8_t {
  DontCare = 0,
  Load = 1,
  Clear = 2,
};

struct REGFX_API RenderPassColorAttachment {
  Arc<Texture> texture;
  LoadOp load_op = LoadOp::DontCare;
  Color clear_color = {};
};

struct REGFX_API RenderPassStencilAttachment {
  Arc<Texture> texture;
  LoadOp load_op = LoadOp::DontCare;
  uint8_t clear_stencil = 0;
};

struct REGFX_API RenderPassDesc {
  RenderPassColorAttachment color_attachment = {};
  /// Optional second color target, as large as the first, with load and clear of its own.
  RenderPassColorAttachment color_attachment1 = {};
  RenderPassStencilAttachment stencil_attachment = {};
  /// The part of the target the pass draws in, in the coordinates of
  /// RenderPassEncoder::setScissor; empty (the default) is the whole target. A promise, not a
  /// clip: nothing may be drawn outside it. With it a tile-based GPU loads and stores only the
  /// tiles under the area instead of every tile of the target, which is what makes a small
  /// update of a large surface cheap.
  ///
  /// Texels outside the area keep what they held if the attachments are loaded
  /// (LoadOp::Load). With any other load op what they hold after the pass is unspecified: a
  /// backend may widen the area (to its tile grid, or to the whole target if it has no such
  /// notion - only Vulkan has one).
  Scissor render_area = {};
};

class RenderPassEncoder;

class BlitPassEncoder;

class ComputePassEncoder;

class REGFX_API CommandBuffer : public Resource {
public:
  virtual void begin() = 0;

  virtual void end() = 0;

  virtual void reset() = 0;

  virtual auto beginRenderPass(RenderPassDesc desc) -> RenderPassEncoder* = 0;

  virtual void endRenderPass(RenderPassEncoder* render_pass) = 0;

  virtual auto beginBlitPass() -> BlitPassEncoder* = 0;

  virtual void endBlitPass(BlitPassEncoder* blit_pass) = 0;

  virtual auto beginComputePass() -> ComputePassEncoder* = 0;

  virtual void endComputePass(ComputePassEncoder* compute_pass) = 0;
};

class REGFX_API RenderPassEncoder {
protected:
  RenderPassEncoder() = default;
  virtual ~RenderPassEncoder() = default;

public:
  virtual void setPipeline(const Arc<Pipeline>& pipeline) = 0;

  virtual void setViewport(Viewport viewport) = 0;

  virtual void setScissor(Scissor scissor) = 0;

  virtual void setElementCount(uint32_t count) = 0;

  virtual void setInstanceCount(uint32_t count) = 0;

  virtual void setIndexType(IndexType type) = 0;

  virtual void setVertexBuffer(BufferView buffer_view) = 0;

  virtual void setIndexBuffer(BufferView buffer_view) = 0;

  virtual void setInstanceBuffer(BufferView buffer_view) = 0;

  virtual void bindTexture(uint8_t binding, const Arc<Texture>& texture) = 0;

  virtual void bindSampler(uint8_t binding, const Arc<Sampler>& sampler) = 0;

  virtual void bindUniform(uint8_t binding, BufferView buffer_view) = 0;

  virtual void setStencilReference(uint32_t reference) = 0;

  virtual void draw() = 0;
};

class REGFX_API BlitPassEncoder {
protected:
  BlitPassEncoder() = default;
  virtual ~BlitPassEncoder() = default;

public:
  virtual void generateMipmap(const Arc<Texture>& texture) = 0;

  virtual void copyBufferToTexture(BufferView src, const Arc<Texture>& dst, uint32_t dst_x, uint32_t dst_y, Size size) = 0;

  /// Uploads a whole mip level (`size` is the level size, rows tightly packed except for the
  /// backend row alignment that Context::uploadTextureRegion also applies).
  virtual void copyBufferToTextureLevel(BufferView src, const Arc<Texture>& dst, uint32_t mip_level, Size size) = 0;

  virtual void copyTexture(const Arc<Texture>& src, const Arc<Texture>& dst) = 0;

  /// Copies the `size` texels at (src_x, src_y) of level 0 of `src` over the whole of level
  /// `dst_level` of `dst` (`size` is that level's size; the formats are the same). Only on
  /// devices that report DeviceFeatures::texture_level_copy.
  virtual void copyTextureToTextureLevel(const Arc<Texture>& src, uint32_t src_x, uint32_t src_y, const Arc<Texture>& dst,
                                         uint32_t dst_level, Size size) {
    (void) src;
    (void) src_x;
    (void) src_y;
    (void) dst;
    (void) dst_level;
    (void) size;
  }
};

class REGFX_API ComputePassEncoder {
protected:
  ComputePassEncoder() = default;
  virtual ~ComputePassEncoder() = default;

public:
  virtual void setPipeline(Pipeline* pipeline) = 0;

  virtual void bindTexture(uint8_t binding, const Arc<Texture>& texture) = 0;

  virtual void bindSampler(uint8_t binding, const Arc<Sampler>& sampler) = 0;

  virtual void bindUniform(uint8_t binding, BufferView buffer_view) = 0;

  virtual void bindStorage(uint8_t binding, BufferView buffer_view) = 0;

  virtual void dispatch(uint32_t groups_x, uint32_t groups_y = 1, uint32_t groups_z = 1) = 0;
};

class REGFX_API Fence : public Resource {
public:
  virtual void wait(uint64_t timeout_ns = UINT64_MAX) = 0;

  virtual void reset() = 0;

  virtual auto isSignaled() -> bool = 0;

  /// Whether wait() would block now: the fence was submitted and the GPU has not reached it.
  /// Unlike !isSignaled(), a fence never submitted, or reset since, is not pending. Never
  /// blocks. A backend that cannot tell without the thread its context is current on says no.
  virtual auto isPending() -> bool {
    return false;
  }
};

class REGFX_API Queue {
protected:
  Queue() = default;
  virtual ~Queue() = default;

public:
  virtual void submit(CommandBuffer* command_encoder, Fence* fence = nullptr) = 0;

  virtual void waitIdle() = 0;
};

class REGFX_API Device {
public:
  virtual ~Device() = default;

  virtual auto getBackendType() -> BackendType = 0;

  virtual auto getDeviceName() -> std::string = 0;

  virtual auto getMemoryInfo() -> MemoryInfo = 0;

  virtual auto getFeatures() -> DeviceFeatures { return {}; }

  /// The GPU went away: its driver crashed or was replaced, the adapter was removed. It is
  /// told to the error callback once, when it is first noticed. From then on nothing is
  /// drawn: objects are not made (the create functions return null), what is submitted is
  /// dropped, and fences count as signaled so that nobody waits for work that will not run.
  /// The device, and everything made with it, has to be made anew.
  virtual auto isLost() -> bool { return false; }

  virtual auto getGraphicsQueue() -> Queue* = 0;

  virtual auto getComputeQueue() -> Queue* { return nullptr; }

  virtual auto createRenderProgram(RenderProgramDesc desc, ErrorCallback error_callback) -> Arc<Program> = 0;

  virtual auto createComputeProgram(ComputeProgramDesc desc, ErrorCallback error_callback) -> Arc<Program> = 0;

  virtual auto createRenderPipeline(RenderPipelineDesc desc) -> Arc<Pipeline> = 0;

  virtual auto createComputePipeline(ComputePipelineDesc desc) -> Arc<Pipeline> = 0;

  virtual auto createTexture(TextureDesc desc) -> Arc<Texture> = 0;

  virtual auto createSampler(SamplerDesc desc) -> Arc<Sampler> = 0;

  virtual auto createBuffer(BufferDesc desc) -> Arc<Buffer> = 0;

  virtual auto createFence() -> Arc<Fence> = 0;

  virtual auto createCommandBuffer() -> Arc<CommandBuffer> = 0;

  virtual void waitForAllFences(std::span<Fence*> fences, uint64_t timeout_ns) = 0;

  /// Copies level 0 of `texture` back to the CPU and waits for the copy, so it is slow and
  /// meant for tests, screenshots and tools rather than for a frame. Work submitted to the
  /// graphics queue before the call is finished first (the copy goes on that queue).
  ///
  /// Optional: a backend that cannot read a texture back -- a custom RHI without such a copy,
  /// a format it does not know how to lay out -- returns false and, when given, says why in
  /// `error`. DeviceFeatures::texture_readback tells beforehand whether it is supported at all.
  /// The texture may need RG_TEXTURE_USAGE_RENDER_TARGET or SHADER_READ; a stencil texture is
  /// refused.
  virtual auto readTexture(const Arc<Texture>& texture, TextureReadback* out, std::string* error = nullptr) -> bool {
    (void) texture;
    (void) out;
    if (error) *error = "this device does not support reading textures back";
    return false;
  }
};

} // namespace regfx
