#if defined(REGFX_GPU_METAL)

#if defined(REGFX_DYNAMIC)
#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>
#endif

#include <regfx/backend_metal.hpp>
#include <util.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>

namespace regfx {

static auto toMTLPixelFormat(PixelFormat pf) -> MTL::PixelFormat {
  switch (pf) {
    case PixelFormat::Stencil8: return MTL::PixelFormatStencil8;
    case PixelFormat::R8Unorm: return MTL::PixelFormatR8Unorm;
    case PixelFormat::R16Unorm: return MTL::PixelFormatR16Unorm;
    case PixelFormat::R8G8Unorm: return MTL::PixelFormatRG8Unorm;
    case PixelFormat::R16G16Unorm: return MTL::PixelFormatRG16Unorm;
    case PixelFormat::R16G16Uint: return MTL::PixelFormatRG16Uint;
    case PixelFormat::R8G8B8A8Unorm: return MTL::PixelFormatRGBA8Unorm;
    case PixelFormat::R8G8B8A8UnormSrgb: return MTL::PixelFormatRGBA8Unorm_sRGB;
    case PixelFormat::B8G8R8A8Unorm: return MTL::PixelFormatBGRA8Unorm;
    case PixelFormat::B8G8R8A8UnormSrgb: return MTL::PixelFormatBGRA8Unorm_sRGB;
    case PixelFormat::R10G10B10A2Unorm: return MTL::PixelFormatRGB10A2Unorm;
    case PixelFormat::B10G10R10A2Unorm: return MTL::PixelFormatBGR10A2Unorm;
    case PixelFormat::R16G16B16A16Unorm: return MTL::PixelFormatRGBA16Unorm;
    case PixelFormat::R16G16B16A16Uint: return MTL::PixelFormatRGBA16Uint;
    case PixelFormat::R16G16B16A16Float: return MTL::PixelFormatRGBA16Float;
    case PixelFormat::R32G32B32A32Float: return MTL::PixelFormatRGBA32Float;
    default: return MTL::PixelFormatInvalid;
  }
}

static auto fromMTLPixelFormat(MTL::PixelFormat pf) -> PixelFormat {
  switch (pf) {
    case MTL::PixelFormatStencil8: return PixelFormat::Stencil8;
    case MTL::PixelFormatR8Unorm: return PixelFormat::R8Unorm;
    case MTL::PixelFormatR16Unorm: return PixelFormat::R16Unorm;
    case MTL::PixelFormatRG8Unorm: return PixelFormat::R8G8Unorm;
    case MTL::PixelFormatRG16Unorm: return PixelFormat::R16G16Unorm;
    case MTL::PixelFormatRGBA8Unorm: return PixelFormat::R8G8B8A8Unorm;
    case MTL::PixelFormatRGBA8Unorm_sRGB: return PixelFormat::R8G8B8A8UnormSrgb;
    case MTL::PixelFormatBGRA8Unorm: return PixelFormat::B8G8R8A8Unorm;
    case MTL::PixelFormatBGRA8Unorm_sRGB: return PixelFormat::B8G8R8A8UnormSrgb;
    case MTL::PixelFormatRGB10A2Unorm: return PixelFormat::R10G10B10A2Unorm;
    case MTL::PixelFormatBGR10A2Unorm: return PixelFormat::B10G10R10A2Unorm;
    case MTL::PixelFormatRGBA16Unorm: return PixelFormat::R16G16B16A16Unorm;
    case MTL::PixelFormatRGBA16Float: return PixelFormat::R16G16B16A16Float;
    case MTL::PixelFormatRGBA16Uint: return PixelFormat::R16G16B16A16Uint;
    case MTL::PixelFormatRGBA32Float: return PixelFormat::R32G32B32A32Float;
    case MTL::PixelFormatRG16Uint: return PixelFormat::R16G16Uint;
    default: return PixelFormat::Unknown;
  }
}

static auto toMTLVertexFormat(VertexFormat format) -> MTL::VertexFormat {
  switch (format) {
    case VertexFormat::Float: return MTL::VertexFormatFloat;
    case VertexFormat::Float2: return MTL::VertexFormatFloat2;
    case VertexFormat::Float3: return MTL::VertexFormatFloat3;
    case VertexFormat::Float4: return MTL::VertexFormatFloat4;
    case VertexFormat::Int: return MTL::VertexFormatInt;
    case VertexFormat::Int2: return MTL::VertexFormatInt2;
    case VertexFormat::Int3: return MTL::VertexFormatInt3;
    case VertexFormat::Int4: return MTL::VertexFormatInt4;
    case VertexFormat::UInt: return MTL::VertexFormatUInt;
    case VertexFormat::UInt2: return MTL::VertexFormatUInt2;
    case VertexFormat::UInt3: return MTL::VertexFormatUInt3;
    case VertexFormat::UInt4: return MTL::VertexFormatUInt4;
    default: return MTL::VertexFormatInvalid;
  }
}

static auto toMTLPrimitive(PrimitiveMode mode) -> MTL::PrimitiveType {
  return mode == PrimitiveMode::TriangleStrip ? MTL::PrimitiveTypeTriangleStrip : MTL::PrimitiveTypeTriangle;
}

static auto toMTLIndexType(IndexType type) -> MTL::IndexType {
  return type == IndexType::UInt32 ? MTL::IndexTypeUInt32 : MTL::IndexTypeUInt16;
}

static auto toMTLBlendFactor(BlendFactor factor) -> MTL::BlendFactor {
  switch (factor) {
    case BlendFactor::Zero: return MTL::BlendFactorZero;
    case BlendFactor::One: return MTL::BlendFactorOne;
    case BlendFactor::SrcColor: return MTL::BlendFactorSourceColor;
    case BlendFactor::OneMinusSrcColor: return MTL::BlendFactorOneMinusSourceColor;
    case BlendFactor::DstColor: return MTL::BlendFactorDestinationColor;
    case BlendFactor::OneMinusDstColor: return MTL::BlendFactorOneMinusDestinationColor;
    case BlendFactor::SrcAlpha: return MTL::BlendFactorSourceAlpha;
    case BlendFactor::OneMinusSrcAlpha: return MTL::BlendFactorOneMinusSourceAlpha;
    case BlendFactor::DstAlpha: return MTL::BlendFactorDestinationAlpha;
    case BlendFactor::OneMinusDstAlpha: return MTL::BlendFactorOneMinusDestinationAlpha;
    case BlendFactor::ConstantColor: return MTL::BlendFactorBlendColor;
    case BlendFactor::OneMinusConstantColor: return MTL::BlendFactorOneMinusBlendColor;
    case BlendFactor::ConstantAlpha: return MTL::BlendFactorBlendAlpha;
    case BlendFactor::OneMinusConstantAlpha: return MTL::BlendFactorOneMinusBlendAlpha;
    case BlendFactor::SrcAlphaSaturate: return MTL::BlendFactorSourceAlphaSaturated;
    case BlendFactor::Src1Color: return MTL::BlendFactorSource1Color;
    case BlendFactor::OneMinusSrc1Color: return MTL::BlendFactorOneMinusSource1Color;
    case BlendFactor::Src1Alpha: return MTL::BlendFactorSource1Alpha;
    case BlendFactor::OneMinusSrc1Alpha: return MTL::BlendFactorOneMinusSource1Alpha;
    default: return MTL::BlendFactorOne;
  }
}

static auto toMTLBlendOp(BlendOp op) -> MTL::BlendOperation {
  switch (op) {
    case BlendOp::Add: return MTL::BlendOperationAdd;
    case BlendOp::Subtract: return MTL::BlendOperationSubtract;
    case BlendOp::ReverseSubtract: return MTL::BlendOperationReverseSubtract;
    case BlendOp::Min: return MTL::BlendOperationMin;
    case BlendOp::Max: return MTL::BlendOperationMax;
    default: return MTL::BlendOperationAdd;
  }
}

static auto toMTLCompareFunc(CompareFunc func) -> MTL::CompareFunction {
  switch (func) {
    case CompareFunc::Never: return MTL::CompareFunctionNever;
    case CompareFunc::Less: return MTL::CompareFunctionLess;
    case CompareFunc::Equal: return MTL::CompareFunctionEqual;
    case CompareFunc::LessEqual: return MTL::CompareFunctionLessEqual;
    case CompareFunc::Greater: return MTL::CompareFunctionGreater;
    case CompareFunc::NotEqual: return MTL::CompareFunctionNotEqual;
    case CompareFunc::GreaterEqual: return MTL::CompareFunctionGreaterEqual;
    case CompareFunc::Always: return MTL::CompareFunctionAlways;
  }
  return MTL::CompareFunctionAlways;
}

static auto toMTLStencilOp(StencilOp op) -> MTL::StencilOperation {
  switch (op) {
    case StencilOp::Keep: return MTL::StencilOperationKeep;
    case StencilOp::Zero: return MTL::StencilOperationZero;
    case StencilOp::Replace: return MTL::StencilOperationReplace;
    case StencilOp::IncrementClamp: return MTL::StencilOperationIncrementClamp;
    case StencilOp::DecrementClamp: return MTL::StencilOperationDecrementClamp;
    case StencilOp::Invert: return MTL::StencilOperationInvert;
    case StencilOp::IncrementWrap: return MTL::StencilOperationIncrementWrap;
    case StencilOp::DecrementWrap: return MTL::StencilOperationDecrementWrap;
  }
  return MTL::StencilOperationKeep;
}

static void applyMTLStencilFaceDesc(MTL::StencilDescriptor* dst, const StencilFaceDesc& src) {
  dst->setStencilCompareFunction(toMTLCompareFunc(src.compare_func));
  dst->setStencilFailureOperation(toMTLStencilOp(src.stencil_fail_op));
  dst->setDepthFailureOperation(toMTLStencilOp(src.depth_fail_op));
  dst->setDepthStencilPassOperation(toMTLStencilOp(src.pass_op));
  dst->setReadMask(src.read_mask);
  dst->setWriteMask(src.write_mask);
}

static auto toMTLSamplerMinMag(FilterMode mode) -> MTL::SamplerMinMagFilter {
  return mode == FilterMode::Nearest ? MTL::SamplerMinMagFilterNearest : MTL::SamplerMinMagFilterLinear;
}

static auto toMTLSamplerMip(MipmapMode mode) -> MTL::SamplerMipFilter {
  switch (mode) {
    case MipmapMode::Nearest: return MTL::SamplerMipFilterNearest;
    case MipmapMode::Linear: return MTL::SamplerMipFilterLinear;
    default: return MTL::SamplerMipFilterNotMipmapped;
  }
}

static auto toMTLSamplerAddressMode(WrapMode mode) -> MTL::SamplerAddressMode {
  switch (mode) {
    case WrapMode::Repeat: return MTL::SamplerAddressModeRepeat;
    case WrapMode::MirrorRepeat: return MTL::SamplerAddressModeMirrorRepeat;
    case WrapMode::ClampToEdge: return MTL::SamplerAddressModeClampToEdge;
    default: return MTL::SamplerAddressModeClampToEdge;
  }
}

class MetalDevicePrivate;

constexpr uint32_t RG_MAX_BINDINGS = 32;
// The vertex stage has 31 buffer slots, shared by its uniform buffers and the buffers of the
// vertex descriptor. Uniforms sit at their binding, so the vertex data takes the last slots.
constexpr uint32_t METAL_BUFFER_SLOTS = 31;
constexpr uint32_t METAL_GEOMETRY_BUFFER_INDEX = 29;
constexpr uint32_t METAL_INSTANCE_BUFFER_INDEX = 30;

// Stages of a render program that use a binding.
constexpr uint8_t METAL_STAGE_VERTEX = 1 << 0;
constexpr uint8_t METAL_STAGE_FRAGMENT = 1 << 1;

static auto toMetalStages(ShaderVisibility visibility) -> uint8_t {
  switch (visibility) {
    case ShaderVisibility::VERTEX: return METAL_STAGE_VERTEX;
    case ShaderVisibility::FRAGMENT: return METAL_STAGE_FRAGMENT;
    case ShaderVisibility::ALL: return METAL_STAGE_VERTEX | METAL_STAGE_FRAGMENT;
    default: return 0;
  }
}

/// Metal hands out autoreleased objects (command buffers, encoders, errors, strings). Nothing
/// says the calling thread has a pool, and without one they would never be freed, so whatever
/// makes them does it inside one of these and retains what it keeps.
class MetalAutoreleasePool {
  NS::AutoreleasePool* pool;

public:
  MetalAutoreleasePool() : pool(NS::AutoreleasePool::alloc()->init()) {}
  ~MetalAutoreleasePool() { pool->release(); }
  MetalAutoreleasePool(const MetalAutoreleasePool&) = delete;
  auto operator=(const MetalAutoreleasePool&) -> MetalAutoreleasePool& = delete;
};

/// An autoreleased string: only inside a MetalAutoreleasePool.
static auto toNSString(std::string_view text) -> NS::String* {
  const std::string terminated(text);
  return NS::String::string(terminated.c_str(), NS::UTF8StringEncoding);
}

/// The debug name of an object in Xcode and Instruments. Inside a MetalAutoreleasePool.
template<class T>
static void setMTLLabel(T* object, std::string_view label) {
  if (!object || label.empty()) return;
  object->setLabel(toNSString(label));
}

static auto describeNSError(NS::Error* error) -> std::string {
  if (!error || !error->localizedDescription()) return "unknown error";
  return error->localizedDescription()->utf8String();
}

/// Ends an encoder that the command buffer retained when it made it.
template<class T>
static void endMTLEncoder(T*& encoder) {
  if (!encoder) return;
  encoder->endEncoding();
  encoder->release();
  encoder = nullptr;
}

class MetalTexture : public Texture {
public:
  TextureDesc desc;
  MTL::Texture* texture = nullptr;
  MTL::SamplerState* default_sampler = nullptr;
  bool borrowed = false;

  ~MetalTexture() override {
    if (default_sampler) {
      default_sampler->release();
    }
    if (texture) {
      texture->release();
    }
  }

  auto getDesc() const -> const TextureDesc& final { return desc; }
};

class MetalSampler : public Sampler {
public:
  SamplerDesc desc;
  MTL::SamplerState* sampler = nullptr;

  ~MetalSampler() override {
    if (sampler) {
      sampler->release();
    }
  }

  auto getDesc() const -> const SamplerDesc& final { return desc; }
};

class MetalBuffer : public Buffer {
public:
  MTL::Buffer* buffer = nullptr;
  size_t size = 0;

  ~MetalBuffer() override {
    if (buffer) {
      buffer->release();
    }
  }

  void copyHostBuffer(size_t offset, ByteView bytes) final {
    const uint8_t* data = bytes.data();
    const size_t len = bytes.size();
    RG_CHECK(buffer);
    RG_CHECK(data);
    RG_CHECK(len > 0);
    RG_CHECK(offset <= size && len <= size - offset);
    // A range past the end is a write past the buffer: refused in release builds too.
    if (!buffer || !data || len == 0 || offset > size || len > size - offset) return;
    std::memcpy(static_cast<uint8_t*>(buffer->contents()) + offset, data, len);
  }

  auto getMappedData() -> uint8_t* final { return buffer ? static_cast<uint8_t*>(buffer->contents()) : nullptr; }
};

class MetalProgram : public Program {
public:
  MTL::Function* vertex_function = nullptr;
  MTL::Function* fragment_function = nullptr;
  MTL::VertexDescriptor* vertex_descriptor = nullptr;
  std::string label;
  // METAL_STAGE_* of the stages that declare the binding, 0 if none does. A binding is at
  // the slot of its number in each of them (RenameMSLResourceBindings in the compiler).
  std::array<uint8_t, RG_MAX_BINDINGS> texture_stages {};
  std::array<uint8_t, RG_MAX_BINDINGS> ubo_stages {};

  ~MetalProgram() override {
    if (vertex_descriptor) {
      vertex_descriptor->release();
    }
    if (vertex_function) {
      vertex_function->release();
    }
    if (fragment_function) {
      fragment_function->release();
    }
  }
};

class MetalPipeline : public Pipeline {
public:
  Arc<MetalProgram> program;
  MTL::RenderPipelineState* pipeline = nullptr;
  MTL::DepthStencilState* depth_stencil_state = nullptr;
  MTL::PrimitiveType primitive = MTL::PrimitiveTypeTriangle;
  bool stencil_enabled = false;

  ~MetalPipeline() override {
    if (depth_stencil_state) {
      depth_stencil_state->release();
    }
    if (pipeline) {
      pipeline->release();
    }
  }
};

class MetalComputeProgram : public Program {
public:
  MTL::Function* compute_function = nullptr;
  // Threads of a work group, from the shader: a Metal dispatch has to repeat it.
  std::array<uint32_t, 3> local_size = {1, 1, 1};
  std::array<int32_t, RG_MAX_BINDINGS> texture_locations;
  std::array<int32_t, RG_MAX_BINDINGS> ubo_locations;
  std::array<int32_t, RG_MAX_BINDINGS> storage_locations;

  MetalComputeProgram() {
    texture_locations.fill(-1);
    ubo_locations.fill(-1);
    storage_locations.fill(-1);
  }
  ~MetalComputeProgram() override {
    if (compute_function) {
      compute_function->release();
    }
  }
};

class MetalComputePipeline : public Pipeline {
public:
  Arc<MetalComputeProgram> program;
  MTL::ComputePipelineState* pipeline = nullptr;
  ~MetalComputePipeline() override {
    if (pipeline) {
      pipeline->release();
    }
  }
};

/// What a fence waits for: the completion of the command buffer it was last submitted with.
/// Shared with the completion handler, which may run after the fence is gone.
struct MetalFenceState {
  std::mutex mutex;
  std::condition_variable condition;
  bool completed = false;
};

class MetalFence : public Fence {
public:
  // Null until the fence is submitted, and again after reset(): nothing to wait for.
  std::shared_ptr<MetalFenceState> state;

  void wait(uint64_t timeout_ns) final {
    const std::shared_ptr<MetalFenceState> current = state;
    if (!current) return;
    std::unique_lock lock(current->mutex);
    const auto completed = [&] { return current->completed; };
    // Past this a duration no longer fits the clock: it is as good as forever.
    constexpr uint64_t FOREVER_NS = uint64_t {1} << 60;
    if (timeout_ns >= FOREVER_NS) {
      current->condition.wait(lock, completed);
    } else {
      current->condition.wait_for(lock, std::chrono::nanoseconds(static_cast<int64_t>(timeout_ns)), completed);
    }
  }

  void reset() final { state = nullptr; }

  auto isSignaled() -> bool final {
    if (!state) return false;
    const std::lock_guard lock(state->mutex);
    return state->completed;
  }

  auto isPending() -> bool final {
    const std::shared_ptr<MetalFenceState> current = state;
    if (!current) return false;
    const std::lock_guard lock(current->mutex);
    return !current->completed;
  }
};

class MetalRenderPassEncoder;
class MetalBlitPassEncoder;
class MetalComputePassEncoder;

class MetalCommandBuffer : public CommandBuffer {
public:
  MetalDevicePrivate* backend = nullptr;
  MTL::CommandBuffer* command_buffer = nullptr;
  MTL::RenderCommandEncoder* render_encoder = nullptr;
  MTL::BlitCommandEncoder* blit_encoder = nullptr;
  MTL::ComputeCommandEncoder* compute_encoder = nullptr;
  std::vector<UniquePtr<MetalRenderPassEncoder>> render_pass_pool;
  std::vector<UniquePtr<MetalBlitPassEncoder>> blit_pass_pool;
  std::vector<UniquePtr<MetalComputePassEncoder>> compute_pass_pool;

  explicit MetalCommandBuffer() {}
  ~MetalCommandBuffer() override { reset(); }

  void begin() final;
  void end() final {}
  void reset() final;
  auto beginRenderPass(RenderPassDesc desc) -> RenderPassEncoder* final;
  void endRenderPass(RenderPassEncoder* render_pass) final;
  auto beginBlitPass() -> BlitPassEncoder* final;
  void endBlitPass(BlitPassEncoder* blit_pass) final;
  auto beginComputePass() -> ComputePassEncoder* final;
  void endComputePass(ComputePassEncoder* compute_pass) final;
};

class MetalRenderPassEncoder : public RenderPassEncoder {
public:
  MetalCommandBuffer& command_buffer;
  MetalTexture* color_attachment = nullptr;
  MetalTexture* stencil_attachment = nullptr;
  Arc<MetalPipeline> pipeline;
  uint32_t element_count = 0;
  uint32_t instance_count = 0;
  IndexType index_type = IndexType::None;
  BufferView vertex_buffer;
  BufferView index_buffer;
  BufferView instance_buffer;
  std::array<MetalTexture*, RG_MAX_BINDINGS> bound_textures;
  std::array<MetalSampler*, RG_MAX_BINDINGS> bound_samplers;
  std::array<BufferView, RG_MAX_BINDINGS> bound_uniforms;
  uint8_t max_texture_binding = 0;
  uint8_t max_uniform_binding = 0;
  uint32_t stencil_reference = 0;
  // The size of the attachment itself, which is what Metal holds a scissor to.
  uint32_t target_width = 0;
  uint32_t target_height = 0;
  // The scissor asked for has no pixels. Metal has no such scissor: draws are dropped.
  bool scissor_empty = false;

  // What the Metal encoder has, so that a draw sends only what changed since the last one.
  // It keeps its bindings over a change of the pipeline.
  struct AppliedBuffer {
    const MTL::Buffer* buffer = nullptr;
    size_t offset = 0;
  };
  struct AppliedTexture {
    const MTL::Texture* texture = nullptr;
    const MTL::SamplerState* sampler = nullptr;
  };
  std::array<AppliedBuffer, METAL_BUFFER_SLOTS> applied_vertex_buffers;
  std::array<AppliedBuffer, METAL_BUFFER_SLOTS> applied_fragment_buffers;
  std::array<AppliedTexture, RG_MAX_BINDINGS> applied_vertex_textures;
  std::array<AppliedTexture, RG_MAX_BINDINGS> applied_fragment_textures;
  const MTL::RenderPipelineState* applied_pipeline = nullptr;
  const MTL::DepthStencilState* applied_depth_stencil = nullptr;

  explicit MetalRenderPassEncoder(MetalCommandBuffer& command_buffer_in) : command_buffer(command_buffer_in) {
    resetState();
  }

  void resetState() {
    color_attachment = nullptr;
    stencil_attachment = nullptr;
    pipeline = nullptr;
    element_count = 0;
    instance_count = 0;
    index_type = IndexType::None;
    vertex_buffer = {};
    index_buffer = {};
    instance_buffer = {};
    max_texture_binding = 0;
    max_uniform_binding = 0;
    stencil_reference = 0;
    bound_textures.fill(nullptr);
    bound_samplers.fill(nullptr);
    for (auto& u : bound_uniforms) {
      u = {};
    }
    target_width = 0;
    target_height = 0;
    scissor_empty = false;
    // A new Metal encoder starts with nothing bound.
    applied_vertex_buffers.fill(AppliedBuffer {});
    applied_fragment_buffers.fill(AppliedBuffer {});
    applied_vertex_textures.fill(AppliedTexture {});
    applied_fragment_textures.fill(AppliedTexture {});
    applied_pipeline = nullptr;
    applied_depth_stencil = nullptr;
  }

  void setPipeline(const Arc<Pipeline>& pipeline_ptr) final {
    if (pipeline.get() != pipeline_ptr.get()) {
      pipeline = DynamicCast<MetalPipeline>(pipeline_ptr);
    }
    if (!pipeline || !command_buffer.render_encoder) return;
    if (pipeline->pipeline != applied_pipeline) {
      applied_pipeline = pipeline->pipeline;
      command_buffer.render_encoder->setRenderPipelineState(pipeline->pipeline);
    }
    if (pipeline->depth_stencil_state != applied_depth_stencil) {
      applied_depth_stencil = pipeline->depth_stencil_state;
      command_buffer.render_encoder->setDepthStencilState(pipeline->depth_stencil_state);
    }
    if (pipeline->stencil_enabled) {
      command_buffer.render_encoder->setStencilReferenceValue(stencil_reference);
    }
  }

  void applyVertexBuffer(uint32_t slot, const MTL::Buffer* buffer, size_t offset) {
    AppliedBuffer& applied = applied_vertex_buffers[slot];
    if (applied.buffer == buffer && applied.offset == offset) return;
    if (applied.buffer == buffer) {
      command_buffer.render_encoder->setVertexBufferOffset(offset, slot);
    } else {
      command_buffer.render_encoder->setVertexBuffer(buffer, offset, slot);
    }
    applied = {buffer, offset};
  }

  void applyFragmentBuffer(uint32_t slot, const MTL::Buffer* buffer, size_t offset) {
    AppliedBuffer& applied = applied_fragment_buffers[slot];
    if (applied.buffer == buffer && applied.offset == offset) return;
    if (applied.buffer == buffer) {
      command_buffer.render_encoder->setFragmentBufferOffset(offset, slot);
    } else {
      command_buffer.render_encoder->setFragmentBuffer(buffer, offset, slot);
    }
    applied = {buffer, offset};
  }

  void setViewport(Viewport viewport) final {
    MTL::Viewport mtl_viewport = {
      static_cast<double>(viewport.x),
      static_cast<double>(viewport.y),
      static_cast<double>(viewport.width),
      static_cast<double>(viewport.height),
      0.0,
      1.0,
  };
    if (!command_buffer.render_encoder) return;
    command_buffer.render_encoder->setViewport(mtl_viewport);
  }

  void setScissor(Scissor scissor) final {
    // Metal rejects a scissor that is empty or reaches outside of the attachment.
    const uint32_t x = std::min<uint32_t>(scissor.x, target_width);
    const uint32_t y = std::min<uint32_t>(scissor.y, target_height);
    const uint32_t width = std::min<uint32_t>(scissor.width, target_width - x);
    const uint32_t height = std::min<uint32_t>(scissor.height, target_height - y);
    scissor_empty = width == 0 || height == 0;
    if (scissor_empty || !command_buffer.render_encoder) return;
    MTL::ScissorRect rect = {x, y, width, height};
    command_buffer.render_encoder->setScissorRect(rect);
  }

  void setElementCount(uint32_t count) final { element_count = count; }
  void setInstanceCount(uint32_t count) final { instance_count = count; }
  void setIndexType(IndexType type) final { index_type = type; }
  void setVertexBuffer(BufferView view) final { vertex_buffer = view; }
  void setIndexBuffer(BufferView view) final { index_buffer = view; }
  void setInstanceBuffer(BufferView view) final { instance_buffer = view; }

  void bindTexture(uint8_t binding, const Arc<Texture>& texture_ptr) final {
    RG_CHECK(binding < RG_MAX_BINDINGS);
    if (binding >= RG_MAX_BINDINGS) return; // (the number is the caller's: checked in release builds too)
    auto* texture = DynamicCast<MetalTexture>(texture_ptr.get());
    RG_CHECK(texture);
    bound_textures[binding] = texture;
    if (binding + 1 > max_texture_binding) {
      max_texture_binding = binding + 1;
    }
  }

  void bindSampler(uint8_t binding, const Arc<Sampler>& sampler_ptr) final {
    RG_CHECK(binding < RG_MAX_BINDINGS);
    if (binding >= RG_MAX_BINDINGS) return;
    auto* sampler = DynamicCast<MetalSampler>(sampler_ptr.get());
    RG_CHECK(sampler);
    bound_samplers[binding] = sampler;
    if (binding + 1 > max_texture_binding) {
      max_texture_binding = binding + 1;
    }
  }

  void bindUniform(uint8_t binding, BufferView view) final {
    RG_CHECK(binding < RG_MAX_BINDINGS);
    if (binding >= RG_MAX_BINDINGS) return;
    bound_uniforms[binding] = view;
    if (binding + 1 > max_uniform_binding) {
      max_uniform_binding = binding + 1;
    }
  }

  void setStencilReference(uint32_t reference) final {
    stencil_reference = reference;
    if (pipeline && pipeline->stencil_enabled && command_buffer.render_encoder) {
      command_buffer.render_encoder->setStencilReferenceValue(reference);
    }
  }

  void draw() final;
};

class MetalBlitPassEncoder : public BlitPassEncoder {
public:
  MetalCommandBuffer& command_buffer;
  explicit MetalBlitPassEncoder(MetalCommandBuffer& command_buffer_in) : command_buffer(command_buffer_in) {}

  void generateMipmap(const Arc<Texture>& texture_ptr) final {
    auto texture = DynamicCast<MetalTexture>(texture_ptr);
    RG_CHECK(texture);
    RG_CHECK(texture->desc.mip_levels > 1);
    if (!texture || !texture->texture || texture->desc.mip_levels <= 1 || !command_buffer.blit_encoder) return;
    command_buffer.blit_encoder->generateMipmaps(texture->texture);
  }

  void copyBufferToTexture(BufferView src, const Arc<Texture>& dst_ptr, uint32_t dst_x, uint32_t dst_y, Size size) final {
    copyRegion(std::move(src), dst_ptr, 0, dst_x, dst_y, size);
  }

  void copyBufferToTextureLevel(BufferView src, const Arc<Texture>& dst_ptr, uint32_t mip_level, Size size) final {
    copyRegion(std::move(src), dst_ptr, mip_level, 0, 0, size);
  }

  void copyRegion(BufferView src, const Arc<Texture>& dst_ptr, uint32_t mip_level, uint32_t dst_x, uint32_t dst_y, Size size) {
    auto* buffer = DynamicCast<MetalBuffer>(src.buffer.get());
    auto texture = DynamicCast<MetalTexture>(dst_ptr);
    // (An upload whose staging memory could not be had, or a texture that could not be made.)
    if (!buffer || !buffer->buffer || !texture || !texture->texture || !command_buffer.blit_encoder) return;
    if (size.width == 0 || size.height == 0) return;
    size_t bytes_per_pixel = bytesPerPixel(texture->desc.pixel_format);
    RG_CHECK(bytes_per_pixel != 0);
    RG_CHECK(size.width > 0);
    RG_CHECK(size.height > 0);
    MTL::Size source_size(size.width, size.height, 1);
    MTL::Origin origin(dst_x, dst_y, 0);
    command_buffer.blit_encoder->copyFromBuffer(
        buffer->buffer,
        src.range.offset,
        size.width * bytes_per_pixel,
        size.width * size.height * bytes_per_pixel,
        source_size,
        texture->texture,
        0,
        mip_level,
        origin);
  }

  void copyTexture(const Arc<Texture>& src_ptr, const Arc<Texture>& dst_ptr) final {
    auto src = DynamicCast<MetalTexture>(src_ptr);
    auto dst = DynamicCast<MetalTexture>(dst_ptr);
    if (!src || !dst || !src->texture || !dst->texture || !command_buffer.blit_encoder) return;
    // Level 0 of `src` over level 0 of `dst`: the part both have, if their sizes differ.
    const uint32_t width = std::min(src->desc.size.width, dst->desc.size.width);
    const uint32_t height = std::min(src->desc.size.height, dst->desc.size.height);
    if (width == 0 || height == 0) return;
    command_buffer.blit_encoder->copyFromTexture(
        src->texture,
        0,
        0,
        MTL::Origin(0, 0, 0),
        MTL::Size(width, height, 1),
        dst->texture,
        0,
        0,
        MTL::Origin(0, 0, 0));
  }

  void copyTextureToTextureLevel(const Arc<Texture>& src_ptr, uint32_t src_x, uint32_t src_y, const Arc<Texture>& dst_ptr,
                                 uint32_t dst_level, Size size) final {
    auto src = DynamicCast<MetalTexture>(src_ptr);
    auto dst = DynamicCast<MetalTexture>(dst_ptr);
    if (!src || !dst || !src->texture || !dst->texture || !command_buffer.blit_encoder) return;
    if (dst_level >= std::max(dst->desc.mip_levels, 1u) || size.width == 0 || size.height == 0) return;
    RG_CHECK(size.width > 0);
    RG_CHECK(size.height > 0);
    command_buffer.blit_encoder->copyFromTexture(
        src->texture,
        0,
        0,
        MTL::Origin(src_x, src_y, 0),
        MTL::Size(size.width, size.height, 1),
        dst->texture,
        0,
        dst_level,
        MTL::Origin(0, 0, 0));
  }
};

class MetalComputePassEncoder : public ComputePassEncoder {
public:
  MetalCommandBuffer& command_buffer;
  MetalComputePipeline* pipeline = nullptr;
  std::array<MetalTexture*, RG_MAX_BINDINGS> bound_textures;
  std::array<MetalSampler*, RG_MAX_BINDINGS> bound_samplers;

  explicit MetalComputePassEncoder(MetalCommandBuffer& command_buffer_in) : command_buffer(command_buffer_in) {
    bound_textures.fill(nullptr);
    bound_samplers.fill(nullptr);
  }

  void resetState() {
    pipeline = nullptr;
    bound_textures.fill(nullptr);
    bound_samplers.fill(nullptr);
  }

  void setPipeline(Pipeline* pipeline_ptr) final {
    pipeline = DynamicCast<MetalComputePipeline>(pipeline_ptr);
    if (pipeline && command_buffer.compute_encoder) {
      command_buffer.compute_encoder->setComputePipelineState(pipeline->pipeline);
    }
  }

  void bindTexture(uint8_t binding, const Arc<Texture>& texture_ptr) final {
    RG_CHECK(binding < RG_MAX_BINDINGS);
    RG_CHECK(pipeline);
    RG_CHECK(command_buffer.compute_encoder);
    auto* texture = DynamicCast<MetalTexture>(texture_ptr.get());
    RG_CHECK(texture);
    if (binding >= RG_MAX_BINDINGS || !pipeline || !command_buffer.compute_encoder || !texture) return;
    bound_textures[binding] = texture;
    int32_t location = pipeline->program->texture_locations[binding];
    if (location != -1) {
      command_buffer.compute_encoder->setTexture(texture->texture, location);
    }
    MTL::SamplerState* sampler = bound_samplers[binding] ? bound_samplers[binding]->sampler : texture->default_sampler;
    if (sampler && location != -1) {
      command_buffer.compute_encoder->setSamplerState(sampler, location);
    }
  }

  void bindSampler(uint8_t binding, const Arc<Sampler>& sampler_ptr) final {
    RG_CHECK(binding < RG_MAX_BINDINGS);
    RG_CHECK(pipeline);
    RG_CHECK(command_buffer.compute_encoder);
    auto* sampler = DynamicCast<MetalSampler>(sampler_ptr.get());
    RG_CHECK(sampler);
    if (binding >= RG_MAX_BINDINGS || !pipeline || !command_buffer.compute_encoder || !sampler) return;
    bound_samplers[binding] = sampler;
    int32_t location = pipeline->program->texture_locations[binding];
    if (location != -1) {
      command_buffer.compute_encoder->setSamplerState(sampler->sampler, location);
    }
  }

  void bindUniform(uint8_t binding, BufferView view) final {
    RG_CHECK(binding < RG_MAX_BINDINGS);
    RG_CHECK(pipeline);
    RG_CHECK(command_buffer.compute_encoder);
    if (binding >= RG_MAX_BINDINGS || !pipeline || !command_buffer.compute_encoder) return;
    int32_t location = pipeline->program->ubo_locations[binding];
    RG_CHECK(location != -1);
    auto* buffer = DynamicCast<MetalBuffer>(view.buffer.get());
    RG_CHECK(buffer);
    if (location == -1 || !buffer || !buffer->buffer) return;
    command_buffer.compute_encoder->setBuffer(buffer->buffer, view.range.offset, location);
  }

  void bindStorage(uint8_t binding, BufferView view) final {
    RG_CHECK(binding < RG_MAX_BINDINGS);
    RG_CHECK(pipeline);
    RG_CHECK(command_buffer.compute_encoder);
    if (binding >= RG_MAX_BINDINGS || !pipeline || !command_buffer.compute_encoder) return;
    int32_t location = pipeline->program->storage_locations[binding];
    RG_CHECK(location != -1);
    auto* buffer = DynamicCast<MetalBuffer>(view.buffer.get());
    RG_CHECK(buffer);
    if (location == -1 || !buffer || !buffer->buffer) return;
    command_buffer.compute_encoder->setBuffer(buffer->buffer, view.range.offset, location);
  }

  void dispatch(uint32_t groups_x, uint32_t groups_y, uint32_t groups_z) final {
    RG_CHECK(pipeline);
    RG_CHECK(command_buffer.compute_encoder);
    if (!pipeline || !command_buffer.compute_encoder) return;
    // Metal takes no dispatch of nothing.
    if (groups_x == 0 || groups_y == 0 || groups_z == 0) return;
    const auto& local_size = pipeline->program->local_size;
    MTL::Size groups(groups_x, groups_y, groups_z);
    MTL::Size threads(local_size[0], local_size[1], local_size[2]);
    command_buffer.compute_encoder->dispatchThreadgroups(groups, threads);
  }
};

class MetalQueue : public Queue {
public:
  MTL::CommandQueue* queue = nullptr;

  void submit(CommandBuffer* command_buffer_ptr, Fence* fence_ptr) final;
  void waitIdle() final;
};

class MetalDevicePrivate {
public:
  MTL::Device* device = nullptr;
  MTL::CommandQueue* command_queue = nullptr;
  MTL::DepthStencilState* default_depth_stencil_state = nullptr;
  // What a texture is sampled with when no sampler is bound next to it. One for all of them.
  MTL::SamplerState* default_sampler = nullptr;
  MetalQueue graphics_queue;

  ~MetalDevicePrivate() {
    if (default_sampler) {
      default_sampler->release();
    }
    if (default_depth_stencil_state) {
      default_depth_stencil_state->release();
    }
    if (command_queue) {
      command_queue->release();
    }
    if (device) {
      device->release();
    }
  }

  auto createSamplerState(const SamplerDesc& desc) -> MTL::SamplerState* {
    if (!device) return nullptr;
    const MetalAutoreleasePool pool;
    auto* sampler_desc = MTL::SamplerDescriptor::alloc()->init();
    setMTLLabel(sampler_desc, desc.label);
    sampler_desc->setMinFilter(toMTLSamplerMinMag(desc.min_filter));
    sampler_desc->setMagFilter(toMTLSamplerMinMag(desc.mag_filter));
    sampler_desc->setMipFilter(toMTLSamplerMip(desc.mipmap_mode));
    sampler_desc->setSAddressMode(toMTLSamplerAddressMode(desc.wrap_s));
    sampler_desc->setTAddressMode(toMTLSamplerAddressMode(desc.wrap_t));
    sampler_desc->setRAddressMode(toMTLSamplerAddressMode(desc.wrap_r));
    sampler_desc->setLodMinClamp(desc.min_lod);
    sampler_desc->setLodMaxClamp(desc.mipmap_mode == MipmapMode::None ? 0.0f : std::max(desc.max_lod, desc.min_lod));
    sampler_desc->setMaxAnisotropy(1);
    sampler_desc->setNormalizedCoordinates(true);
    MTL::SamplerState* sampler = device->newSamplerState(sampler_desc);
    sampler_desc->release();
    return sampler;
  }

  static void report(const ErrorCallback& callback, const std::string& message) {
    if (callback.proc) {
      callback.proc(callback.context, message);
    }
  }

  /// Inside a MetalAutoreleasePool.
  auto createLibrary(ByteView code, std::string_view label, const ErrorCallback& callback) -> MTL::Library* {
    if (!device || code.empty()) {
      report(callback, regfx::format("Failed to create Metal library of '{}': no shader code", label));
      return nullptr;
    }
    // The default destructor makes the data a copy: the library does not outlive `code`.
    dispatch_data_t data = dispatch_data_create(code.data(), code.size(), nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    NS::Error* error = nullptr;
    MTL::Library* library = device->newLibrary(data, &error);
    dispatch_release(data);
    if (!library) {
      report(callback, regfx::format("Failed to create Metal library of '{}': {}", label, describeNSError(error)));
    }
    return library;
  }

  /// The function `entrypoint` of the library made of `code`, null (and reported) if there
  /// is none. Inside a MetalAutoreleasePool.
  auto createFunction(ByteView code, std::string_view entrypoint, std::string_view stage, std::string_view label,
                      const ErrorCallback& callback) -> MTL::Function* {
    MTL::Library* library = createLibrary(code, label, callback);
    if (!library) return nullptr;
    MTL::Function* function = library->newFunction(toNSString(entrypoint));
    library->release();
    if (!function) {
      report(callback, regfx::format("Failed to find {} function '{}' of '{}'", stage, entrypoint, label));
    }
    return function;
  }
};

void MetalCommandBuffer::begin() {
  reset();
  if (!backend->command_queue) return;
  const MetalAutoreleasePool pool;
  MTL::CommandBuffer* buffer = backend->command_queue->commandBuffer();
  command_buffer = buffer ? buffer->retain() : nullptr;
}

void MetalCommandBuffer::reset() {
  endMTLEncoder(render_encoder);
  endMTLEncoder(blit_encoder);
  endMTLEncoder(compute_encoder);
  if (command_buffer) {
    command_buffer->release();
    command_buffer = nullptr;
  }
}

auto MetalCommandBuffer::beginRenderPass(RenderPassDesc desc) -> RenderPassEncoder* {
  auto texture = DynamicCast<MetalTexture>(desc.color_attachment.texture);
  RG_CHECK(texture);
  RG_CHECK(command_buffer);
  RG_CHECK(!render_encoder && !blit_encoder && !compute_encoder);
  if (!texture || !texture->texture || !command_buffer) return nullptr;
  auto stencil_texture = DynamicCast<MetalTexture>(desc.stencil_attachment.texture);
  const MetalAutoreleasePool pool;
  auto* pass_desc = MTL::RenderPassDescriptor::alloc()->init();
  const auto setColor = [&](NS::UInteger index, MTL::Texture* target, const RenderPassColorAttachment& attachment) {
    auto* color = pass_desc->colorAttachments()->object(index);
    color->setTexture(target);
    color->setStoreAction(MTL::StoreActionStore);
    switch (attachment.load_op) {
      case LoadOp::Clear:
        color->setLoadAction(MTL::LoadActionClear);
        color->setClearColor(MTL::ClearColor::Make(attachment.clear_color.r, attachment.clear_color.g, attachment.clear_color.b, attachment.clear_color.a));
        break;
      case LoadOp::Load:
        color->setLoadAction(MTL::LoadActionLoad);
        break;
      default:
        color->setLoadAction(MTL::LoadActionDontCare);
        break;
    }
  };
  setColor(0, texture->texture, desc.color_attachment);
  auto texture1 = DynamicCast<MetalTexture>(desc.color_attachment1.texture);
  if (texture1 && texture1->texture) {
    setColor(1, texture1->texture, desc.color_attachment1);
  }

  if (stencil_texture && stencil_texture->texture) {
    auto* stencil = pass_desc->stencilAttachment();
    stencil->setTexture(stencil_texture->texture);
    stencil->setStoreAction(MTL::StoreActionStore);
    switch (desc.stencil_attachment.load_op) {
      case LoadOp::Clear:
        stencil->setLoadAction(MTL::LoadActionClear);
        stencil->setClearStencil(desc.stencil_attachment.clear_stencil);
        break;
      case LoadOp::Load:
        stencil->setLoadAction(MTL::LoadActionLoad);
        break;
      default:
        stencil->setLoadAction(MTL::LoadActionDontCare);
        break;
    }
  }

  MTL::RenderCommandEncoder* encoder = command_buffer->renderCommandEncoder(pass_desc);
  pass_desc->release();
  if (!encoder) return nullptr;
  render_encoder = encoder->retain();

  MetalRenderPassEncoder* pass = nullptr;
  if (!render_pass_pool.empty()) {
    pass = render_pass_pool.back().release();
    render_pass_pool.pop_back();
  } else {
    pass = New<MetalRenderPassEncoder>(heapAlloc(), *this);
  }
  pass->resetState();
  pass->color_attachment = texture.get();
  pass->stencil_attachment = stencil_texture.get();
  pass->target_width = static_cast<uint32_t>(texture->texture->width());
  pass->target_height = static_cast<uint32_t>(texture->texture->height());
  return pass;
}

void MetalCommandBuffer::endRenderPass(RenderPassEncoder* render_pass_ptr) {
  auto* pass = DynamicCast<MetalRenderPassEncoder>(render_pass_ptr);
  RG_CHECK(pass);
  endMTLEncoder(render_encoder);
  render_pass_pool.emplace_back(pass, &heapAlloc());
}

auto MetalCommandBuffer::beginBlitPass() -> BlitPassEncoder* {
  RG_CHECK(command_buffer);
  RG_CHECK(!render_encoder && !blit_encoder && !compute_encoder);
  if (!command_buffer) return nullptr;
  {
    const MetalAutoreleasePool pool;
    MTL::BlitCommandEncoder* encoder = command_buffer->blitCommandEncoder();
    if (!encoder) return nullptr;
    blit_encoder = encoder->retain();
  }
  MetalBlitPassEncoder* pass = nullptr;
  if (!blit_pass_pool.empty()) {
    pass = blit_pass_pool.back().release();
    blit_pass_pool.pop_back();
  } else {
    pass = New<MetalBlitPassEncoder>(heapAlloc(), *this);
  }
  return pass;
}

void MetalCommandBuffer::endBlitPass(BlitPassEncoder* blit_pass_ptr) {
  auto* pass = DynamicCast<MetalBlitPassEncoder>(blit_pass_ptr);
  RG_CHECK(pass);
  endMTLEncoder(blit_encoder);
  blit_pass_pool.emplace_back(pass, &heapAlloc());
}

auto MetalCommandBuffer::beginComputePass() -> ComputePassEncoder* {
  RG_CHECK(command_buffer);
  RG_CHECK(!render_encoder && !blit_encoder && !compute_encoder);
  if (!command_buffer) return nullptr;
  {
    const MetalAutoreleasePool pool;
    MTL::ComputeCommandEncoder* encoder = command_buffer->computeCommandEncoder();
    if (!encoder) return nullptr;
    compute_encoder = encoder->retain();
  }
  MetalComputePassEncoder* pass = nullptr;
  if (!compute_pass_pool.empty()) {
    pass = compute_pass_pool.back().release();
    compute_pass_pool.pop_back();
  } else {
    pass = New<MetalComputePassEncoder>(heapAlloc(), *this);
  }
  pass->resetState();
  return pass;
}

void MetalCommandBuffer::endComputePass(ComputePassEncoder* compute_pass_ptr) {
  auto* pass = DynamicCast<MetalComputePassEncoder>(compute_pass_ptr);
  RG_CHECK(pass);
  endMTLEncoder(compute_encoder);
  compute_pass_pool.emplace_back(pass, &heapAlloc());
}

void MetalRenderPassEncoder::draw() {
  RG_CHECK(pipeline);
  RG_CHECK(command_buffer.render_encoder);
  if (!pipeline || !command_buffer.render_encoder) return;
  // Metal takes neither a draw of nothing nor an empty scissor.
  if (element_count == 0 || scissor_empty) return;
  MTL::RenderCommandEncoder* encoder = command_buffer.render_encoder;
  const MetalProgram& program = *pipeline->program;

  if (vertex_buffer.buffer) {
    auto* buffer = DynamicCast<MetalBuffer>(vertex_buffer.buffer.get());
    RG_CHECK(buffer);
    applyVertexBuffer(METAL_GEOMETRY_BUFFER_INDEX, buffer->buffer, vertex_buffer.range.offset);
  }
  if (instance_buffer.buffer) {
    auto* buffer = DynamicCast<MetalBuffer>(instance_buffer.buffer.get());
    RG_CHECK(buffer);
    applyVertexBuffer(METAL_INSTANCE_BUFFER_INDEX, buffer->buffer, instance_buffer.range.offset);
  }

  for (uint32_t binding = 0; binding < max_uniform_binding; ++binding) {
    const BufferView& view = bound_uniforms[binding];
    const uint8_t stages = program.ubo_stages[binding];
    if (!view.buffer || stages == 0) continue;
    auto* buffer = DynamicCast<MetalBuffer>(view.buffer.get());
    RG_CHECK(buffer);
    if (stages & METAL_STAGE_VERTEX) {
      applyVertexBuffer(binding, buffer->buffer, view.range.offset);
    }
    if (stages & METAL_STAGE_FRAGMENT) {
      applyFragmentBuffer(binding, buffer->buffer, view.range.offset);
    }
  }

  for (uint32_t binding = 0; binding < max_texture_binding; ++binding) {
    const MetalTexture* texture = bound_textures[binding];
    const uint8_t stages = program.texture_stages[binding];
    if (!texture || stages == 0) continue;
    const MTL::SamplerState* sampler = bound_samplers[binding] ? bound_samplers[binding]->sampler : texture->default_sampler;
    if (stages & METAL_STAGE_VERTEX) {
      AppliedTexture& applied = applied_vertex_textures[binding];
      if (applied.texture != texture->texture) {
        applied.texture = texture->texture;
        encoder->setVertexTexture(texture->texture, binding);
      }
      if (sampler && applied.sampler != sampler) {
        applied.sampler = sampler;
        encoder->setVertexSamplerState(sampler, binding);
      }
    }
    if (stages & METAL_STAGE_FRAGMENT) {
      AppliedTexture& applied = applied_fragment_textures[binding];
      if (applied.texture != texture->texture) {
        applied.texture = texture->texture;
        encoder->setFragmentTexture(texture->texture, binding);
      }
      if (sampler && applied.sampler != sampler) {
        applied.sampler = sampler;
        encoder->setFragmentSamplerState(sampler, binding);
      }
    }
  }

  const uint32_t instances = instance_count > 0 ? instance_count : 1;
  if (index_type == IndexType::None) {
    encoder->drawPrimitives(pipeline->primitive, 0, element_count, instances);
  } else {
    RG_CHECK(index_buffer.buffer);
    auto* buffer = DynamicCast<MetalBuffer>(index_buffer.buffer.get());
    RG_CHECK(buffer);
    if (!buffer) return;
    encoder->drawIndexedPrimitives(pipeline->primitive, element_count, toMTLIndexType(index_type), buffer->buffer, index_buffer.range.offset, instances);
  }

  // Buffers, counts and bindings are render-pass state, like in the other backends: the
  // canvas sets the quad buffers and the element count once per pass and binds a resource
  // only when it changes, then issues many draws. resetState() clears them for a new pass.
}

void MetalQueue::submit(CommandBuffer* command_buffer_ptr, Fence* fence_ptr) {
  auto* command_buffer = DynamicCast<MetalCommandBuffer>(command_buffer_ptr);
  RG_CHECK(command_buffer);
  RG_CHECK(command_buffer->command_buffer);
  auto* fence = DynamicCast<MetalFence>(fence_ptr);
  RG_CHECK(fence || !fence_ptr);
  if (!command_buffer || !command_buffer->command_buffer) return;
  // A pass left open would make the commit fail.
  endMTLEncoder(command_buffer->render_encoder);
  endMTLEncoder(command_buffer->blit_encoder);
  endMTLEncoder(command_buffer->compute_encoder);
  if (fence) {
    auto state = std::make_shared<MetalFenceState>();
    fence->state = state;
    // Also runs when the command buffer fails: a fence is never left waiting.
    command_buffer->command_buffer->addCompletedHandler([state](MTL::CommandBuffer*) {
      {
        const std::lock_guard lock(state->mutex);
        state->completed = true;
      }
      state->condition.notify_all();
    });
  }
  command_buffer->command_buffer->commit();
}

void MetalQueue::waitIdle() {
  if (!queue) return;
  // A queue runs its command buffers in the order they were committed: when an empty one
  // is done, so is everything before it.
  const MetalAutoreleasePool pool;
  MTL::CommandBuffer* command_buffer = queue->commandBuffer();
  if (!command_buffer) return;
  command_buffer->commit();
  command_buffer->waitUntilCompleted();
}

auto MetalDevice::Create() -> MetalDevice* {
  auto* pimpl = New<MetalDevicePrivate>(heapAlloc());
  if (!pimpl) return nullptr;
  return new MetalDevice(pimpl);
}

MetalDevice::MetalDevice(MetalDevicePrivate* pimpl_in) : pimpl(pimpl_in) {}

MetalDevice::~MetalDevice() {
  Delete(heapAlloc(), pimpl);
}

void MetalDevice::init(MTL::Device* device, MTL::CommandQueue* queue) {
  pimpl->device = device ? device->retain() : nullptr;
  pimpl->command_queue = queue ? queue->retain() : nullptr;
  pimpl->graphics_queue.queue = pimpl->command_queue;

  if (pimpl->device) {
    auto* ds_desc = MTL::DepthStencilDescriptor::alloc()->init();
    pimpl->default_depth_stencil_state = pimpl->device->newDepthStencilState(ds_desc);
    ds_desc->release();
    pimpl->default_sampler = pimpl->createSamplerState(SamplerDesc {});
  }
}

auto MetalDevice::wrapSurface(MTL::Texture* mtl_texture, Size size) -> Arc<Texture> {
  if (!mtl_texture) return nullptr;
  auto texture = NewResource<MetalTexture>();
  if (!texture) return nullptr;
  texture->texture = mtl_texture->retain();
  if (pimpl->default_sampler) {
    texture->default_sampler = pimpl->default_sampler->retain();
  }
  texture->desc.size = size;
  texture->desc.pixel_format = fromMTLPixelFormat(mtl_texture->pixelFormat());
  texture->desc.mip_levels = 1;
  texture->desc.usage = RG_TEXTURE_USAGE_RENDER_TARGET;
  texture->borrowed = true;
  return texture;
}

auto MetalDevice::getBackendType() -> BackendType { return BackendType::Metal; }

auto MetalDevice::getDeviceName() -> std::string {
  if (!pimpl->device) return {};
  return pimpl->device->name()->utf8String();
}

auto MetalDevice::getMemoryInfo() -> MemoryInfo { return {256, 1}; }

auto MetalDevice::getFeatures() -> DeviceFeatures {
  DeviceFeatures features;
  features.dual_source_blending = true;
  features.texture_level_copy = true;
  features.second_color_attachment = true;
  features.texture_readback = true;
  return features;
}

auto MetalDevice::readTexture(const Arc<Texture>& texture_ptr, TextureReadback* out, std::string* error) -> bool {
  const auto fail = [error](const char* message) {
    if (error) *error = message;
    return false;
  };
  if (out == nullptr) return fail("no output given");
  auto* texture = DynamicCast<MetalTexture>(texture_ptr.get());
  if (texture == nullptr || texture->texture == nullptr) return fail("not a Metal texture");
  if (texture->desc.pixel_format == PixelFormat::Stencil8) return fail("a stencil texture cannot be read back");
  if (texture->texture->framebufferOnly()) return fail("the texture is framebuffer-only and cannot be copied from");
  const size_t pixel_size = bytesPerPixel(texture->desc.pixel_format);
  if (pixel_size == 0) return fail("the texture's pixel format cannot be read back");

  const MetalAutoreleasePool pool;
  const uint32_t width = texture->desc.size.width;
  const uint32_t height = texture->desc.size.height;
  const size_t row_bytes = static_cast<size_t>(width) * pixel_size;
  MTL::Buffer* buffer = pimpl->device->newBuffer(row_bytes * height, MTL::ResourceStorageModeShared);
  if (buffer == nullptr) return fail("the readback buffer could not be made");
  MTL::CommandBuffer* command_buffer = pimpl->command_queue->commandBuffer();
  MTL::BlitCommandEncoder* blit = command_buffer ? command_buffer->blitCommandEncoder() : nullptr;
  if (blit == nullptr) {
    buffer->release();
    return fail("the copy could not be recorded");
  }
  blit->copyFromTexture(texture->texture, 0, 0, MTL::Origin(0, 0, 0), MTL::Size(width, height, 1), buffer, 0, row_bytes,
                        row_bytes * height);
  blit->endEncoding();
  command_buffer->commit();
  command_buffer->waitUntilCompleted();
  const bool ok = command_buffer->status() == MTL::CommandBufferStatusCompleted;
  if (ok) {
    out->size = Size {width, height};
    out->pixel_format = texture->desc.pixel_format;
    out->row_bytes = row_bytes;
    const auto* bytes = static_cast<const uint8_t*>(buffer->contents());
    out->pixels.assign(bytes, bytes + row_bytes * height);
  }
  buffer->release();
  return ok ? true : fail("the copy did not complete");
}

auto MetalDevice::getGraphicsQueue() -> Queue* { return &pimpl->graphics_queue; }

auto MetalDevice::getComputeQueue() -> Queue* { return &pimpl->graphics_queue; }

auto MetalDevice::createRenderProgram(RenderProgramDesc desc, ErrorCallback error_callback) -> Arc<Program> {
  auto program = NewResource<MetalProgram>();
  if (!program) return nullptr;
  program->label = desc.label;

  const MetalAutoreleasePool pool;
  // The program owns whichever of the two is made: it frees it if the other fails.
  program->vertex_function = pimpl->createFunction(desc.vertex_code, desc.vertex_entrypoint, "vertex", desc.label, error_callback);
  program->fragment_function = pimpl->createFunction(desc.fragment_code, desc.fragment_entrypoint, "fragment", desc.label, error_callback);
  if (!program->vertex_function || !program->fragment_function) return nullptr;

  program->vertex_descriptor = MTL::VertexDescriptor::alloc()->init();
  bool has_geometry = false;
  bool has_instance = false;
  for (const VertexAttribute& attr : desc.layout.attributes) {
    const bool instance = attr.binding == VertexBinding::Instance;
    (instance ? has_instance : has_geometry) = true;
    auto* attribute = program->vertex_descriptor->attributes()->object(attr.location);
    attribute->setFormat(toMTLVertexFormat(attr.format));
    attribute->setOffset(attr.offset);
    attribute->setBufferIndex(instance ? METAL_INSTANCE_BUFFER_INDEX : METAL_GEOMETRY_BUFFER_INDEX);
  }
  // Only the buffers that attributes read: Metal takes no layout without a stride.
  if (has_geometry && desc.layout.geometry_stride) {
    auto* geometry_layout = program->vertex_descriptor->layouts()->object(METAL_GEOMETRY_BUFFER_INDEX);
    geometry_layout->setStride(desc.layout.geometry_stride);
    geometry_layout->setStepFunction(MTL::VertexStepFunctionPerVertex);
    geometry_layout->setStepRate(1);
  }
  if (has_instance && desc.layout.instance_stride) {
    auto* instance_layout = program->vertex_descriptor->layouts()->object(METAL_INSTANCE_BUFFER_INDEX);
    instance_layout->setStride(desc.layout.instance_stride);
    instance_layout->setStepFunction(MTL::VertexStepFunctionPerInstance);
    instance_layout->setStepRate(1);
  }

  // A binding that both stages declare is in the layout once for each of them.
  for (const Binding& binding : desc.layout.bindings) {
    const uint8_t stages = toMetalStages(binding.visibility);
    if (binding.type == BindingType::CombinedImageSampler) {
      if (binding.binding >= RG_MAX_BINDINGS) continue;
      program->texture_stages[binding.binding] |= stages;
    } else if (binding.type == BindingType::UniformBuffer) {
      // The slots from METAL_GEOMETRY_BUFFER_INDEX on are the vertex data's.
      if (binding.binding >= METAL_GEOMETRY_BUFFER_INDEX) {
        MetalDevicePrivate::report(error_callback, regfx::format("Uniform binding {} of '{}' is out of range (the Metal backend takes 0..{})",
                                                               binding.binding, desc.label, METAL_GEOMETRY_BUFFER_INDEX - 1));
        return nullptr;
      }
      program->ubo_stages[binding.binding] |= stages;
    }
  }

  return program;
}

auto MetalDevice::createComputeProgram(ComputeProgramDesc desc, ErrorCallback error_callback) -> Arc<Program> {
  auto program = NewResource<MetalComputeProgram>();
  if (!program) return nullptr;
  const MetalAutoreleasePool pool;
  program->compute_function = pimpl->createFunction(desc.compute_code, desc.compute_entrypoint, "compute", desc.label, error_callback);
  if (!program->compute_function) return nullptr;
  for (size_t axis = 0; axis < program->local_size.size(); axis++) {
    program->local_size[axis] = std::max(desc.local_size[axis], 1u);
  }
  for (const Binding& binding : desc.layout.bindings) {
    if (binding.binding >= RG_MAX_BINDINGS) continue;
    if (binding.type == BindingType::CombinedImageSampler) {
      program->texture_locations[binding.binding] = binding.binding;
    } else if (binding.type == BindingType::UniformBuffer) {
      program->ubo_locations[binding.binding] = binding.binding;
    } else if (binding.type == BindingType::StorageBuffer) {
      program->storage_locations[binding.binding] = binding.binding;
    }
  }
  return program;
}

auto MetalDevice::createRenderPipeline(RenderPipelineDesc desc) -> Arc<Pipeline> {
  auto program = DynamicCast<MetalProgram>(desc.program);
  if (!program || !pimpl->device) return nullptr;
  auto pipeline = NewResource<MetalPipeline>();
  if (!pipeline) return nullptr;
  pipeline->program = program;
  pipeline->primitive = toMTLPrimitive(desc.primitive_mode);

  const MetalAutoreleasePool pool;
  auto* pipeline_desc = MTL::RenderPipelineDescriptor::alloc()->init();
  setMTLLabel(pipeline_desc, program->label);
  pipeline_desc->setVertexFunction(program->vertex_function);
  pipeline_desc->setFragmentFunction(program->fragment_function);
  pipeline_desc->setVertexDescriptor(program->vertex_descriptor);

  const auto setColor = [&](NS::UInteger index, PixelFormat pixel_format, const ColorAttachmentDesc& color_desc) {
    auto* color = pipeline_desc->colorAttachments()->object(index);
    color->setPixelFormat(toMTLPixelFormat(pixel_format));
    color->setWriteMask(color_desc.write_enabled ? MTL::ColorWriteMaskAll : MTL::ColorWriteMaskNone);
    color->setBlendingEnabled(color_desc.blending_enabled);
    color->setSourceRGBBlendFactor(toMTLBlendFactor(color_desc.src_color_blend_factor));
    color->setDestinationRGBBlendFactor(toMTLBlendFactor(color_desc.dst_color_blend_factor));
    color->setRgbBlendOperation(toMTLBlendOp(color_desc.color_blend_op));
    color->setSourceAlphaBlendFactor(toMTLBlendFactor(color_desc.src_alpha_blend_factor));
    color->setDestinationAlphaBlendFactor(toMTLBlendFactor(color_desc.dst_alpha_blend_factor));
    color->setAlphaBlendOperation(toMTLBlendOp(color_desc.alpha_blend_op));
  };
  setColor(0, desc.color_desc.pixel_format == PixelFormat::Unknown ? PixelFormat::R8G8B8A8UnormSrgb : desc.color_desc.pixel_format,
           desc.color_desc);
  if (desc.color_desc1.pixel_format != PixelFormat::Unknown) {
    setColor(1, desc.color_desc1.pixel_format, desc.color_desc1);
  }

  if (desc.stencil_desc.pixel_format == PixelFormat::Stencil8) {
    pipeline_desc->setStencilAttachmentPixelFormat(MTL::PixelFormatStencil8);
  }

  if (desc.stencil_desc.enabled && desc.stencil_desc.pixel_format == PixelFormat::Stencil8) {
    auto* ds_desc = MTL::DepthStencilDescriptor::alloc()->init();
    auto* front = MTL::StencilDescriptor::alloc()->init();
    auto* back = MTL::StencilDescriptor::alloc()->init();
    applyMTLStencilFaceDesc(front, desc.stencil_desc.front);
    applyMTLStencilFaceDesc(back, desc.stencil_desc.back);
    ds_desc->setFrontFaceStencil(front);
    ds_desc->setBackFaceStencil(back);
    pipeline->depth_stencil_state = pimpl->device->newDepthStencilState(ds_desc);
    pipeline->stencil_enabled = pipeline->depth_stencil_state != nullptr;
    front->release();
    back->release();
    ds_desc->release();
  }

  if (!pipeline->depth_stencil_state && pimpl->default_depth_stencil_state) {
    pipeline->depth_stencil_state = pimpl->default_depth_stencil_state->retain();
  }

  NS::Error* error = nullptr;
  pipeline->pipeline = pimpl->device->newRenderPipelineState(pipeline_desc, &error);
  pipeline_desc->release();
  if (!pipeline->pipeline) {
    return nullptr;
  }
  return pipeline;
}

auto MetalDevice::createComputePipeline(ComputePipelineDesc desc) -> Arc<Pipeline> {
  auto program = DynamicCast<MetalComputeProgram>(desc.program);
  if (!program || !pimpl->device) return nullptr;
  auto pipeline = NewResource<MetalComputePipeline>();
  if (!pipeline) return nullptr;
  pipeline->program = program;
  const MetalAutoreleasePool pool;
  NS::Error* error = nullptr;
  pipeline->pipeline = pimpl->device->newComputePipelineState(program->compute_function, &error);
  if (!pipeline->pipeline) {
    return nullptr;
  }
  return pipeline;
}

auto MetalDevice::createTexture(TextureDesc desc) -> Arc<Texture> {
  auto format = toMTLPixelFormat(desc.pixel_format);
  if (!pimpl->device || format == MTL::PixelFormatInvalid || desc.size.width == 0 || desc.size.height == 0) return nullptr;
  // No more levels than the size has: Metal takes no chain past 1x1.
  uint32_t max_levels = 1;
  for (uint32_t extent = std::max(desc.size.width, desc.size.height); extent > 1; extent >>= 1) {
    max_levels++;
  }
  desc.mip_levels = std::clamp<uint32_t>(desc.mip_levels, 1, max_levels);

  const MetalAutoreleasePool pool;
  auto* texture_desc = MTL::TextureDescriptor::alloc()->init();
  texture_desc->setTextureType(MTL::TextureType2D);
  texture_desc->setPixelFormat(format);
  texture_desc->setWidth(desc.size.width);
  texture_desc->setHeight(desc.size.height);
  texture_desc->setDepth(1);
  texture_desc->setMipmapLevelCount(desc.mip_levels);
  NS::UInteger usage = MTL::TextureUsageShaderRead;
  if (desc.usage & RG_TEXTURE_USAGE_RENDER_TARGET) {
    usage |= MTL::TextureUsageRenderTarget;
  }
  if (desc.usage & RG_TEXTURE_USAGE_STORAGE) {
    usage |= MTL::TextureUsageShaderWrite;
  }
  texture_desc->setUsage(static_cast<MTL::TextureUsage>(usage));
  texture_desc->setStorageMode(MTL::StorageModePrivate);
  MTL::Texture* mtl_texture = pimpl->device->newTexture(texture_desc);
  texture_desc->release();
  if (!mtl_texture) return nullptr;

  auto texture = NewResource<MetalTexture>();
  if (!texture) {
    mtl_texture->release();
    return nullptr;
  }
  setMTLLabel(mtl_texture, desc.label);
  texture->desc = std::move(desc);
  texture->texture = mtl_texture;
  if (pimpl->default_sampler) {
    texture->default_sampler = pimpl->default_sampler->retain();
  }
  return texture;
}

auto MetalDevice::createSampler(SamplerDesc desc) -> Arc<Sampler> {
  auto sampler = NewResource<MetalSampler>();
  if (!sampler) return nullptr;
  sampler->desc = std::move(desc);
  sampler->sampler = pimpl->createSamplerState(sampler->desc);
  if (!sampler->sampler) {
    return nullptr;
  }
  return sampler;
}

auto MetalDevice::createBuffer(BufferDesc desc) -> Arc<Buffer> {
  if (!pimpl->device || desc.size == 0 || desc.usage == RG_BUFFER_USAGE_NONE) return nullptr;
  auto buffer = NewResource<MetalBuffer>();
  if (!buffer) return nullptr;
  buffer->size = desc.size;
  // Shared whatever the mode asked for: every buffer of regfx is written from the CPU
  // (copyHostBuffer, getMappedData), and a shared buffer costs nothing on unified memory.
  buffer->buffer = pimpl->device->newBuffer(desc.size, MTL::ResourceStorageModeShared);
  if (!buffer->buffer) return nullptr;
  const MetalAutoreleasePool pool;
  setMTLLabel(buffer->buffer, desc.label);
  return buffer;
}

auto MetalDevice::createFence() -> Arc<Fence> {
  return NewResource<MetalFence>();
}

auto MetalDevice::createCommandBuffer() -> Arc<CommandBuffer> {
  auto command_buffer = NewResource<MetalCommandBuffer>();
  if (!command_buffer) return nullptr;
  command_buffer->backend = pimpl;
  return command_buffer;
}

void MetalDevice::waitForAllFences(std::span<Fence*> fences, uint64_t timeout_ns) {
  // One deadline for all of them, not `timeout_ns` each.
  const auto start = std::chrono::steady_clock::now();
  for (Fence* fence : fences) {
    if (!fence) continue;
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
    const uint64_t spent = static_cast<uint64_t>(std::max<int64_t>(elapsed, 0));
    fence->wait(timeout_ns == UINT64_MAX ? UINT64_MAX : (spent < timeout_ns ? timeout_ns - spent : 0));
  }
}

} // namespace regfx

#endif
