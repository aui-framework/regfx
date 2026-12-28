#if defined(REGFX_GPU_WEBGPU)

#include <regfx/backend_webgpu.hpp>
#include <util.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__EMSCRIPTEN__)
#include <emscripten.h>
#endif

// How regfx maps onto WebGPU:
//
// - Shaders are WGSL (the `webgpu` stage of an rgsh bundle, see rgshader). A combined image
//   sampler of the other targets is a texture at its binding and a sampler at the binding +
//   SAMPLER_BINDING_OFFSET; uniform and storage buffers keep their binding. Everything is in
//   group 0.
// - A program has one bind group layout, whose buffers have dynamic offsets: the canvas binds
//   slices of one large uniform buffer, and a bind group is made once for each set of
//   resources (BindGroupCache) and reused with other offsets.
// - Buffers are written with wgpuQueueWriteBuffer, which copies the data at the time of the
//   call and orders it before the next submit: a buffer can be written again while the GPU
//   still reads what the last submit gave it. The writes of a buffer are gathered in a copy of
//   it in memory and go to the queue in one call per buffer at the submit.
// - WebGPU has no mipmap generation: generateMipmap draws each level from the one above.

namespace regfx {

namespace {

constexpr uint32_t MAX_BINDINGS = 32;
// Where the sampler of a texture is (rgshader::WEBGPU_SAMPLER_BINDING_OFFSET).
constexpr uint32_t SAMPLER_BINDING_OFFSET = 32;
// What the rows of a buffer-texture copy are pitched to (WebGPU's bytesPerRow alignment).
constexpr uint32_t ROW_ALIGNMENT = 256;
// Vertex buffer slots: the per-vertex data, then the per-instance data.
constexpr uint32_t GEOMETRY_SLOT = 0;
constexpr uint32_t INSTANCE_SLOT = 1;
// Bind groups kept before the cache starts over.
constexpr size_t BIND_GROUP_CACHE_LIMIT = 4096;

auto toStringView(std::string_view text) -> WGPUStringView {
  return {text.empty() ? nullptr : text.data(), text.size()};
}

auto fromStringView(WGPUStringView view) -> std::string {
  if (!view.data) return {};
  if (view.length == WGPU_STRLEN) return view.data;
  return {view.data, view.length};
}

/// Every object of this backend that can be in a bind group has an id that is never used again,
/// so that a bind group made for one that is gone cannot be taken for one made later at the
/// same address.
auto nextObjectId() -> uint64_t {
  static std::atomic<uint64_t> next {1};
  return next.fetch_add(1, std::memory_order_relaxed);
}

auto toWGPUTextureFormat(PixelFormat pf) -> WGPUTextureFormat {
  switch (pf) {
    case PixelFormat::Stencil8: return WGPUTextureFormat_Stencil8;
    case PixelFormat::R8Unorm: return WGPUTextureFormat_R8Unorm;
    case PixelFormat::R16Unorm: return WGPUTextureFormat_R16Unorm;
    case PixelFormat::R8G8Unorm: return WGPUTextureFormat_RG8Unorm;
    case PixelFormat::R16G16Unorm: return WGPUTextureFormat_RG16Unorm;
    case PixelFormat::R16G16Uint: return WGPUTextureFormat_RG16Uint;
    case PixelFormat::R8G8B8A8Unorm: return WGPUTextureFormat_RGBA8Unorm;
    case PixelFormat::R8G8B8A8UnormSrgb: return WGPUTextureFormat_RGBA8UnormSrgb;
    case PixelFormat::B8G8R8A8Unorm: return WGPUTextureFormat_BGRA8Unorm;
    case PixelFormat::B8G8R8A8UnormSrgb: return WGPUTextureFormat_BGRA8UnormSrgb;
    case PixelFormat::R10G10B10A2Unorm: return WGPUTextureFormat_RGB10A2Unorm;
    case PixelFormat::R16G16B16A16Unorm: return WGPUTextureFormat_RGBA16Unorm;
    case PixelFormat::R16G16B16A16Uint: return WGPUTextureFormat_RGBA16Uint;
    case PixelFormat::R16G16B16A16Float: return WGPUTextureFormat_RGBA16Float;
    case PixelFormat::R32G32B32A32Float: return WGPUTextureFormat_RGBA32Float;
    // B10G10R10A2 has no WebGPU format.
    default: return WGPUTextureFormat_Undefined;
  }
}

auto fromWGPUTextureFormat(WGPUTextureFormat format) -> PixelFormat {
  switch (format) {
    case WGPUTextureFormat_Stencil8: return PixelFormat::Stencil8;
    case WGPUTextureFormat_R8Unorm: return PixelFormat::R8Unorm;
    case WGPUTextureFormat_R16Unorm: return PixelFormat::R16Unorm;
    case WGPUTextureFormat_RG8Unorm: return PixelFormat::R8G8Unorm;
    case WGPUTextureFormat_RG16Unorm: return PixelFormat::R16G16Unorm;
    case WGPUTextureFormat_RG16Uint: return PixelFormat::R16G16Uint;
    case WGPUTextureFormat_RGBA8Unorm: return PixelFormat::R8G8B8A8Unorm;
    case WGPUTextureFormat_RGBA8UnormSrgb: return PixelFormat::R8G8B8A8UnormSrgb;
    case WGPUTextureFormat_BGRA8Unorm: return PixelFormat::B8G8R8A8Unorm;
    case WGPUTextureFormat_BGRA8UnormSrgb: return PixelFormat::B8G8R8A8UnormSrgb;
    case WGPUTextureFormat_RGB10A2Unorm: return PixelFormat::R10G10B10A2Unorm;
    case WGPUTextureFormat_RGBA16Unorm: return PixelFormat::R16G16B16A16Unorm;
    case WGPUTextureFormat_RGBA16Uint: return PixelFormat::R16G16B16A16Uint;
    case WGPUTextureFormat_RGBA16Float: return PixelFormat::R16G16B16A16Float;
    case WGPUTextureFormat_RGBA32Float: return PixelFormat::R32G32B32A32Float;
    default: return PixelFormat::Unknown;
  }
}

/// Formats that only a device with TextureFormatsTier1 has.
auto isTier1Format(PixelFormat pf) -> bool {
  return pf == PixelFormat::R16Unorm || pf == PixelFormat::R16G16Unorm || pf == PixelFormat::R16G16B16A16Unorm;
}

/// Formats sampled as integers: they are not filtered and cannot be drawn into with blending.
auto isIntegerFormat(PixelFormat pf) -> bool {
  return pf == PixelFormat::R16G16Uint || pf == PixelFormat::R16G16B16A16Uint;
}

auto toWGPUVertexFormat(VertexFormat format) -> WGPUVertexFormat {
  switch (format) {
    case VertexFormat::Float: return WGPUVertexFormat_Float32;
    case VertexFormat::Float2: return WGPUVertexFormat_Float32x2;
    case VertexFormat::Float3: return WGPUVertexFormat_Float32x3;
    case VertexFormat::Float4: return WGPUVertexFormat_Float32x4;
    case VertexFormat::Int: return WGPUVertexFormat_Sint32;
    case VertexFormat::Int2: return WGPUVertexFormat_Sint32x2;
    case VertexFormat::Int3: return WGPUVertexFormat_Sint32x3;
    case VertexFormat::Int4: return WGPUVertexFormat_Sint32x4;
    case VertexFormat::UInt: return WGPUVertexFormat_Uint32;
    case VertexFormat::UInt2: return WGPUVertexFormat_Uint32x2;
    case VertexFormat::UInt3: return WGPUVertexFormat_Uint32x3;
    case VertexFormat::UInt4: return WGPUVertexFormat_Uint32x4;
  }
  return WGPUVertexFormat_Float32;
}

auto toWGPUBlendFactor(BlendFactor factor) -> WGPUBlendFactor {
  switch (factor) {
    case BlendFactor::Zero: return WGPUBlendFactor_Zero;
    case BlendFactor::One: return WGPUBlendFactor_One;
    case BlendFactor::SrcColor: return WGPUBlendFactor_Src;
    case BlendFactor::OneMinusSrcColor: return WGPUBlendFactor_OneMinusSrc;
    case BlendFactor::DstColor: return WGPUBlendFactor_Dst;
    case BlendFactor::OneMinusDstColor: return WGPUBlendFactor_OneMinusDst;
    case BlendFactor::SrcAlpha: return WGPUBlendFactor_SrcAlpha;
    case BlendFactor::OneMinusSrcAlpha: return WGPUBlendFactor_OneMinusSrcAlpha;
    case BlendFactor::DstAlpha: return WGPUBlendFactor_DstAlpha;
    case BlendFactor::OneMinusDstAlpha: return WGPUBlendFactor_OneMinusDstAlpha;
    // WebGPU has one blend constant, a color: its alpha is what the *Alpha factors would use.
    case BlendFactor::ConstantColor:
    case BlendFactor::ConstantAlpha: return WGPUBlendFactor_Constant;
    case BlendFactor::OneMinusConstantColor:
    case BlendFactor::OneMinusConstantAlpha: return WGPUBlendFactor_OneMinusConstant;
    case BlendFactor::SrcAlphaSaturate: return WGPUBlendFactor_SrcAlphaSaturated;
    case BlendFactor::Src1Color: return WGPUBlendFactor_Src1;
    case BlendFactor::OneMinusSrc1Color: return WGPUBlendFactor_OneMinusSrc1;
    case BlendFactor::Src1Alpha: return WGPUBlendFactor_Src1Alpha;
    case BlendFactor::OneMinusSrc1Alpha: return WGPUBlendFactor_OneMinusSrc1Alpha;
  }
  return WGPUBlendFactor_One;
}

auto toWGPUBlendOp(BlendOp op) -> WGPUBlendOperation {
  switch (op) {
    case BlendOp::Add: return WGPUBlendOperation_Add;
    case BlendOp::Subtract: return WGPUBlendOperation_Subtract;
    case BlendOp::ReverseSubtract: return WGPUBlendOperation_ReverseSubtract;
    case BlendOp::Min: return WGPUBlendOperation_Min;
    case BlendOp::Max: return WGPUBlendOperation_Max;
  }
  return WGPUBlendOperation_Add;
}

auto toWGPUBlendComponent(BlendFactor src, BlendOp op, BlendFactor dst) -> WGPUBlendComponent {
  WGPUBlendComponent component {};
  component.operation = toWGPUBlendOp(op);
  // Min and max take no factors; WebGPU wants them to be one.
  const bool min_max = op == BlendOp::Min || op == BlendOp::Max;
  component.srcFactor = min_max ? WGPUBlendFactor_One : toWGPUBlendFactor(src);
  component.dstFactor = min_max ? WGPUBlendFactor_One : toWGPUBlendFactor(dst);
  return component;
}

auto toWGPUCompareFunction(CompareFunc func) -> WGPUCompareFunction {
  switch (func) {
    case CompareFunc::Never: return WGPUCompareFunction_Never;
    case CompareFunc::Less: return WGPUCompareFunction_Less;
    case CompareFunc::Equal: return WGPUCompareFunction_Equal;
    case CompareFunc::LessEqual: return WGPUCompareFunction_LessEqual;
    case CompareFunc::Greater: return WGPUCompareFunction_Greater;
    case CompareFunc::NotEqual: return WGPUCompareFunction_NotEqual;
    case CompareFunc::GreaterEqual: return WGPUCompareFunction_GreaterEqual;
    case CompareFunc::Always: return WGPUCompareFunction_Always;
  }
  return WGPUCompareFunction_Always;
}

auto toWGPUStencilOp(StencilOp op) -> WGPUStencilOperation {
  switch (op) {
    case StencilOp::Keep: return WGPUStencilOperation_Keep;
    case StencilOp::Zero: return WGPUStencilOperation_Zero;
    case StencilOp::Replace: return WGPUStencilOperation_Replace;
    case StencilOp::IncrementClamp: return WGPUStencilOperation_IncrementClamp;
    case StencilOp::DecrementClamp: return WGPUStencilOperation_DecrementClamp;
    case StencilOp::Invert: return WGPUStencilOperation_Invert;
    case StencilOp::IncrementWrap: return WGPUStencilOperation_IncrementWrap;
    case StencilOp::DecrementWrap: return WGPUStencilOperation_DecrementWrap;
  }
  return WGPUStencilOperation_Keep;
}

auto toWGPUStencilFace(const StencilFaceDesc& desc) -> WGPUStencilFaceState {
  WGPUStencilFaceState face {};
  face.compare = toWGPUCompareFunction(desc.compare_func);
  face.failOp = toWGPUStencilOp(desc.stencil_fail_op);
  face.depthFailOp = toWGPUStencilOp(desc.depth_fail_op);
  face.passOp = toWGPUStencilOp(desc.pass_op);
  return face;
}

auto toWGPUFilter(FilterMode mode) -> WGPUFilterMode {
  return mode == FilterMode::Nearest ? WGPUFilterMode_Nearest : WGPUFilterMode_Linear;
}

auto toWGPUAddressMode(WrapMode mode) -> WGPUAddressMode {
  switch (mode) {
    case WrapMode::Repeat: return WGPUAddressMode_Repeat;
    case WrapMode::MirrorRepeat: return WGPUAddressMode_MirrorRepeat;
    case WrapMode::ClampToEdge: return WGPUAddressMode_ClampToEdge;
  }
  return WGPUAddressMode_ClampToEdge;
}

auto toWGPUShaderStages(ShaderVisibility visibility) -> WGPUShaderStage {
  switch (visibility) {
    case ShaderVisibility::VERTEX: return WGPUShaderStage_Vertex;
    case ShaderVisibility::FRAGMENT: return WGPUShaderStage_Fragment;
    case ShaderVisibility::COMPUTE: return WGPUShaderStage_Compute;
    case ShaderVisibility::ALL: return WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
  }
  return WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
}

// --- What the WGSL of a program declares ------------------------------------------------------

/// The kind of a resource variable of WGSL, as far as a bind group layout has to know it.
enum class WgslResource : uint8_t {
  Unknown,
  Uniform,
  StorageRead,
  StorageReadWrite,
  TextureFloat,
  TextureUint,
  TextureSint,
  TextureDepth,
  Sampler,
  SamplerComparison,
};

/// The resource variables of a WGSL module by binding (group 0). A binding layout has to agree
/// with the shader on what reflection does not record: whether a texture holds floats or
/// integers, whether a storage buffer is written.
auto parseWgslResources(std::string_view wgsl) -> std::unordered_map<uint32_t, WgslResource> {
  std::unordered_map<uint32_t, WgslResource> result;
  const auto skipSpace = [&](size_t i) {
    while (i < wgsl.size() && (wgsl[i] == ' ' || wgsl[i] == '\t' || wgsl[i] == '\n' || wgsl[i] == '\r')) i++;
    return i;
  };
  constexpr std::string_view BINDING = "@binding(";
  for (size_t at = wgsl.find(BINDING); at != std::string_view::npos; at = wgsl.find(BINDING, at + 1)) {
    size_t i = at + BINDING.size();
    uint32_t binding = 0;
    bool digits = false;
    while (i < wgsl.size() && wgsl[i] >= '0' && wgsl[i] <= '9') {
      binding = binding * 10 + static_cast<uint32_t>(wgsl[i] - '0');
      digits = true;
      i++;
    }
    if (!digits) continue;
    const size_t var = wgsl.find("var", i);
    const size_t end = wgsl.find(';', i);
    if (var == std::string_view::npos || end == std::string_view::npos || var > end) continue;
    i = skipSpace(var + 3);
    std::string_view address_space;
    if (i < wgsl.size() && wgsl[i] == '<') {
      const size_t close = wgsl.find('>', i);
      if (close == std::string_view::npos || close > end) continue;
      address_space = wgsl.substr(i + 1, close - i - 1);
      i = close + 1;
    }
    const size_t colon = wgsl.find(':', i);
    if (colon == std::string_view::npos || colon > end) continue;
    const size_t type_begin = skipSpace(colon + 1);
    const std::string_view type = wgsl.substr(type_begin, end - type_begin);

    WgslResource kind = WgslResource::Unknown;
    if (address_space.starts_with("uniform")) {
      kind = WgslResource::Uniform;
    } else if (address_space.starts_with("storage")) {
      kind = address_space.find("read_write") != std::string_view::npos ? WgslResource::StorageReadWrite : WgslResource::StorageRead;
    } else if (type.starts_with("sampler_comparison")) {
      kind = WgslResource::SamplerComparison;
    } else if (type.starts_with("sampler")) {
      kind = WgslResource::Sampler;
    } else if (type.starts_with("texture_depth")) {
      kind = WgslResource::TextureDepth;
    } else if (type.starts_with("texture_")) {
      if (type.find("<u32") != std::string_view::npos) {
        kind = WgslResource::TextureUint;
      } else if (type.find("<i32") != std::string_view::npos) {
        kind = WgslResource::TextureSint;
      } else {
        kind = WgslResource::TextureFloat;
      }
    }
    result[binding] = kind;
  }
  return result;
}

// --- Objects ----------------------------------------------------------------------------------

class WebGPUDevicePrivateBase;

/// What waits for the GPU: a submit, a map of a buffer, an error scope. Set from a callback,
/// which may run on another thread (WGPUCallbackMode_AllowSpontaneous) and after whatever
/// waited for it is gone.
struct WebGPUSignal {
  std::atomic<bool> done {false};
  std::atomic<bool> ok {true};
  std::string message;
};

} // namespace

class WebGPUTexture;
class WebGPUSampler;
class WebGPUBuffer;
class WebGPUProgram;
class WebGPUPipeline;
class WebGPUComputeProgram;
class WebGPUComputePipeline;

/// An entry of a bind group layout of a program: a regfx binding as WebGPU has it.
struct WebGPUBindingSlot {
  enum class Kind : uint8_t { Uniform, Storage, Texture, Sampler };
  uint32_t wgpu_binding = 0; // where it is in the layout
  uint8_t binding = 0;       // the regfx binding it takes its resource from
  Kind kind = Kind::Uniform;
  uint64_t size = 0;         // of a buffer slice
  WGPUTextureSampleType sample_type = WGPUTextureSampleType_Float;
};

class WebGPUDevicePrivate {
public:
  WebGPUDevice* owner = nullptr;
  WGPUInstance instance = nullptr;
  WGPUAdapter adapter = nullptr;
  WGPUDevice device = nullptr;
  WGPUQueue queue = nullptr;
  void (*poll)(void*, WGPUDevice, bool) = nullptr;
  void* poll_context = nullptr;
  WGPULimits limits = WGPU_LIMITS_INIT;
  bool dual_source_blending = false;
  bool tier1_formats = false;
  bool float32_filterable = false;
  std::string device_name;

  class Queue final : public regfx::Queue {
  public:
    WebGPUDevicePrivate* backend = nullptr;
    void submit(CommandBuffer* command_buffer, Fence* fence) final;
    void waitIdle() final;
  } graphics_queue;

  // Buffers written since the last submit (see WebGPUBuffer::copyHostBuffer).
  std::mutex dirty_mutex;
  std::unordered_set<WebGPUBuffer*> dirty_buffers;

  // Bind groups by the resources in them: [program id, resource id of each slot].
  struct KeyHash {
    auto operator()(const std::vector<uint64_t>& key) const noexcept -> size_t {
      uint64_t hash = 1469598103934665603ull;
      for (uint64_t v : key) {
        hash = (hash ^ v) * 1099511628211ull;
      }
      return static_cast<size_t>(hash);
    }
  };
  std::mutex bind_group_mutex;
  std::unordered_map<std::vector<uint64_t>, WGPUBindGroup, KeyHash> bind_groups;
  // Ids of objects that are gone: the bind groups that hold them go at the next lookup.
  std::unordered_set<uint64_t> dead_ids;

  // Stand-ins for a binding that nothing was bound to: WebGPU takes no bind group with a hole.
  Arc<WebGPUTexture> dummy_float_texture;
  Arc<WebGPUTexture> dummy_uint_texture;
  Arc<WebGPUTexture> dummy_sint_texture;
  Arc<WebGPUBuffer> dummy_buffer;
  Arc<WebGPUSampler> default_sampler;

  // Mipmaps: a pipeline that draws a level from the one above, per format.
  WGPUShaderModule mip_module = nullptr;
  WGPUBindGroupLayout mip_bind_group_layout = nullptr;
  WGPUPipelineLayout mip_pipeline_layout = nullptr;
  WGPUSampler mip_sampler = nullptr;
  std::unordered_map<uint32_t, WGPURenderPipeline> mip_pipelines;

  ~WebGPUDevicePrivate();

  void flushDirtyBuffers();
  void forget(uint64_t id) {
    const std::lock_guard lock(bind_group_mutex);
    if (!bind_groups.empty()) dead_ids.insert(id);
  }
  auto bindGroup(WGPUBindGroupLayout layout, std::span<const WebGPUBindingSlot> slots, uint64_t program_id,
                 std::span<const WGPUBindGroupEntry> entries, std::span<const uint64_t> ids) -> WGPUBindGroup;

  /// Runs until `done` is set or `timeout_ns` passed, polling the device. False if it was not
  /// set: the timeout passed, or nothing may block here (the browser without ASYNCIFY).
  auto wait(const std::atomic<bool>& done, uint64_t timeout_ns, WGPUFuture future = {0}) -> bool;
  /// Whether a wait can block at all.
  auto canBlock() const -> bool;

  /// Runs `make` in an error scope and reports what went wrong to `callback`; false then.
  template<class F>
  auto checked(const ErrorCallback& callback, std::string_view what, F&& make) -> bool;

  auto createMipPipeline(WGPUTextureFormat format) -> WGPURenderPipeline;
  void generateMipmaps(WGPUCommandEncoder encoder, WebGPUTexture& texture);

  static void report(const ErrorCallback& callback, const std::string& message) {
    if (callback.proc) {
      callback.proc(callback.context, message);
    }
  }
};

class WebGPUTexture final : public Texture {
public:
  WebGPUDevicePrivate* backend = nullptr;
  uint64_t id = nextObjectId();
  TextureDesc desc;
  WGPUTexture texture = nullptr;
  WGPUTextureView view = nullptr;        // every level, to sample
  WGPUTextureView target_view = nullptr; // level 0 alone, to draw into
  WGPUTextureFormat format = WGPUTextureFormat_Undefined;
  bool renderable = false;

  ~WebGPUTexture() override {
    if (backend) backend->forget(id);
    if (target_view && target_view != view) wgpuTextureViewRelease(target_view);
    if (view) wgpuTextureViewRelease(view);
    if (texture) wgpuTextureRelease(texture);
  }

  auto getDesc() const -> const TextureDesc& final { return desc; }

  /// Makes the views of `texture`.
  auto makeViews() -> bool {
    WGPUTextureViewDescriptor view_desc = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
    view_desc.dimension = WGPUTextureViewDimension_2D;
    view_desc.mipLevelCount = std::max(desc.mip_levels, 1u);
    view = wgpuTextureCreateView(texture, &view_desc);
    if (!view) return false;
    if (desc.mip_levels <= 1) {
      target_view = view;
    } else if (renderable) {
      view_desc.mipLevelCount = 1;
      target_view = wgpuTextureCreateView(texture, &view_desc);
    }
    return true;
  }

  auto levelView(uint32_t level) const -> WGPUTextureView {
    WGPUTextureViewDescriptor view_desc = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
    view_desc.dimension = WGPUTextureViewDimension_2D;
    view_desc.baseMipLevel = level;
    view_desc.mipLevelCount = 1;
    return wgpuTextureCreateView(texture, &view_desc);
  }
};

class WebGPUSampler final : public Sampler {
public:
  WebGPUDevicePrivate* backend = nullptr;
  uint64_t id = nextObjectId();
  SamplerDesc desc;
  WGPUSampler sampler = nullptr;

  ~WebGPUSampler() override {
    if (backend) backend->forget(id);
    if (sampler) wgpuSamplerRelease(sampler);
  }

  auto getDesc() const -> const SamplerDesc& final { return desc; }
};

class WebGPUBuffer final : public Buffer {
public:
  WebGPUDevicePrivate* backend = nullptr;
  uint64_t id = nextObjectId();
  WGPUBuffer buffer = nullptr;
  size_t size = 0;     // asked for
  size_t gpu_size = 0; // a multiple of 4, as WebGPU's copies are
  // What the buffer holds, as the CPU wrote it: a write of WebGPU is a multiple of 4 bytes at a
  // multiple of 4, so an unaligned one takes the bytes around it from here.
  std::vector<uint8_t> shadow;
  // The part written since the last flush, [dirty_begin, dirty_end).
  size_t dirty_begin = SIZE_MAX;
  size_t dirty_end = 0;

  ~WebGPUBuffer() override {
    if (backend) {
      {
        const std::lock_guard lock(backend->dirty_mutex);
        backend->dirty_buffers.erase(this);
      }
      backend->forget(id);
    }
    if (buffer) wgpuBufferRelease(buffer);
  }

  void copyHostBuffer(size_t offset, ByteView data) final {
    RG_CHECK(buffer);
    RG_CHECK(offset + data.size() <= size);
    if (!buffer || data.empty() || offset > size || data.size() > size - offset) return;
    std::memcpy(shadow.data() + offset, data.data(), data.size());
    const std::lock_guard lock(backend->dirty_mutex);
    dirty_begin = std::min(dirty_begin, offset);
    dirty_end = std::max(dirty_end, offset + data.size());
    backend->dirty_buffers.insert(this);
  }

  /// Hands what was written since the last flush to the queue. Under the device's dirty_mutex.
  void flush(WGPUQueue queue) {
    if (dirty_begin >= dirty_end) return;
    const size_t begin = dirty_begin & ~size_t {3};
    const size_t end = std::min(alignUp(dirty_end, 4), gpu_size);
    wgpuQueueWriteBuffer(queue, buffer, begin, shadow.data() + begin, end - begin);
    dirty_begin = SIZE_MAX;
    dirty_end = 0;
  }
};

class WebGPUProgram final : public Program {
public:
  uint64_t id = nextObjectId();
  WGPUShaderModule vertex_module = nullptr;
  WGPUShaderModule fragment_module = nullptr;
  std::string vertex_entrypoint;
  std::string fragment_entrypoint;
  std::string label;
  WGPUBindGroupLayout bind_group_layout = nullptr;
  WGPUPipelineLayout pipeline_layout = nullptr;
  std::vector<WebGPUBindingSlot> slots; // in the order of their WebGPU binding
  uint32_t dynamic_offset_count = 0;
  // Vertex buffer layouts: the attributes of each slot, and the slots there are.
  std::vector<WGPUVertexAttribute> geometry_attributes;
  std::vector<WGPUVertexAttribute> instance_attributes;
  uint32_t geometry_stride = 0;
  uint32_t instance_stride = 0;
  int32_t geometry_slot = -1;
  int32_t instance_slot = -1;

  ~WebGPUProgram() override {
    if (pipeline_layout) wgpuPipelineLayoutRelease(pipeline_layout);
    if (bind_group_layout) wgpuBindGroupLayoutRelease(bind_group_layout);
    if (vertex_module) wgpuShaderModuleRelease(vertex_module);
    if (fragment_module) wgpuShaderModuleRelease(fragment_module);
  }
};

class WebGPUPipeline final : public Pipeline {
public:
  WebGPUDevicePrivate* backend = nullptr;
  Arc<WebGPUProgram> program;
  RenderPipelineDesc desc;
  WGPURenderPipeline pipeline = nullptr;
  // A strip drawn with indices needs the index format in the pipeline: made when first drawn.
  WGPURenderPipeline strip_pipelines[2] = {nullptr, nullptr}; // UInt16, UInt32
  bool stencil_enabled = false;

  ~WebGPUPipeline() override {
    if (pipeline) wgpuRenderPipelineRelease(pipeline);
    for (WGPURenderPipeline strip : strip_pipelines) {
      if (strip) wgpuRenderPipelineRelease(strip);
    }
  }

  auto handle(IndexType index_type) -> WGPURenderPipeline;
};

class WebGPUComputeProgram final : public Program {
public:
  uint64_t id = nextObjectId();
  WGPUShaderModule module = nullptr;
  std::string entrypoint;
  WGPUBindGroupLayout bind_group_layout = nullptr;
  WGPUPipelineLayout pipeline_layout = nullptr;
  std::vector<WebGPUBindingSlot> slots;
  uint32_t dynamic_offset_count = 0;

  ~WebGPUComputeProgram() override {
    if (pipeline_layout) wgpuPipelineLayoutRelease(pipeline_layout);
    if (bind_group_layout) wgpuBindGroupLayoutRelease(bind_group_layout);
    if (module) wgpuShaderModuleRelease(module);
  }
};

class WebGPUComputePipeline final : public Pipeline {
public:
  Arc<WebGPUComputeProgram> program;
  WGPUComputePipeline pipeline = nullptr;

  ~WebGPUComputePipeline() override {
    if (pipeline) wgpuComputePipelineRelease(pipeline);
  }
};

class WebGPUFence final : public Fence {
public:
  WebGPUDevicePrivate* backend = nullptr;
  // Null until the fence is submitted, and again after reset(): nothing to wait for.
  std::shared_ptr<WebGPUSignal> signal;
  WGPUFuture future = {0};

  void wait(uint64_t timeout_ns) final {
    const std::shared_ptr<WebGPUSignal> current = signal;
    if (!current) return;
    backend->wait(current->done, timeout_ns, future);
  }

  void reset() final {
    signal = nullptr;
    future = {0};
  }

  auto isSignaled() -> bool final {
    if (!signal) return false;
    if (!signal->done.load(std::memory_order_acquire)) {
      if (backend->poll) {
        // wgpu-native runs its callbacks only when the device is polled.
        backend->poll(backend->poll_context, backend->device, false);
      } else if (backend->instance) {
        // Callbacks of AllowSpontaneous may wait for the events of the instance to be processed.
        wgpuInstanceProcessEvents(backend->instance);
      }
    }
    return signal->done.load(std::memory_order_acquire);
  }
};

// --- Bindings: what a pass has bound, made into a bind group ---------------------------------

/// The resources bound to the slots of a program, the bind group made of them and its offsets.
struct WebGPUBindState {
  std::array<WebGPUTexture*, MAX_BINDINGS> textures {};
  std::array<WebGPUSampler*, MAX_BINDINGS> samplers {};
  std::array<BufferView, MAX_BINDINGS> buffers {};
  // What the encoder has.
  WGPUBindGroup applied_group = nullptr;
  std::vector<uint32_t> applied_offsets;
  bool dirty = true;

  void reset() {
    textures.fill(nullptr);
    samplers.fill(nullptr);
    for (BufferView& view : buffers) {
      view = {};
    }
    applied_group = nullptr;
    applied_offsets.clear();
    dirty = true;
  }

  /// The bind group for `slots` and its dynamic offsets; null if there are no slots.
  auto resolve(WebGPUDevicePrivate& backend, WGPUBindGroupLayout layout, uint64_t program_id, std::span<const WebGPUBindingSlot> slots,
               std::vector<uint32_t>& offsets) -> WGPUBindGroup {
    offsets.clear();
    if (slots.empty()) return nullptr;
    StaticVector<WGPUBindGroupEntry, MAX_BINDINGS * 2> entries;
    StaticVector<uint64_t, MAX_BINDINGS * 2> ids;
    for (const WebGPUBindingSlot& slot : slots) {
      WGPUBindGroupEntry entry {};
      entry.binding = slot.wgpu_binding;
      switch (slot.kind) {
        case WebGPUBindingSlot::Kind::Uniform:
        case WebGPUBindingSlot::Kind::Storage: {
          const BufferView& view = buffers[slot.binding];
          auto* buffer = static_cast<WebGPUBuffer*>(view.buffer.get());
          uint32_t offset = 0;
          if (!buffer || buffer->gpu_size < slot.size) {
            buffer = backend.dummy_buffer.get();
          } else {
            offset = static_cast<uint32_t>(std::min<uint64_t>(view.range.offset, buffer->gpu_size - slot.size));
          }
          entry.buffer = buffer->buffer;
          entry.offset = 0;
          entry.size = slot.size;
          offsets.push_back(offset);
          ids.push_back(buffer->id);
          break;
        }
        case WebGPUBindingSlot::Kind::Texture: {
          WebGPUTexture* texture = textures[slot.binding];
          if (!texture || !texture->view) {
            texture = slot.sample_type == WGPUTextureSampleType_Uint   ? backend.dummy_uint_texture.get()
                      : slot.sample_type == WGPUTextureSampleType_Sint ? backend.dummy_sint_texture.get()
                                                                       : backend.dummy_float_texture.get();
          }
          entry.textureView = texture->view;
          ids.push_back(texture->id);
          break;
        }
        case WebGPUBindingSlot::Kind::Sampler: {
          WebGPUSampler* sampler = samplers[slot.binding];
          if (!sampler) {
            sampler = backend.default_sampler.get();
          }
          entry.sampler = sampler->sampler;
          ids.push_back(sampler->id);
          break;
        }
      }
      entries.push_back(entry);
    }
    return backend.bindGroup(layout, slots, program_id, entries, ids);
  }
};

class WebGPURenderPassEncoder;
class WebGPUBlitPassEncoder;
class WebGPUComputePassEncoder;

class WebGPUCommandBuffer final : public CommandBuffer {
public:
  WebGPUDevicePrivate* backend = nullptr;
  WGPUCommandEncoder encoder = nullptr;
  WGPURenderPassEncoder render_pass = nullptr;
  WGPUComputePassEncoder compute_pass = nullptr;
  std::vector<UniquePtr<WebGPURenderPassEncoder>> render_pass_pool;
  std::vector<UniquePtr<WebGPUBlitPassEncoder>> blit_pass_pool;
  std::vector<UniquePtr<WebGPUComputePassEncoder>> compute_pass_pool;

  ~WebGPUCommandBuffer() override { reset(); }

  void begin() final;
  void end() final {}
  void reset() final;
  auto beginRenderPass(RenderPassDesc desc) -> RenderPassEncoder* final;
  void endRenderPass(RenderPassEncoder* render_pass) final;
  auto beginBlitPass() -> BlitPassEncoder* final;
  void endBlitPass(BlitPassEncoder* blit_pass) final;
  auto beginComputePass() -> ComputePassEncoder* final;
  void endComputePass(ComputePassEncoder* compute_pass) final;

  void endPasses() {
    if (render_pass) {
      wgpuRenderPassEncoderEnd(render_pass);
      wgpuRenderPassEncoderRelease(render_pass);
      render_pass = nullptr;
    }
    if (compute_pass) {
      wgpuComputePassEncoderEnd(compute_pass);
      wgpuComputePassEncoderRelease(compute_pass);
      compute_pass = nullptr;
    }
  }
};

class WebGPURenderPassEncoder final : public RenderPassEncoder {
public:
  WebGPUCommandBuffer& command_buffer;
  Arc<WebGPUPipeline> pipeline;
  uint32_t element_count = 0;
  uint32_t instance_count = 0;
  IndexType index_type = IndexType::None;
  BufferView vertex_buffer;
  BufferView index_buffer;
  BufferView instance_buffer;
  WebGPUBindState bindings;
  uint32_t target_width = 0;
  uint32_t target_height = 0;
  uint32_t stencil_reference = 0;

  // What the WebGPU encoder has, so that a draw sends only what changed.
  WGPURenderPipeline applied_pipeline = nullptr;
  struct AppliedBuffer {
    WGPUBuffer buffer = nullptr;
    uint64_t offset = 0;
  };
  AppliedBuffer applied_vertex[2];
  AppliedBuffer applied_index;
  IndexType applied_index_type = IndexType::None;
  std::vector<uint32_t> offsets; // scratch

  explicit WebGPURenderPassEncoder(WebGPUCommandBuffer& command_buffer_in) : command_buffer(command_buffer_in) { resetState(); }

  void resetState() {
    pipeline = nullptr;
    element_count = 0;
    instance_count = 0;
    index_type = IndexType::None;
    vertex_buffer = {};
    index_buffer = {};
    instance_buffer = {};
    bindings.reset();
    target_width = 0;
    target_height = 0;
    stencil_reference = 0;
    applied_pipeline = nullptr;
    applied_vertex[0] = applied_vertex[1] = {};
    applied_index = {};
    applied_index_type = IndexType::None;
  }

  void setPipeline(const Arc<Pipeline>& pipeline_ptr) final {
    if (pipeline.get() == pipeline_ptr.get()) return;
    pipeline = DynamicCast<WebGPUPipeline>(pipeline_ptr);
    // Another program may lay its bindings out otherwise.
    bindings.dirty = true;
  }

  void setViewport(Viewport viewport) final {
    if (!command_buffer.render_pass) return;
    wgpuRenderPassEncoderSetViewport(command_buffer.render_pass, static_cast<float>(viewport.x), static_cast<float>(viewport.y),
                                     static_cast<float>(viewport.width), static_cast<float>(viewport.height), 0.0f, 1.0f);
  }

  void setScissor(Scissor scissor) final {
    if (!command_buffer.render_pass) return;
    // WebGPU takes no scissor that reaches outside of the attachment; an empty one it does.
    const uint32_t x = std::min<uint32_t>(scissor.x, target_width);
    const uint32_t y = std::min<uint32_t>(scissor.y, target_height);
    const uint32_t width = std::min<uint32_t>(scissor.width, target_width - x);
    const uint32_t height = std::min<uint32_t>(scissor.height, target_height - y);
    wgpuRenderPassEncoderSetScissorRect(command_buffer.render_pass, x, y, width, height);
  }

  void setElementCount(uint32_t count) final { element_count = count; }
  void setInstanceCount(uint32_t count) final { instance_count = count; }
  void setIndexType(IndexType type) final { index_type = type; }
  void setVertexBuffer(BufferView view) final { vertex_buffer = std::move(view); }
  void setIndexBuffer(BufferView view) final { index_buffer = std::move(view); }
  void setInstanceBuffer(BufferView view) final { instance_buffer = std::move(view); }

  void bindTexture(uint8_t binding, const Arc<Texture>& texture_ptr) final {
    RG_CHECK(binding < MAX_BINDINGS);
    if (binding >= MAX_BINDINGS) return;
    auto* texture = DynamicCast<WebGPUTexture>(texture_ptr.get());
    if (bindings.textures[binding] != texture) {
      bindings.textures[binding] = texture;
      bindings.dirty = true;
    }
  }

  void bindSampler(uint8_t binding, const Arc<Sampler>& sampler_ptr) final {
    RG_CHECK(binding < MAX_BINDINGS);
    if (binding >= MAX_BINDINGS) return;
    auto* sampler = DynamicCast<WebGPUSampler>(sampler_ptr.get());
    if (bindings.samplers[binding] != sampler) {
      bindings.samplers[binding] = sampler;
      bindings.dirty = true;
    }
  }

  void bindUniform(uint8_t binding, BufferView view) final {
    RG_CHECK(binding < MAX_BINDINGS);
    if (binding >= MAX_BINDINGS) return;
    BufferView& bound = bindings.buffers[binding];
    if (bound.buffer != view.buffer || bound.range.offset != view.range.offset) {
      bound = std::move(view);
      bindings.dirty = true;
    }
  }

  void setStencilReference(uint32_t reference) final {
    stencil_reference = reference;
    if (command_buffer.render_pass) {
      wgpuRenderPassEncoderSetStencilReference(command_buffer.render_pass, reference);
    }
  }

  void applyVertexBuffer(int32_t slot, const BufferView& view) {
    if (slot < 0 || !view.buffer) return;
    auto* buffer = static_cast<WebGPUBuffer*>(view.buffer.get());
    AppliedBuffer& applied = applied_vertex[slot];
    if (applied.buffer == buffer->buffer && applied.offset == view.range.offset) return;
    applied = {buffer->buffer, view.range.offset};
    wgpuRenderPassEncoderSetVertexBuffer(command_buffer.render_pass, static_cast<uint32_t>(slot), buffer->buffer, view.range.offset,
                                         buffer->gpu_size - view.range.offset);
  }

  void draw() final {
    RG_CHECK(pipeline);
    WGPURenderPassEncoder pass = command_buffer.render_pass;
    if (!pipeline || !pass || element_count == 0) return;
    WGPURenderPipeline handle = pipeline->handle(index_type);
    if (!handle) return;
    if (handle != applied_pipeline) {
      applied_pipeline = handle;
      wgpuRenderPassEncoderSetPipeline(pass, handle);
    }
    const WebGPUProgram& program = *pipeline->program;
    applyVertexBuffer(program.geometry_slot, vertex_buffer);
    applyVertexBuffer(program.instance_slot, instance_buffer);

    if (bindings.dirty) {
      WGPUBindGroup group = bindings.resolve(*command_buffer.backend, program.bind_group_layout, program.id, program.slots, offsets);
      if (group && (group != bindings.applied_group || offsets != bindings.applied_offsets)) {
        wgpuRenderPassEncoderSetBindGroup(pass, 0, group, offsets.size(), offsets.data());
        bindings.applied_group = group;
        bindings.applied_offsets = offsets;
      }
      bindings.dirty = false;
    }

    const uint32_t instances = instance_count > 0 ? instance_count : 1;
    if (index_type == IndexType::None) {
      wgpuRenderPassEncoderDraw(pass, element_count, instances, 0, 0);
      return;
    }
    RG_CHECK(index_buffer.buffer);
    auto* buffer = static_cast<WebGPUBuffer*>(index_buffer.buffer.get());
    if (!buffer) return;
    if (applied_index.buffer != buffer->buffer || applied_index.offset != index_buffer.range.offset || applied_index_type != index_type) {
      applied_index = {buffer->buffer, index_buffer.range.offset};
      applied_index_type = index_type;
      wgpuRenderPassEncoderSetIndexBuffer(pass, buffer->buffer, index_type == IndexType::UInt32 ? WGPUIndexFormat_Uint32 : WGPUIndexFormat_Uint16,
                                          index_buffer.range.offset, buffer->gpu_size - index_buffer.range.offset);
    }
    wgpuRenderPassEncoderDrawIndexed(pass, element_count, instances, 0, 0, 0);
  }
};

class WebGPUBlitPassEncoder final : public BlitPassEncoder {
public:
  WebGPUCommandBuffer& command_buffer;
  explicit WebGPUBlitPassEncoder(WebGPUCommandBuffer& command_buffer_in) : command_buffer(command_buffer_in) {}

  void generateMipmap(const Arc<Texture>& texture_ptr) final {
    auto* texture = DynamicCast<WebGPUTexture>(texture_ptr.get());
    RG_CHECK(texture);
    if (!texture || !command_buffer.encoder || texture->desc.mip_levels <= 1) return;
    command_buffer.backend->generateMipmaps(command_buffer.encoder, *texture);
  }

  void copyBufferToTexture(BufferView src, const Arc<Texture>& dst, uint32_t dst_x, uint32_t dst_y, Size size) final {
    copyRegion(src, dst, 0, dst_x, dst_y, size);
  }

  void copyBufferToTextureLevel(BufferView src, const Arc<Texture>& dst, uint32_t mip_level, Size size) final {
    copyRegion(src, dst, mip_level, 0, 0, size);
  }

  void copyRegion(const BufferView& src, const Arc<Texture>& dst_ptr, uint32_t mip_level, uint32_t dst_x, uint32_t dst_y, Size size) {
    auto* buffer = DynamicCast<WebGPUBuffer>(src.buffer.get());
    auto* texture = DynamicCast<WebGPUTexture>(dst_ptr.get());
    RG_CHECK(buffer && texture);
    if (!buffer || !texture || !command_buffer.encoder || size.width == 0 || size.height == 0) return;
    const size_t pixel_size = bytesPerPixel(texture->desc.pixel_format);
    if (pixel_size == 0) return;
    // Rows are pitched to ROW_ALIGNMENT (uploadRowAlignment) by whoever staged them.
    const size_t pitch = alignUp(size.width * pixel_size, ROW_ALIGNMENT);
    WGPUTexelCopyTextureInfo destination = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
    destination.texture = texture->texture;
    destination.mipLevel = mip_level;
    destination.origin = {dst_x, dst_y, 0};
    WGPUTexelCopyBufferInfo source = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
    source.buffer = buffer->buffer;
    source.layout.offset = src.range.offset;
    source.layout.bytesPerRow = static_cast<uint32_t>(pitch);
    source.layout.rowsPerImage = size.height;
    const WGPUExtent3D extent = {size.width, size.height, 1};
    wgpuCommandEncoderCopyBufferToTexture(command_buffer.encoder, &source, &destination, &extent);
  }

  void copyTexture(const Arc<Texture>& src_ptr, const Arc<Texture>& dst_ptr) final {
    auto* src = DynamicCast<WebGPUTexture>(src_ptr.get());
    auto* dst = DynamicCast<WebGPUTexture>(dst_ptr.get());
    RG_CHECK(src && dst);
    if (!src || !dst || !command_buffer.encoder) return;
    const Size size = {std::min(src->desc.size.width, dst->desc.size.width), std::min(src->desc.size.height, dst->desc.size.height)};
    copyLevel(*src, 0, 0, *dst, 0, size);
  }

  void copyTextureToTextureLevel(const Arc<Texture>& src_ptr, uint32_t src_x, uint32_t src_y, const Arc<Texture>& dst_ptr, uint32_t dst_level,
                                 Size size) final {
    auto* src = DynamicCast<WebGPUTexture>(src_ptr.get());
    auto* dst = DynamicCast<WebGPUTexture>(dst_ptr.get());
    RG_CHECK(src && dst);
    if (!src || !dst || !command_buffer.encoder) return;
    RG_CHECK(dst_level < std::max(dst->desc.mip_levels, 1u));
    copyLevel(*src, src_x, src_y, *dst, dst_level, size);
  }

  void copyLevel(const WebGPUTexture& src, uint32_t src_x, uint32_t src_y, const WebGPUTexture& dst, uint32_t dst_level, Size size) {
    if (size.width == 0 || size.height == 0) return;
    WGPUTexelCopyTextureInfo source = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
    source.texture = src.texture;
    source.origin = {src_x, src_y, 0};
    WGPUTexelCopyTextureInfo destination = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
    destination.texture = dst.texture;
    destination.mipLevel = dst_level;
    const WGPUExtent3D extent = {size.width, size.height, 1};
    wgpuCommandEncoderCopyTextureToTexture(command_buffer.encoder, &source, &destination, &extent);
  }
};

class WebGPUComputePassEncoder final : public ComputePassEncoder {
public:
  WebGPUCommandBuffer& command_buffer;
  WebGPUComputePipeline* pipeline = nullptr;
  WebGPUBindState bindings;
  std::vector<uint32_t> offsets;

  explicit WebGPUComputePassEncoder(WebGPUCommandBuffer& command_buffer_in) : command_buffer(command_buffer_in) {}

  void resetState() {
    pipeline = nullptr;
    bindings.reset();
  }

  void setPipeline(Pipeline* pipeline_ptr) final {
    auto* next = DynamicCast<WebGPUComputePipeline>(pipeline_ptr);
    if (next == pipeline) return;
    pipeline = next;
    bindings.dirty = true;
    if (pipeline && command_buffer.compute_pass) {
      wgpuComputePassEncoderSetPipeline(command_buffer.compute_pass, pipeline->pipeline);
    }
  }

  void bindTexture(uint8_t binding, const Arc<Texture>& texture_ptr) final {
    if (binding >= MAX_BINDINGS) return;
    bindings.textures[binding] = DynamicCast<WebGPUTexture>(texture_ptr.get());
    bindings.dirty = true;
  }

  void bindSampler(uint8_t binding, const Arc<Sampler>& sampler_ptr) final {
    if (binding >= MAX_BINDINGS) return;
    bindings.samplers[binding] = DynamicCast<WebGPUSampler>(sampler_ptr.get());
    bindings.dirty = true;
  }

  void bindUniform(uint8_t binding, BufferView view) final {
    if (binding >= MAX_BINDINGS) return;
    bindings.buffers[binding] = std::move(view);
    bindings.dirty = true;
  }

  void bindStorage(uint8_t binding, BufferView view) final { bindUniform(binding, std::move(view)); }

  void dispatch(uint32_t groups_x, uint32_t groups_y, uint32_t groups_z) final {
    RG_CHECK(pipeline);
    WGPUComputePassEncoder pass = command_buffer.compute_pass;
    if (!pipeline || !pass || groups_x == 0 || groups_y == 0 || groups_z == 0) return;
    const WebGPUComputeProgram& program = *pipeline->program;
    if (bindings.dirty) {
      WGPUBindGroup group = bindings.resolve(*command_buffer.backend, program.bind_group_layout, program.id, program.slots, offsets);
      if (group && (group != bindings.applied_group || offsets != bindings.applied_offsets)) {
        wgpuComputePassEncoderSetBindGroup(pass, 0, group, offsets.size(), offsets.data());
        bindings.applied_group = group;
        bindings.applied_offsets = offsets;
      }
      bindings.dirty = false;
    }
    wgpuComputePassEncoderDispatchWorkgroups(pass, groups_x, groups_y, groups_z);
  }
};

// --- Device -----------------------------------------------------------------------------------

WebGPUDevicePrivate::~WebGPUDevicePrivate() {
  for (auto& [key, group] : bind_groups) {
    wgpuBindGroupRelease(group);
  }
  bind_groups.clear();
  for (auto& [format, pipeline] : mip_pipelines) {
    wgpuRenderPipelineRelease(pipeline);
  }
  if (mip_sampler) wgpuSamplerRelease(mip_sampler);
  if (mip_pipeline_layout) wgpuPipelineLayoutRelease(mip_pipeline_layout);
  if (mip_bind_group_layout) wgpuBindGroupLayoutRelease(mip_bind_group_layout);
  if (mip_module) wgpuShaderModuleRelease(mip_module);
  // The stand-ins go before the device they belong to.
  dummy_float_texture = nullptr;
  dummy_uint_texture = nullptr;
  dummy_sint_texture = nullptr;
  dummy_buffer = nullptr;
  default_sampler = nullptr;
  if (queue) wgpuQueueRelease(queue);
  if (device) wgpuDeviceRelease(device);
  if (adapter) wgpuAdapterRelease(adapter);
  if (instance) wgpuInstanceRelease(instance);
}

void WebGPUDevicePrivate::flushDirtyBuffers() {
  const std::lock_guard lock(dirty_mutex);
  for (WebGPUBuffer* buffer : dirty_buffers) {
    buffer->flush(queue);
  }
  dirty_buffers.clear();
}

auto WebGPUDevicePrivate::bindGroup(WGPUBindGroupLayout layout, std::span<const WebGPUBindingSlot> slots, uint64_t program_id,
                                    std::span<const WGPUBindGroupEntry> entries, std::span<const uint64_t> ids) -> WGPUBindGroup {
  (void) slots;
  std::vector<uint64_t> key;
  key.reserve(ids.size() + 1);
  key.push_back(program_id);
  key.insert(key.end(), ids.begin(), ids.end());

  const std::lock_guard lock(bind_group_mutex);
  if (!dead_ids.empty()) {
    for (auto it = bind_groups.begin(); it != bind_groups.end();) {
      const bool dead = std::any_of(it->first.begin() + 1, it->first.end(), [&](uint64_t id) { return dead_ids.contains(id); });
      if (dead) {
        wgpuBindGroupRelease(it->second);
        it = bind_groups.erase(it);
      } else {
        ++it;
      }
    }
    dead_ids.clear();
  }
  if (auto it = bind_groups.find(key); it != bind_groups.end()) return it->second;
  if (bind_groups.size() >= BIND_GROUP_CACHE_LIMIT) {
    // Encoders that set one of these hold a reference of their own.
    for (auto& [old_key, group] : bind_groups) {
      wgpuBindGroupRelease(group);
    }
    bind_groups.clear();
  }
  WGPUBindGroupDescriptor desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  desc.layout = layout;
  desc.entryCount = entries.size();
  desc.entries = entries.data();
  WGPUBindGroup group = wgpuDeviceCreateBindGroup(device, &desc);
  if (group) {
    bind_groups.emplace(std::move(key), group);
  }
  return group;
}

auto WebGPUDevicePrivate::canBlock() const -> bool {
#if defined(__EMSCRIPTEN__)
  return emscripten_has_asyncify() != 0;
#else
  return instance != nullptr || poll != nullptr;
#endif
}

auto WebGPUDevicePrivate::wait(const std::atomic<bool>& done, uint64_t timeout_ns, WGPUFuture future) -> bool {
  (void) future;
  if (done.load(std::memory_order_acquire)) return true;
  using Clock = std::chrono::steady_clock;
  // Past this a duration no longer fits the clock: it is as good as forever.
  constexpr uint64_t FOREVER_NS = uint64_t {1} << 60;
  const bool forever = timeout_ns >= FOREVER_NS;
  const auto deadline = forever ? Clock::time_point::max() : Clock::now() + std::chrono::nanoseconds(static_cast<int64_t>(timeout_ns));
  const auto expired = [&] { return !forever && Clock::now() >= deadline; };
#if defined(__EMSCRIPTEN__)
  // The browser runs callbacks between tasks: only a stack that can be unwound can wait.
  if (!emscripten_has_asyncify()) return false;
  while (!done.load(std::memory_order_acquire)) {
    if (expired()) return false;
    emscripten_sleep(1);
  }
  return true;
#else
  while (!done.load(std::memory_order_acquire)) {
    if (poll) {
      poll(poll_context, device, true);
    } else if (instance) {
      wgpuInstanceProcessEvents(instance);
    } else {
      return false;
    }
    if (done.load(std::memory_order_acquire)) break;
    if (expired()) return false;
    std::this_thread::yield();
  }
  return true;
#endif
}

template<class F>
auto WebGPUDevicePrivate::checked(const ErrorCallback& callback, std::string_view what, F&& make) -> bool {
#if defined(__EMSCRIPTEN__)
  // An error scope is popped asynchronously, which the browser cannot wait for here: errors go
  // to the device's uncaptured error callback (and the console).
  (void) callback;
  (void) what;
  return make();
#else
  if (!canBlock()) return make();
  wgpuDevicePushErrorScope(device, WGPUErrorFilter_Validation);
  const bool made = make();
  auto signal = std::make_shared<WebGPUSignal>();
  WGPUPopErrorScopeCallbackInfo info = WGPU_POP_ERROR_SCOPE_CALLBACK_INFO_INIT;
  info.mode = WGPUCallbackMode_AllowSpontaneous;
  info.callback = [](WGPUPopErrorScopeStatus status, WGPUErrorType type, WGPUStringView message, void* userdata1, void*) {
    auto* state = static_cast<std::shared_ptr<WebGPUSignal>*>(userdata1);
    (*state)->ok = status != WGPUPopErrorScopeStatus_Success || type == WGPUErrorType_NoError;
    (*state)->message = fromStringView(message);
    (*state)->done.store(true, std::memory_order_release);
    delete state;
  };
  info.userdata1 = new std::shared_ptr<WebGPUSignal>(signal);
  const WGPUFuture future = wgpuDevicePopErrorScope(device, info);
  wait(signal->done, UINT64_MAX, future);
  if (!signal->done.load(std::memory_order_acquire)) return made;
  if (!signal->ok) {
    report(callback, regfx::format("WebGPU: {} failed: {}", what, signal->message));
    return false;
  }
  return made;
#endif
}

/// Draws a level of a texture from the one above it: a triangle that covers the target.
constexpr std::string_view MIP_SHADER = R"(
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;

struct VertexOut {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
};

@vertex fn vs(@builtin(vertex_index) index: u32) -> VertexOut {
  let uv = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
  var out: VertexOut;
  out.position = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
  out.uv = uv;
  return out;
}

@fragment fn fs(in: VertexOut) -> @location(0) vec4f {
  return textureSampleLevel(src, src_sampler, in.uv, 0.0);
}
)";

auto WebGPUDevicePrivate::createMipPipeline(WGPUTextureFormat format) -> WGPURenderPipeline {
  if (auto it = mip_pipelines.find(static_cast<uint32_t>(format)); it != mip_pipelines.end()) return it->second;
  if (!mip_module) {
    WGPUShaderSourceWGSL source = WGPU_SHADER_SOURCE_WGSL_INIT;
    source.code = toStringView(MIP_SHADER);
    WGPUShaderModuleDescriptor module_desc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    module_desc.nextInChain = &source.chain;
    module_desc.label = toStringView("regfx mipmaps");
    mip_module = wgpuDeviceCreateShaderModule(device, &module_desc);

    WGPUBindGroupLayoutEntry entries[2] = {};
    entries[0].binding = 0;
    entries[0].visibility = WGPUShaderStage_Fragment;
    entries[0].texture.sampleType = WGPUTextureSampleType_Float;
    entries[0].texture.viewDimension = WGPUTextureViewDimension_2D;
    entries[1].binding = 1;
    entries[1].visibility = WGPUShaderStage_Fragment;
    entries[1].sampler.type = WGPUSamplerBindingType_Filtering;
    WGPUBindGroupLayoutDescriptor layout_desc = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
    layout_desc.entryCount = 2;
    layout_desc.entries = entries;
    mip_bind_group_layout = wgpuDeviceCreateBindGroupLayout(device, &layout_desc);
    WGPUPipelineLayoutDescriptor pipeline_layout_desc = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
    pipeline_layout_desc.bindGroupLayoutCount = 1;
    pipeline_layout_desc.bindGroupLayouts = &mip_bind_group_layout;
    mip_pipeline_layout = wgpuDeviceCreatePipelineLayout(device, &pipeline_layout_desc);

    WGPUSamplerDescriptor sampler_desc = WGPU_SAMPLER_DESCRIPTOR_INIT;
    sampler_desc.magFilter = WGPUFilterMode_Linear;
    sampler_desc.minFilter = WGPUFilterMode_Linear;
    mip_sampler = wgpuDeviceCreateSampler(device, &sampler_desc);
  }
  WGPUColorTargetState target = WGPU_COLOR_TARGET_STATE_INIT;
  target.format = format;
  WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
  fragment.module = mip_module;
  fragment.entryPoint = toStringView("fs");
  fragment.targetCount = 1;
  fragment.targets = &target;
  WGPURenderPipelineDescriptor desc = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
  desc.label = toStringView("regfx mipmaps");
  desc.layout = mip_pipeline_layout;
  desc.vertex.module = mip_module;
  desc.vertex.entryPoint = toStringView("vs");
  desc.primitive.topology = WGPUPrimitiveTopology_TriangleList;
  desc.fragment = &fragment;
  WGPURenderPipeline pipeline = wgpuDeviceCreateRenderPipeline(device, &desc);
  if (pipeline) {
    mip_pipelines.emplace(static_cast<uint32_t>(format), pipeline);
  }
  return pipeline;
}

void WebGPUDevicePrivate::generateMipmaps(WGPUCommandEncoder encoder, WebGPUTexture& texture) {
  // Integer formats are not filtered, and a texture that cannot be drawn into has no levels
  // drawn: they keep what they had.
  if (!texture.renderable || isIntegerFormat(texture.desc.pixel_format)) return;
  WGPURenderPipeline pipeline = createMipPipeline(texture.format);
  if (!pipeline) return;
  WGPUTextureView src = texture.levelView(0);
  for (uint32_t level = 1; level < texture.desc.mip_levels; level++) {
    WGPUTextureView dst = texture.levelView(level);
    WGPUBindGroupEntry entries[2] = {};
    entries[0].binding = 0;
    entries[0].textureView = src;
    entries[1].binding = 1;
    entries[1].sampler = mip_sampler;
    WGPUBindGroupDescriptor group_desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    group_desc.layout = mip_bind_group_layout;
    group_desc.entryCount = 2;
    group_desc.entries = entries;
    WGPUBindGroup group = wgpuDeviceCreateBindGroup(device, &group_desc);

    WGPURenderPassColorAttachment color = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
    color.view = dst;
    color.loadOp = WGPULoadOp_Clear;
    color.storeOp = WGPUStoreOp_Store;
    WGPURenderPassDescriptor pass_desc = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
    pass_desc.colorAttachmentCount = 1;
    pass_desc.colorAttachments = &color;
    WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(encoder, &pass_desc);
    wgpuRenderPassEncoderSetPipeline(pass, pipeline);
    wgpuRenderPassEncoderSetBindGroup(pass, 0, group, 0, nullptr);
    wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
    wgpuRenderPassEncoderEnd(pass);
    wgpuRenderPassEncoderRelease(pass);
    wgpuBindGroupRelease(group);
    wgpuTextureViewRelease(src);
    src = dst;
  }
  wgpuTextureViewRelease(src);
}

auto WebGPUPipeline::handle(IndexType index_type) -> WGPURenderPipeline {
  if (desc.primitive_mode != PrimitiveMode::TriangleStrip || index_type == IndexType::None) return pipeline;
  return strip_pipelines[index_type == IndexType::UInt32 ? 1 : 0];
}

// --- Command buffers --------------------------------------------------------------------------

void WebGPUCommandBuffer::begin() {
  reset();
  if (!backend->device) return;
  WGPUCommandEncoderDescriptor desc = WGPU_COMMAND_ENCODER_DESCRIPTOR_INIT;
  encoder = wgpuDeviceCreateCommandEncoder(backend->device, &desc);
}

void WebGPUCommandBuffer::reset() {
  endPasses();
  if (encoder) {
    wgpuCommandEncoderRelease(encoder);
    encoder = nullptr;
  }
}

auto WebGPUCommandBuffer::beginRenderPass(RenderPassDesc desc) -> RenderPassEncoder* {
  auto* texture = DynamicCast<WebGPUTexture>(desc.color_attachment.texture.get());
  RG_CHECK(texture);
  RG_CHECK(encoder);
  RG_CHECK(!render_pass && !compute_pass);
  if (!texture || !texture->target_view || !encoder) return nullptr;

  const auto toAttachment = [](WebGPUTexture* target, const RenderPassColorAttachment& attachment) {
    WGPURenderPassColorAttachment color = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
    color.view = target->target_view;
    color.storeOp = WGPUStoreOp_Store;
    // WebGPU has no "don't care": a clear is what costs least on a tiler.
    color.loadOp = attachment.load_op == LoadOp::Load ? WGPULoadOp_Load : WGPULoadOp_Clear;
    color.clearValue = {attachment.clear_color.r, attachment.clear_color.g, attachment.clear_color.b, attachment.clear_color.a};
    return color;
  };
  WGPURenderPassColorAttachment colors[2];
  size_t color_count = 0;
  colors[color_count++] = toAttachment(texture, desc.color_attachment);
  auto* texture1 = DynamicCast<WebGPUTexture>(desc.color_attachment1.texture.get());
  if (texture1 && texture1->target_view) {
    colors[color_count++] = toAttachment(texture1, desc.color_attachment1);
  }

  WGPURenderPassDescriptor pass_desc = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
  pass_desc.colorAttachmentCount = color_count;
  pass_desc.colorAttachments = colors;
  WGPURenderPassDepthStencilAttachment stencil = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
  auto* stencil_texture = DynamicCast<WebGPUTexture>(desc.stencil_attachment.texture.get());
  if (stencil_texture && stencil_texture->target_view) {
    stencil.view = stencil_texture->target_view;
    // A stencil-only format has no depth to load or store.
    stencil.depthLoadOp = WGPULoadOp_Undefined;
    stencil.depthStoreOp = WGPUStoreOp_Undefined;
    stencil.stencilLoadOp = desc.stencil_attachment.load_op == LoadOp::Load ? WGPULoadOp_Load : WGPULoadOp_Clear;
    stencil.stencilStoreOp = WGPUStoreOp_Store;
    stencil.stencilClearValue = desc.stencil_attachment.clear_stencil;
    pass_desc.depthStencilAttachment = &stencil;
  }
  render_pass = wgpuCommandEncoderBeginRenderPass(encoder, &pass_desc);
  if (!render_pass) return nullptr;

  WebGPURenderPassEncoder* pass = nullptr;
  if (!render_pass_pool.empty()) {
    pass = render_pass_pool.back().release();
    render_pass_pool.pop_back();
  } else {
    pass = New<WebGPURenderPassEncoder>(heapAlloc(), *this);
  }
  pass->resetState();
  pass->target_width = texture->desc.size.width;
  pass->target_height = texture->desc.size.height;
  return pass;
}

void WebGPUCommandBuffer::endRenderPass(RenderPassEncoder* render_pass_ptr) {
  auto* pass = DynamicCast<WebGPURenderPassEncoder>(render_pass_ptr);
  RG_CHECK(pass);
  endPasses();
  if (!pass) return;
  pass->resetState();
  render_pass_pool.emplace_back(pass, &heapAlloc());
}

auto WebGPUCommandBuffer::beginBlitPass() -> BlitPassEncoder* {
  RG_CHECK(encoder);
  RG_CHECK(!render_pass && !compute_pass);
  if (!encoder) return nullptr;
  // Copies are commands of the encoder itself in WebGPU: there is no pass to begin.
  WebGPUBlitPassEncoder* pass = nullptr;
  if (!blit_pass_pool.empty()) {
    pass = blit_pass_pool.back().release();
    blit_pass_pool.pop_back();
  } else {
    pass = New<WebGPUBlitPassEncoder>(heapAlloc(), *this);
  }
  return pass;
}

void WebGPUCommandBuffer::endBlitPass(BlitPassEncoder* blit_pass_ptr) {
  auto* pass = DynamicCast<WebGPUBlitPassEncoder>(blit_pass_ptr);
  RG_CHECK(pass);
  if (!pass) return;
  blit_pass_pool.emplace_back(pass, &heapAlloc());
}

auto WebGPUCommandBuffer::beginComputePass() -> ComputePassEncoder* {
  RG_CHECK(encoder);
  RG_CHECK(!render_pass && !compute_pass);
  if (!encoder) return nullptr;
  WGPUComputePassDescriptor desc = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
  compute_pass = wgpuCommandEncoderBeginComputePass(encoder, &desc);
  if (!compute_pass) return nullptr;
  WebGPUComputePassEncoder* pass = nullptr;
  if (!compute_pass_pool.empty()) {
    pass = compute_pass_pool.back().release();
    compute_pass_pool.pop_back();
  } else {
    pass = New<WebGPUComputePassEncoder>(heapAlloc(), *this);
  }
  pass->resetState();
  return pass;
}

void WebGPUCommandBuffer::endComputePass(ComputePassEncoder* compute_pass_ptr) {
  auto* pass = DynamicCast<WebGPUComputePassEncoder>(compute_pass_ptr);
  RG_CHECK(pass);
  endPasses();
  if (!pass) return;
  pass->resetState();
  compute_pass_pool.emplace_back(pass, &heapAlloc());
}

// --- Queue ------------------------------------------------------------------------------------

namespace {

/// Sets `signal` when the queue has finished what was submitted so far.
auto onSubmittedWorkDone(WGPUQueue queue, const std::shared_ptr<WebGPUSignal>& signal) -> WGPUFuture {
  WGPUQueueWorkDoneCallbackInfo info = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
  info.mode = WGPUCallbackMode_AllowSpontaneous;
  info.callback = [](WGPUQueueWorkDoneStatus status, WGPUStringView, void* userdata1, void*) {
    auto* state = static_cast<std::shared_ptr<WebGPUSignal>*>(userdata1);
    // Also when the device is lost: a fence is never left waiting.
    (*state)->ok = status == WGPUQueueWorkDoneStatus_Success;
    (*state)->done.store(true, std::memory_order_release);
    delete state;
  };
  info.userdata1 = new std::shared_ptr<WebGPUSignal>(signal);
  return wgpuQueueOnSubmittedWorkDone(queue, info);
}

} // namespace

void WebGPUDevicePrivate::Queue::submit(CommandBuffer* command_buffer_ptr, Fence* fence_ptr) {
  auto* command_buffer = DynamicCast<WebGPUCommandBuffer>(command_buffer_ptr);
  auto* fence = DynamicCast<WebGPUFence>(fence_ptr);
  RG_CHECK(fence || !fence_ptr);
  WGPUCommandBuffer commands = nullptr;
  if (command_buffer && command_buffer->encoder) {
    // A pass left open would make the finish fail.
    command_buffer->endPasses();
    WGPUCommandBufferDescriptor desc = WGPU_COMMAND_BUFFER_DESCRIPTOR_INIT;
    commands = wgpuCommandEncoderFinish(command_buffer->encoder, &desc);
    wgpuCommandEncoderRelease(command_buffer->encoder);
    command_buffer->encoder = nullptr;
  }
  // What was written to buffers goes first: the commands read it.
  backend->flushDirtyBuffers();
  if (commands) {
    wgpuQueueSubmit(backend->queue, 1, &commands);
    wgpuCommandBufferRelease(commands);
  }
  if (fence) {
    fence->signal = std::make_shared<WebGPUSignal>();
    fence->future = onSubmittedWorkDone(backend->queue, fence->signal);
  }
}

void WebGPUDevicePrivate::Queue::waitIdle() {
  backend->flushDirtyBuffers();
  auto signal = std::make_shared<WebGPUSignal>();
  const WGPUFuture future = onSubmittedWorkDone(backend->queue, signal);
  backend->wait(signal->done, UINT64_MAX, future);
}

// --- WebGPUDevice -----------------------------------------------------------------------------

auto WebGPUDevice::Create(const WebGPUInitInfo& info) -> WebGPUDevice* {
  if (!info.device) return nullptr;
  auto* pimpl = New<WebGPUDevicePrivate>(heapAlloc());
  if (!pimpl) return nullptr;
  pimpl->instance = info.instance;
  if (pimpl->instance) wgpuInstanceAddRef(pimpl->instance);
  pimpl->adapter = info.adapter;
  if (pimpl->adapter) wgpuAdapterAddRef(pimpl->adapter);
  pimpl->device = info.device;
  wgpuDeviceAddRef(pimpl->device);
  pimpl->queue = wgpuDeviceGetQueue(pimpl->device);
  pimpl->poll = info.poll;
  pimpl->poll_context = info.poll_context;
  pimpl->graphics_queue.backend = pimpl;

  wgpuDeviceGetLimits(pimpl->device, &pimpl->limits);
  pimpl->dual_source_blending = wgpuDeviceHasFeature(pimpl->device, WGPUFeatureName_DualSourceBlending);
  pimpl->tier1_formats = wgpuDeviceHasFeature(pimpl->device, WGPUFeatureName_TextureFormatsTier1);
  pimpl->float32_filterable = wgpuDeviceHasFeature(pimpl->device, WGPUFeatureName_Float32Filterable);

  // From the adapter: not every implementation has wgpuDeviceGetAdapterInfo (wgpu-native).
  WGPUAdapterInfo adapter_info = WGPU_ADAPTER_INFO_INIT;
  if (pimpl->adapter && wgpuAdapterGetInfo(pimpl->adapter, &adapter_info) == WGPUStatus_Success) {
    pimpl->device_name = fromStringView(adapter_info.device);
    if (pimpl->device_name.empty()) pimpl->device_name = fromStringView(adapter_info.description);
    wgpuAdapterInfoFreeMembers(adapter_info);
  }

  auto* device = new WebGPUDevice(pimpl);
  pimpl->owner = device;

  // Stand-ins for what nothing was bound to.
  SamplerDesc sampler_desc;
  sampler_desc.label = "regfx default sampler";
  pimpl->default_sampler = DynamicCast<WebGPUSampler>(device->createSampler(sampler_desc));
  const auto dummyTexture = [&](PixelFormat format) {
    TextureDesc desc;
    desc.size = {1, 1};
    desc.pixel_format = format;
    desc.label = "regfx unbound texture";
    return DynamicCast<WebGPUTexture>(device->createTexture(desc));
  };
  pimpl->dummy_float_texture = dummyTexture(PixelFormat::R8G8B8A8Unorm);
  pimpl->dummy_uint_texture = dummyTexture(PixelFormat::R16G16B16A16Uint);
  pimpl->dummy_sint_texture = pimpl->dummy_uint_texture; // regfx has no signed format; a hole stays a hole
  BufferDesc buffer_desc;
  buffer_desc.size = 64 * 1024; // as large as any uniform block may be
  buffer_desc.usage = RG_BUFFER_USAGE_UNIFORM | RG_BUFFER_USAGE_STORAGE;
  buffer_desc.label = "regfx unbound buffer";
  pimpl->dummy_buffer = DynamicCast<WebGPUBuffer>(device->createBuffer(buffer_desc));
  if (!pimpl->default_sampler || !pimpl->dummy_float_texture || !pimpl->dummy_uint_texture || !pimpl->dummy_buffer) {
    delete device;
    return nullptr;
  }
  return device;
}

auto WebGPUDevice::RecommendedFeatures(WGPUAdapter adapter) -> std::vector<WGPUFeatureName> {
  std::vector<WGPUFeatureName> features;
  if (!adapter) return features;
  for (WGPUFeatureName feature : {WGPUFeatureName_DualSourceBlending, WGPUFeatureName_TextureFormatsTier1, WGPUFeatureName_Float32Filterable}) {
    if (wgpuAdapterHasFeature(adapter, feature)) {
      features.push_back(feature);
    }
  }
  return features;
}

WebGPUDevice::WebGPUDevice(WebGPUDevicePrivate* pimpl_in) : pimpl(pimpl_in) {}

WebGPUDevice::~WebGPUDevice() {
  if (pimpl->queue && pimpl->canBlock()) {
    pimpl->graphics_queue.waitIdle();
  }
  Delete(heapAlloc(), pimpl);
}

auto WebGPUDevice::getWGPUDevice() const -> WGPUDevice { return pimpl->device; }

auto WebGPUDevice::getWGPUQueue() const -> WGPUQueue { return pimpl->queue; }

auto WebGPUDevice::wrapTexture(WGPUTexture wgpu_texture, Ownership ownership) -> Arc<Texture> {
  if (!wgpu_texture) return nullptr;
  auto texture = NewResource<WebGPUTexture>();
  if (!texture) return nullptr;
  if (ownership == Ownership::Borrowed) {
    wgpuTextureAddRef(wgpu_texture);
  }
  texture->backend = pimpl;
  texture->texture = wgpu_texture;
  texture->format = wgpuTextureGetFormat(wgpu_texture);
  texture->desc.size = {wgpuTextureGetWidth(wgpu_texture), wgpuTextureGetHeight(wgpu_texture)};
  texture->desc.pixel_format = fromWGPUTextureFormat(texture->format);
  texture->desc.mip_levels = wgpuTextureGetMipLevelCount(wgpu_texture);
  const WGPUTextureUsage usage = wgpuTextureGetUsage(wgpu_texture);
  texture->renderable = (usage & WGPUTextureUsage_RenderAttachment) != 0;
  texture->desc.usage = 0;
  if (usage & WGPUTextureUsage_TextureBinding) texture->desc.usage |= RG_TEXTURE_USAGE_SHADER_READ;
  if (texture->renderable) texture->desc.usage |= RG_TEXTURE_USAGE_RENDER_TARGET;
  if (usage & WGPUTextureUsage_StorageBinding) texture->desc.usage |= RG_TEXTURE_USAGE_STORAGE;
  if (!texture->makeViews()) return nullptr;
  return texture;
}

auto WebGPUDevice::getNativeHandle(Texture* texture) -> WGPUTexture {
  auto* wgpu_texture = DynamicCast<WebGPUTexture>(texture);
  return wgpu_texture ? wgpu_texture->texture : nullptr;
}

auto WebGPUDevice::getBackendType() -> BackendType { return BackendType::WebGPU; }

auto WebGPUDevice::getDeviceName() -> std::string { return pimpl->device_name; }

auto WebGPUDevice::getMemoryInfo() -> MemoryInfo {
  MemoryInfo info;
  info.min_uniform_alignment = std::max<size_t>(pimpl->limits.minUniformBufferOffsetAlignment, 16);
  info.row_alignment = ROW_ALIGNMENT;
  return info;
}

auto WebGPUDevice::getFeatures() -> DeviceFeatures {
  DeviceFeatures features;
  features.dual_source_blending = pimpl->dual_source_blending;
  features.texture_level_copy = true;
  features.second_color_attachment = true;
  features.second_color_attachment_shared_blend = false;
  features.texture_readback = pimpl->canBlock();
  return features;
}

auto WebGPUDevice::isLost() -> bool { return false; }

auto WebGPUDevice::readTexture(const Arc<Texture>& texture_ptr, TextureReadback* out, std::string* error) -> bool {
  const auto fail = [error](const char* message) {
    if (error) *error = message;
    return false;
  };
  if (!out) return fail("no output given");
  auto* texture = DynamicCast<WebGPUTexture>(texture_ptr.get());
  if (!texture || !texture->texture) return fail("not a WebGPU texture");
  if (texture->desc.pixel_format == PixelFormat::Stencil8) return fail("a stencil texture cannot be read back");
  if (!(wgpuTextureGetUsage(texture->texture) & WGPUTextureUsage_CopySrc)) return fail("the texture cannot be copied from (no CopySrc usage)");
  if (!pimpl->canBlock()) return fail("nothing may wait for the GPU here (the browser needs ASYNCIFY or JSPI)");
  const size_t pixel_size = bytesPerPixel(texture->desc.pixel_format);
  if (pixel_size == 0) return fail("the texture's pixel format cannot be read back");

  const uint32_t width = texture->desc.size.width;
  const uint32_t height = texture->desc.size.height;
  const size_t row_bytes = static_cast<size_t>(width) * pixel_size;
  const size_t pitch = alignUp(row_bytes, ROW_ALIGNMENT);
  WGPUBufferDescriptor buffer_desc = WGPU_BUFFER_DESCRIPTOR_INIT;
  buffer_desc.label = toStringView("regfx readback");
  buffer_desc.size = pitch * height;
  buffer_desc.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
  WGPUBuffer buffer = wgpuDeviceCreateBuffer(pimpl->device, &buffer_desc);
  if (!buffer) return fail("the readback buffer could not be made");

  WGPUCommandEncoderDescriptor encoder_desc = WGPU_COMMAND_ENCODER_DESCRIPTOR_INIT;
  WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(pimpl->device, &encoder_desc);
  WGPUTexelCopyTextureInfo source = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
  source.texture = texture->texture;
  WGPUTexelCopyBufferInfo destination = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
  destination.buffer = buffer;
  destination.layout.bytesPerRow = static_cast<uint32_t>(pitch);
  destination.layout.rowsPerImage = height;
  const WGPUExtent3D extent = {width, height, 1};
  wgpuCommandEncoderCopyTextureToBuffer(encoder, &source, &destination, &extent);
  WGPUCommandBufferDescriptor command_desc = WGPU_COMMAND_BUFFER_DESCRIPTOR_INIT;
  WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, &command_desc);
  wgpuCommandEncoderRelease(encoder);
  pimpl->flushDirtyBuffers();
  wgpuQueueSubmit(pimpl->queue, 1, &commands);
  wgpuCommandBufferRelease(commands);

  auto signal = std::make_shared<WebGPUSignal>();
  WGPUBufferMapCallbackInfo map_info = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
  map_info.mode = WGPUCallbackMode_AllowSpontaneous;
  map_info.callback = [](WGPUMapAsyncStatus status, WGPUStringView message, void* userdata1, void*) {
    auto* state = static_cast<std::shared_ptr<WebGPUSignal>*>(userdata1);
    (*state)->ok = status == WGPUMapAsyncStatus_Success;
    (*state)->message = fromStringView(message);
    (*state)->done.store(true, std::memory_order_release);
    delete state;
  };
  map_info.userdata1 = new std::shared_ptr<WebGPUSignal>(signal);
  const WGPUFuture future = wgpuBufferMapAsync(buffer, WGPUMapMode_Read, 0, pitch * height, map_info);
  pimpl->wait(signal->done, UINT64_MAX, future);
  bool ok = signal->done.load(std::memory_order_acquire) && signal->ok;
  if (ok) {
    const auto* mapped = static_cast<const uint8_t*>(wgpuBufferGetConstMappedRange(buffer, 0, pitch * height));
    ok = mapped != nullptr;
    if (ok) {
      out->size = Size {width, height};
      out->pixel_format = texture->desc.pixel_format;
      out->row_bytes = row_bytes;
      out->pixels.resize(row_bytes * height);
      for (uint32_t y = 0; y < height; y++) {
        std::memcpy(out->pixels.data() + y * row_bytes, mapped + y * pitch, row_bytes);
      }
    }
    wgpuBufferUnmap(buffer);
  }
  wgpuBufferRelease(buffer);
  return ok ? true : fail("the copy did not complete");
}

auto WebGPUDevice::getGraphicsQueue() -> Queue* { return &pimpl->graphics_queue; }

auto WebGPUDevice::getComputeQueue() -> Queue* { return &pimpl->graphics_queue; }

namespace {

auto createShaderModule(WGPUDevice device, ByteView code, std::string_view label) -> WGPUShaderModule {
  WGPUShaderSourceWGSL source = WGPU_SHADER_SOURCE_WGSL_INIT;
  source.code = {reinterpret_cast<const char*>(code.data()), code.size()};
  WGPUShaderModuleDescriptor desc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
  desc.nextInChain = &source.chain;
  desc.label = toStringView(label);
  return wgpuDeviceCreateShaderModule(device, &desc);
}

/// The slots of a layout of `bindings`, and the layouts made of them. `wgsl` are the modules'
/// sources, which say what the slots hold. False if a binding is out of range.
auto makeLayout(WGPUDevice device, std::span<const Binding> bindings, std::span<const ByteView> wgsl, bool float32_filterable,
                std::vector<WebGPUBindingSlot>& slots, uint32_t& dynamic_offset_count, WGPUBindGroupLayout& bind_group_layout,
                WGPUPipelineLayout& pipeline_layout, std::string_view label, const ErrorCallback& callback) -> bool {
  std::unordered_map<uint32_t, WgslResource> declared;
  for (ByteView code : wgsl) {
    auto resources = parseWgslResources({reinterpret_cast<const char*>(code.data()), code.size()});
    declared.insert(resources.begin(), resources.end());
  }
  const auto declaredAs = [&](uint32_t binding) {
    auto it = declared.find(binding);
    return it == declared.end() ? WgslResource::Unknown : it->second;
  };

  // A binding the vertex and fragment stages both declare is one slot visible to both.
  std::vector<WGPUBindGroupLayoutEntry> entries;
  const auto addEntry = [&](const WebGPUBindingSlot& slot, WGPUShaderStage visibility) -> WGPUBindGroupLayoutEntry* {
    for (size_t i = 0; i < slots.size(); i++) {
      if (slots[i].wgpu_binding == slot.wgpu_binding) {
        entries[i].visibility |= visibility;
        slots[i].size = std::max(slots[i].size, slot.size);
        return nullptr;
      }
    }
    slots.push_back(slot);
    WGPUBindGroupLayoutEntry entry {};
    entry.binding = slot.wgpu_binding;
    entry.visibility = visibility;
    entries.push_back(entry);
    return &entries.back();
  };
  for (const Binding& binding : bindings) {
    if (binding.binding >= MAX_BINDINGS) {
      WebGPUDevicePrivate::report(callback, regfx::format("Binding {} of '{}' is out of range (the WebGPU backend takes 0..{})", binding.binding, label,
                                                        MAX_BINDINGS - 1));
      return false;
    }
    const WGPUShaderStage visibility = toWGPUShaderStages(binding.visibility);
    WebGPUBindingSlot slot;
    slot.binding = binding.binding;
    switch (binding.type) {
      case BindingType::UniformBuffer:
      case BindingType::StorageBuffer: {
        const bool storage = binding.type == BindingType::StorageBuffer;
        slot.kind = storage ? WebGPUBindingSlot::Kind::Storage : WebGPUBindingSlot::Kind::Uniform;
        slot.wgpu_binding = binding.binding;
        // A WGSL struct in the uniform address space is a multiple of 16 bytes.
        slot.size = std::max<uint64_t>(alignUp(binding.size, 16), 16);
        if (WGPUBindGroupLayoutEntry* entry = addEntry(slot, visibility)) {
          entry->buffer.hasDynamicOffset = true;
          entry->buffer.minBindingSize = slot.size;
          entry->buffer.type = !storage                                                         ? WGPUBufferBindingType_Uniform
                               : declaredAs(slot.wgpu_binding) == WgslResource::StorageReadWrite ? WGPUBufferBindingType_Storage
                                                                                                : WGPUBufferBindingType_ReadOnlyStorage;
        }
        break;
      }
      case BindingType::CombinedImageSampler: {
        slot.kind = WebGPUBindingSlot::Kind::Texture;
        slot.wgpu_binding = binding.binding;
        const WgslResource texture_kind = declaredAs(slot.wgpu_binding);
        const WgslResource sampler_kind = declaredAs(binding.binding + SAMPLER_BINDING_OFFSET);
        slot.sample_type = texture_kind == WgslResource::TextureUint   ? WGPUTextureSampleType_Uint
                           : texture_kind == WgslResource::TextureSint ? WGPUTextureSampleType_Sint
                           : texture_kind == WgslResource::TextureDepth ? WGPUTextureSampleType_Depth
                                                                         : WGPUTextureSampleType_Float;
        // A float texture that is only read texel by texel, or one of 32-bit floats on a device
        // that cannot filter them, is unfilterable; with it a sampler has to be too.
        const bool unfilterable = slot.sample_type == WGPUTextureSampleType_Float && !float32_filterable && sampler_kind == WgslResource::Unknown;
        if (unfilterable) {
          slot.sample_type = WGPUTextureSampleType_UnfilterableFloat;
        }
        if (WGPUBindGroupLayoutEntry* entry = addEntry(slot, visibility)) {
          entry->texture.sampleType = slot.sample_type;
          entry->texture.viewDimension = WGPUTextureViewDimension_2D;
        }
        // The sampler, if the shader samples with one.
        if (sampler_kind == WgslResource::Sampler || sampler_kind == WgslResource::SamplerComparison) {
          WebGPUBindingSlot sampler_slot;
          sampler_slot.kind = WebGPUBindingSlot::Kind::Sampler;
          sampler_slot.binding = binding.binding;
          sampler_slot.wgpu_binding = binding.binding + SAMPLER_BINDING_OFFSET;
          if (WGPUBindGroupLayoutEntry* entry = addEntry(sampler_slot, visibility)) {
            entry->sampler.type = sampler_kind == WgslResource::SamplerComparison ? WGPUSamplerBindingType_Comparison
                                  : slot.sample_type == WGPUTextureSampleType_Float ? WGPUSamplerBindingType_Filtering
                                                                                   : WGPUSamplerBindingType_NonFiltering;
          }
        }
        break;
      }
    }
  }
  // In the order of their bindings, which is the order of the dynamic offsets.
  std::vector<size_t> order(slots.size());
  for (size_t i = 0; i < order.size(); i++) order[i] = i;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return slots[a].wgpu_binding < slots[b].wgpu_binding; });
  std::vector<WebGPUBindingSlot> sorted_slots;
  std::vector<WGPUBindGroupLayoutEntry> sorted_entries;
  for (size_t i : order) {
    sorted_slots.push_back(slots[i]);
    sorted_entries.push_back(entries[i]);
  }
  slots = std::move(sorted_slots);
  dynamic_offset_count = 0;
  for (const WebGPUBindingSlot& slot : slots) {
    if (slot.kind == WebGPUBindingSlot::Kind::Uniform || slot.kind == WebGPUBindingSlot::Kind::Storage) dynamic_offset_count++;
  }

  WGPUBindGroupLayoutDescriptor layout_desc = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
  layout_desc.label = toStringView(label);
  layout_desc.entryCount = sorted_entries.size();
  layout_desc.entries = sorted_entries.data();
  bind_group_layout = wgpuDeviceCreateBindGroupLayout(device, &layout_desc);
  WGPUPipelineLayoutDescriptor pipeline_layout_desc = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
  pipeline_layout_desc.label = toStringView(label);
  pipeline_layout_desc.bindGroupLayoutCount = 1;
  pipeline_layout_desc.bindGroupLayouts = &bind_group_layout;
  pipeline_layout = wgpuDeviceCreatePipelineLayout(device, &pipeline_layout_desc);
  return bind_group_layout && pipeline_layout;
}

} // namespace

auto WebGPUDevice::createRenderProgram(RenderProgramDesc desc, ErrorCallback error_callback) -> Arc<Program> {
  if (desc.vertex_code.empty() || desc.fragment_code.empty()) {
    WebGPUDevicePrivate::report(error_callback, regfx::format("Program '{}' has no WGSL (no webgpu stage in its shader bundles)", desc.label));
    return nullptr;
  }
  auto program = NewResource<WebGPUProgram>();
  if (!program) return nullptr;
  program->label = desc.label;
  program->vertex_entrypoint = desc.vertex_entrypoint.empty() ? "main" : desc.vertex_entrypoint;
  program->fragment_entrypoint = desc.fragment_entrypoint.empty() ? "main" : desc.fragment_entrypoint;

  const bool ok = pimpl->checked(error_callback, regfx::format("the shaders of '{}'", desc.label), [&] {
    program->vertex_module = createShaderModule(pimpl->device, desc.vertex_code, desc.label);
    program->fragment_module = createShaderModule(pimpl->device, desc.fragment_code, desc.label);
    const ByteView sources[] = {desc.vertex_code, desc.fragment_code};
    return program->vertex_module && program->fragment_module &&
           makeLayout(pimpl->device, desc.layout.bindings, sources, pimpl->float32_filterable, program->slots, program->dynamic_offset_count,
                      program->bind_group_layout, program->pipeline_layout, desc.label, error_callback);
  });
  if (!ok) return nullptr;

  for (const VertexAttribute& attr : desc.layout.attributes) {
    WGPUVertexAttribute attribute {};
    attribute.format = toWGPUVertexFormat(attr.format);
    attribute.offset = attr.offset;
    attribute.shaderLocation = attr.location;
    (attr.binding == VertexBinding::Instance ? program->instance_attributes : program->geometry_attributes).push_back(attribute);
  }
  program->geometry_stride = desc.layout.geometry_stride;
  program->instance_stride = desc.layout.instance_stride;
  int32_t next_slot = 0;
  if (!program->geometry_attributes.empty()) program->geometry_slot = next_slot++;
  static_assert(GEOMETRY_SLOT == 0 && INSTANCE_SLOT == 1, "slots in this order, the unused one left out");
  if (!program->instance_attributes.empty()) program->instance_slot = next_slot++;
  return program;
}

auto WebGPUDevice::createComputeProgram(ComputeProgramDesc desc, ErrorCallback error_callback) -> Arc<Program> {
  if (desc.compute_code.empty()) {
    WebGPUDevicePrivate::report(error_callback, regfx::format("Program '{}' has no WGSL (no webgpu stage in its shader bundle)", desc.label));
    return nullptr;
  }
  auto program = NewResource<WebGPUComputeProgram>();
  if (!program) return nullptr;
  program->entrypoint = desc.compute_entrypoint.empty() ? "main" : desc.compute_entrypoint;
  std::vector<Binding> bindings(desc.layout.bindings.begin(), desc.layout.bindings.end());
  for (Binding& binding : bindings) {
    binding.visibility = ShaderVisibility::COMPUTE;
  }
  const bool ok = pimpl->checked(error_callback, regfx::format("the shader of '{}'", desc.label), [&] {
    program->module = createShaderModule(pimpl->device, desc.compute_code, desc.label);
    const ByteView sources[] = {desc.compute_code};
    return program->module && makeLayout(pimpl->device, bindings, sources, pimpl->float32_filterable, program->slots, program->dynamic_offset_count,
                                         program->bind_group_layout, program->pipeline_layout, desc.label, error_callback);
  });
  if (!ok) return nullptr;
  return program;
}

auto WebGPUDevice::createRenderPipeline(RenderPipelineDesc desc) -> Arc<Pipeline> {
  auto program = DynamicCast<WebGPUProgram>(desc.program);
  if (!program || !pimpl->device) return nullptr;

  WGPUVertexBufferLayout buffers[2] = {};
  size_t buffer_count = 0;
  if (program->geometry_slot >= 0) {
    WGPUVertexBufferLayout& layout = buffers[buffer_count++];
    layout.stepMode = WGPUVertexStepMode_Vertex;
    layout.arrayStride = program->geometry_stride;
    layout.attributeCount = program->geometry_attributes.size();
    layout.attributes = program->geometry_attributes.data();
  }
  if (program->instance_slot >= 0) {
    WGPUVertexBufferLayout& layout = buffers[buffer_count++];
    layout.stepMode = WGPUVertexStepMode_Instance;
    layout.arrayStride = program->instance_stride;
    layout.attributeCount = program->instance_attributes.size();
    layout.attributes = program->instance_attributes.data();
  }

  WGPUColorTargetState targets[2];
  WGPUBlendState blends[2];
  size_t target_count = 0;
  const auto addTarget = [&](PixelFormat pixel_format, const ColorAttachmentDesc& color_desc) {
    WGPUColorTargetState& target = targets[target_count];
    target = WGPU_COLOR_TARGET_STATE_INIT;
    target.format = toWGPUTextureFormat(pixel_format);
    target.writeMask = color_desc.write_enabled ? WGPUColorWriteMask_All : WGPUColorWriteMask_None;
    // Integer formats are not blended.
    if (color_desc.blending_enabled && !isIntegerFormat(pixel_format)) {
      blends[target_count].color = toWGPUBlendComponent(color_desc.src_color_blend_factor, color_desc.color_blend_op, color_desc.dst_color_blend_factor);
      blends[target_count].alpha = toWGPUBlendComponent(color_desc.src_alpha_blend_factor, color_desc.alpha_blend_op, color_desc.dst_alpha_blend_factor);
      target.blend = &blends[target_count];
    }
    target_count++;
  };
  addTarget(desc.color_desc.pixel_format == PixelFormat::Unknown ? PixelFormat::R8G8B8A8UnormSrgb : desc.color_desc.pixel_format, desc.color_desc);
  if (desc.color_desc1.pixel_format != PixelFormat::Unknown) {
    addTarget(desc.color_desc1.pixel_format, desc.color_desc1);
  }

  WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
  fragment.module = program->fragment_module;
  fragment.entryPoint = toStringView(program->fragment_entrypoint);
  fragment.targetCount = target_count;
  fragment.targets = targets;

  WGPUDepthStencilState depth_stencil = WGPU_DEPTH_STENCIL_STATE_INIT;
  const bool has_stencil = desc.stencil_desc.pixel_format == PixelFormat::Stencil8;
  if (has_stencil) {
    depth_stencil.format = WGPUTextureFormat_Stencil8;
    depth_stencil.depthWriteEnabled = WGPUOptionalBool_False;
    depth_stencil.depthCompare = WGPUCompareFunction_Always;
    if (desc.stencil_desc.enabled) {
      depth_stencil.stencilFront = toWGPUStencilFace(desc.stencil_desc.front);
      depth_stencil.stencilBack = toWGPUStencilFace(desc.stencil_desc.back);
      // WebGPU has one pair of masks for both faces.
      depth_stencil.stencilReadMask = desc.stencil_desc.front.read_mask;
      depth_stencil.stencilWriteMask = desc.stencil_desc.front.write_mask;
    } else {
      depth_stencil.stencilFront = toWGPUStencilFace(StencilFaceDesc {});
      depth_stencil.stencilBack = toWGPUStencilFace(StencilFaceDesc {});
      depth_stencil.stencilReadMask = 0xFF;
      depth_stencil.stencilWriteMask = 0;
    }
  }

  WGPURenderPipelineDescriptor pipeline_desc = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
  pipeline_desc.label = toStringView(program->label);
  pipeline_desc.layout = program->pipeline_layout;
  pipeline_desc.vertex.module = program->vertex_module;
  pipeline_desc.vertex.entryPoint = toStringView(program->vertex_entrypoint);
  pipeline_desc.vertex.bufferCount = buffer_count;
  pipeline_desc.vertex.buffers = buffers;
  pipeline_desc.primitive.topology =
      desc.primitive_mode == PrimitiveMode::TriangleStrip ? WGPUPrimitiveTopology_TriangleStrip : WGPUPrimitiveTopology_TriangleList;
  pipeline_desc.primitive.cullMode = WGPUCullMode_None;
  pipeline_desc.depthStencil = has_stencil ? &depth_stencil : nullptr;
  pipeline_desc.fragment = &fragment;

  const auto make = [&](WGPUIndexFormat strip_index_format) -> WGPURenderPipeline {
    pipeline_desc.primitive.stripIndexFormat = strip_index_format;
    WGPURenderPipeline handle = nullptr;
    // (Dawn returns an error object, not null: drawing with it would lose the whole frame.)
    if (!pimpl->checked({}, "a render pipeline", [&] {
          handle = wgpuDeviceCreateRenderPipeline(pimpl->device, &pipeline_desc);
          return handle != nullptr;
        })) {
      if (handle) {
        wgpuRenderPipelineRelease(handle);
      }
      return nullptr;
    }
    return handle;
  };
  auto pipeline = NewResource<WebGPUPipeline>();
  if (!pipeline) return nullptr;
  pipeline->backend = pimpl;
  pipeline->program = program;
  pipeline->desc = desc;
  pipeline->stencil_enabled = has_stencil && desc.stencil_desc.enabled;
  pipeline->pipeline = make(WGPUIndexFormat_Undefined);
  if (!pipeline->pipeline) return nullptr;
  if (desc.primitive_mode == PrimitiveMode::TriangleStrip) {
    // A strip drawn with indices restarts at the largest index of its format.
    pipeline->strip_pipelines[0] = make(WGPUIndexFormat_Uint16);
    pipeline->strip_pipelines[1] = make(WGPUIndexFormat_Uint32);
  }
  return pipeline;
}

auto WebGPUDevice::createComputePipeline(ComputePipelineDesc desc) -> Arc<Pipeline> {
  auto program = DynamicCast<WebGPUComputeProgram>(desc.program);
  if (!program || !pimpl->device) return nullptr;
  WGPUComputePipelineDescriptor pipeline_desc = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
  pipeline_desc.layout = program->pipeline_layout;
  pipeline_desc.compute.module = program->module;
  pipeline_desc.compute.entryPoint = toStringView(program->entrypoint);
  auto pipeline = NewResource<WebGPUComputePipeline>();
  if (!pipeline) return nullptr;
  pipeline->program = program;
  if (!pimpl->checked({}, "a compute pipeline", [&] {
        pipeline->pipeline = wgpuDeviceCreateComputePipeline(pimpl->device, &pipeline_desc);
        return pipeline->pipeline != nullptr;
      })) {
    return nullptr; // (the pipeline object releases the error object it may hold)
  }
  return pipeline;
}

auto WebGPUDevice::createTexture(TextureDesc desc) -> Arc<Texture> {
  const WGPUTextureFormat format = toWGPUTextureFormat(desc.pixel_format);
  if (!pimpl->device || format == WGPUTextureFormat_Undefined || desc.size.width == 0 || desc.size.height == 0) return nullptr;
  if (isTier1Format(desc.pixel_format) && !pimpl->tier1_formats) return nullptr;
  desc.mip_levels = std::clamp<uint32_t>(desc.mip_levels, 1, calculateMipLevels(desc.size.width, desc.size.height));

  const bool stencil = desc.pixel_format == PixelFormat::Stencil8;
  // Mipmaps are drawn (generateMipmap), so a texture with levels can be drawn into. 16-bit
  // normalized formats are only renderable with TextureFormatsTier1, which they need anyway.
  const bool renderable = (desc.usage & RG_TEXTURE_USAGE_RENDER_TARGET) || (desc.mip_levels > 1 && !isIntegerFormat(desc.pixel_format)) || stencil;
  WGPUTextureUsage usage = WGPUTextureUsage_CopyDst | WGPUTextureUsage_CopySrc;
  if (!stencil) usage |= WGPUTextureUsage_TextureBinding;
  if (renderable) usage |= WGPUTextureUsage_RenderAttachment;
  if (desc.usage & RG_TEXTURE_USAGE_STORAGE) usage |= WGPUTextureUsage_StorageBinding;

  WGPUTextureDescriptor texture_desc = WGPU_TEXTURE_DESCRIPTOR_INIT;
  texture_desc.label = toStringView(desc.label);
  texture_desc.usage = usage;
  texture_desc.dimension = WGPUTextureDimension_2D;
  texture_desc.size = {desc.size.width, desc.size.height, 1};
  texture_desc.format = format;
  texture_desc.mipLevelCount = desc.mip_levels;
  texture_desc.sampleCount = 1;

  auto texture = NewResource<WebGPUTexture>();
  if (!texture) return nullptr;
  texture->backend = pimpl;
  texture->format = format;
  texture->renderable = renderable;
  texture->desc = std::move(desc);
  texture->texture = wgpuDeviceCreateTexture(pimpl->device, &texture_desc);
  if (!texture->texture || !texture->makeViews()) return nullptr;
  return texture;
}

auto WebGPUDevice::createSampler(SamplerDesc desc) -> Arc<Sampler> {
  if (!pimpl->device) return nullptr;
  WGPUSamplerDescriptor sampler_desc = WGPU_SAMPLER_DESCRIPTOR_INIT;
  sampler_desc.label = toStringView(desc.label);
  sampler_desc.addressModeU = toWGPUAddressMode(desc.wrap_s);
  sampler_desc.addressModeV = toWGPUAddressMode(desc.wrap_t);
  sampler_desc.addressModeW = toWGPUAddressMode(desc.wrap_r);
  sampler_desc.magFilter = toWGPUFilter(desc.mag_filter);
  sampler_desc.minFilter = toWGPUFilter(desc.min_filter);
  sampler_desc.mipmapFilter = desc.mipmap_mode == MipmapMode::Linear ? WGPUMipmapFilterMode_Linear : WGPUMipmapFilterMode_Nearest;
  // Without mipmapping only the first level is sampled.
  sampler_desc.lodMinClamp = desc.mipmap_mode == MipmapMode::None ? 0.0f : std::max(desc.min_lod, 0.0f);
  sampler_desc.lodMaxClamp = desc.mipmap_mode == MipmapMode::None ? 0.0f : std::max(desc.max_lod, sampler_desc.lodMinClamp);
  sampler_desc.maxAnisotropy = 1;
  auto sampler = NewResource<WebGPUSampler>();
  if (!sampler) return nullptr;
  sampler->backend = pimpl;
  sampler->desc = std::move(desc);
  sampler->sampler = wgpuDeviceCreateSampler(pimpl->device, &sampler_desc);
  if (!sampler->sampler) return nullptr;
  return sampler;
}

auto WebGPUDevice::createBuffer(BufferDesc desc) -> Arc<Buffer> {
  if (!pimpl->device || desc.size == 0 || desc.usage == RG_BUFFER_USAGE_NONE) return nullptr;
  // Every buffer of regfx is written from the CPU (copyHostBuffer).
  WGPUBufferUsage usage = WGPUBufferUsage_CopyDst;
  if (desc.usage & RG_BUFFER_USAGE_TRANSFER_SRC) usage |= WGPUBufferUsage_CopySrc;
  if (desc.usage & RG_BUFFER_USAGE_VERTEX) usage |= WGPUBufferUsage_Vertex;
  if (desc.usage & RG_BUFFER_USAGE_INDEX) usage |= WGPUBufferUsage_Index;
  if (desc.usage & RG_BUFFER_USAGE_UNIFORM) usage |= WGPUBufferUsage_Uniform;
  if (desc.usage & RG_BUFFER_USAGE_STORAGE) usage |= WGPUBufferUsage_Storage;
  auto buffer = NewResource<WebGPUBuffer>();
  if (!buffer) return nullptr;
  buffer->backend = pimpl;
  buffer->size = desc.size;
  buffer->gpu_size = alignUp(desc.size, 4);
  WGPUBufferDescriptor buffer_desc = WGPU_BUFFER_DESCRIPTOR_INIT;
  buffer_desc.label = toStringView(desc.label);
  buffer_desc.usage = usage;
  buffer_desc.size = buffer->gpu_size;
  buffer->buffer = wgpuDeviceCreateBuffer(pimpl->device, &buffer_desc);
  if (!buffer->buffer) return nullptr;
  buffer->shadow.assign(buffer->gpu_size, 0);
  return buffer;
}

auto WebGPUDevice::createFence() -> Arc<Fence> {
  auto fence = NewResource<WebGPUFence>();
  if (!fence) return nullptr;
  fence->backend = pimpl;
  return fence;
}

auto WebGPUDevice::createCommandBuffer() -> Arc<CommandBuffer> {
  auto command_buffer = NewResource<WebGPUCommandBuffer>();
  if (!command_buffer) return nullptr;
  command_buffer->backend = pimpl;
  return command_buffer;
}

void WebGPUDevice::waitForAllFences(std::span<Fence*> fences, uint64_t timeout_ns) {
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
