#if defined(REGFX_GPU_D3D12)

#include <chrono>
#include <bit>
#include <regfx/backend_d3d12.hpp>

#include <dxgi1_4.h>
#include <wrl.h>
#include <util.hpp>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace regfx {

using Microsoft::WRL::ComPtr;

static auto toDXGIFormat(PixelFormat pf) -> DXGI_FORMAT {
  switch (pf) {
    case PixelFormat::Stencil8: return DXGI_FORMAT_D24_UNORM_S8_UINT;
    case PixelFormat::R8Unorm: return DXGI_FORMAT_R8_UNORM;
    case PixelFormat::R16Unorm: return DXGI_FORMAT_R16_UNORM;
    case PixelFormat::R8G8Unorm: return DXGI_FORMAT_R8G8_UNORM;
    case PixelFormat::R16G16Unorm: return DXGI_FORMAT_R16G16_UNORM;
    case PixelFormat::R16G16Uint: return DXGI_FORMAT_R16G16_UINT;
    case PixelFormat::R8G8B8A8Unorm: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case PixelFormat::R8G8B8A8UnormSrgb: return DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    case PixelFormat::B8G8R8A8Unorm: return DXGI_FORMAT_B8G8R8A8_UNORM;
    case PixelFormat::B8G8R8A8UnormSrgb: return DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
    case PixelFormat::R10G10B10A2Unorm: return DXGI_FORMAT_R10G10B10A2_UNORM;
    case PixelFormat::B10G10R10A2Unorm: return DXGI_FORMAT_UNKNOWN;
    case PixelFormat::R16G16B16A16Unorm: return DXGI_FORMAT_R16G16B16A16_UNORM;
    case PixelFormat::R16G16B16A16Uint: return DXGI_FORMAT_R16G16B16A16_UINT;
    case PixelFormat::R16G16B16A16Float: return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case PixelFormat::R32G32B32A32Float: return DXGI_FORMAT_R32G32B32A32_FLOAT;
    default: return DXGI_FORMAT_UNKNOWN;
  }
}

static auto fromDXGIFormat(DXGI_FORMAT format) -> PixelFormat {
  switch (format) {
    case DXGI_FORMAT_D24_UNORM_S8_UINT: return PixelFormat::Stencil8;
    case DXGI_FORMAT_R8_UNORM: return PixelFormat::R8Unorm;
    case DXGI_FORMAT_R16_UNORM: return PixelFormat::R16Unorm;
    case DXGI_FORMAT_R8G8_UNORM: return PixelFormat::R8G8Unorm;
    case DXGI_FORMAT_R16G16_UNORM: return PixelFormat::R16G16Unorm;
    case DXGI_FORMAT_R8G8B8A8_UNORM: return PixelFormat::R8G8B8A8Unorm;
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return PixelFormat::R8G8B8A8UnormSrgb;
    case DXGI_FORMAT_B8G8R8A8_UNORM: return PixelFormat::B8G8R8A8Unorm;
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: return PixelFormat::B8G8R8A8UnormSrgb;
    case DXGI_FORMAT_R10G10B10A2_UNORM: return PixelFormat::R10G10B10A2Unorm;
    case DXGI_FORMAT_R16G16B16A16_UNORM: return PixelFormat::R16G16B16A16Unorm;
    case DXGI_FORMAT_R16G16B16A16_FLOAT: return PixelFormat::R16G16B16A16Float;
    case DXGI_FORMAT_R16G16B16A16_UINT: return PixelFormat::R16G16B16A16Uint;
    case DXGI_FORMAT_R32G32B32A32_FLOAT: return PixelFormat::R32G32B32A32Float;
    case DXGI_FORMAT_R16G16_UINT: return PixelFormat::R16G16Uint;
    default: return PixelFormat::Unknown;
  }
}

static auto toDX12BlendFactor(BlendFactor factor) -> D3D12_BLEND {
  switch (factor) {
    case BlendFactor::Zero:                  return D3D12_BLEND_ZERO;
    case BlendFactor::One:                   return D3D12_BLEND_ONE;
    case BlendFactor::SrcColor:              return D3D12_BLEND_SRC_COLOR;
    case BlendFactor::OneMinusSrcColor:      return D3D12_BLEND_INV_SRC_COLOR;
    case BlendFactor::DstColor:              return D3D12_BLEND_DEST_COLOR;
    case BlendFactor::OneMinusDstColor:      return D3D12_BLEND_INV_DEST_COLOR;
    case BlendFactor::SrcAlpha:              return D3D12_BLEND_SRC_ALPHA;
    case BlendFactor::OneMinusSrcAlpha:      return D3D12_BLEND_INV_SRC_ALPHA;
    case BlendFactor::DstAlpha:              return D3D12_BLEND_DEST_ALPHA;
    case BlendFactor::OneMinusDstAlpha:      return D3D12_BLEND_INV_DEST_ALPHA;
    case BlendFactor::ConstantColor:         return D3D12_BLEND_BLEND_FACTOR;
    case BlendFactor::OneMinusConstantColor: return D3D12_BLEND_INV_BLEND_FACTOR;
    case BlendFactor::ConstantAlpha:         return D3D12_BLEND_BLEND_FACTOR;
    case BlendFactor::OneMinusConstantAlpha: return D3D12_BLEND_INV_BLEND_FACTOR;
    case BlendFactor::SrcAlphaSaturate:      return D3D12_BLEND_SRC_ALPHA_SAT;
    case BlendFactor::Src1Color:             return D3D12_BLEND_SRC1_COLOR;
    case BlendFactor::OneMinusSrc1Color:     return D3D12_BLEND_INV_SRC1_COLOR;
    case BlendFactor::Src1Alpha:             return D3D12_BLEND_SRC1_ALPHA;
    case BlendFactor::OneMinusSrc1Alpha:     return D3D12_BLEND_INV_SRC1_ALPHA;
    default:                                   return D3D12_BLEND_ONE;
  }
}

static auto toDX12BlendOp(BlendOp op) -> D3D12_BLEND_OP {
  switch (op) {
    case BlendOp::Add:             return D3D12_BLEND_OP_ADD;
    case BlendOp::Subtract:        return D3D12_BLEND_OP_SUBTRACT;
    case BlendOp::ReverseSubtract: return D3D12_BLEND_OP_REV_SUBTRACT;
    case BlendOp::Min:             return D3D12_BLEND_OP_MIN;
    case BlendOp::Max:             return D3D12_BLEND_OP_MAX;
    default:                         return D3D12_BLEND_OP_ADD;
  }
}

static auto toDX12CompareFunc(CompareFunc func) -> D3D12_COMPARISON_FUNC {
  switch (func) {
    case CompareFunc::Never: return D3D12_COMPARISON_FUNC_NEVER;
    case CompareFunc::Less: return D3D12_COMPARISON_FUNC_LESS;
    case CompareFunc::Equal: return D3D12_COMPARISON_FUNC_EQUAL;
    case CompareFunc::LessEqual: return D3D12_COMPARISON_FUNC_LESS_EQUAL;
    case CompareFunc::Greater: return D3D12_COMPARISON_FUNC_GREATER;
    case CompareFunc::NotEqual: return D3D12_COMPARISON_FUNC_NOT_EQUAL;
    case CompareFunc::GreaterEqual: return D3D12_COMPARISON_FUNC_GREATER_EQUAL;
    case CompareFunc::Always: return D3D12_COMPARISON_FUNC_ALWAYS;
  }
  return D3D12_COMPARISON_FUNC_ALWAYS;
}

static auto toDX12StencilOp(StencilOp op) -> D3D12_STENCIL_OP {
  switch (op) {
    case StencilOp::Keep: return D3D12_STENCIL_OP_KEEP;
    case StencilOp::Zero: return D3D12_STENCIL_OP_ZERO;
    case StencilOp::Replace: return D3D12_STENCIL_OP_REPLACE;
    case StencilOp::IncrementClamp: return D3D12_STENCIL_OP_INCR_SAT;
    case StencilOp::DecrementClamp: return D3D12_STENCIL_OP_DECR_SAT;
    case StencilOp::Invert: return D3D12_STENCIL_OP_INVERT;
    case StencilOp::IncrementWrap: return D3D12_STENCIL_OP_INCR;
    case StencilOp::DecrementWrap: return D3D12_STENCIL_OP_DECR;
  }
  return D3D12_STENCIL_OP_KEEP;
}

static auto toDX12StencilFaceDesc(const StencilFaceDesc& desc) -> D3D12_DEPTH_STENCILOP_DESC {
  D3D12_DEPTH_STENCILOP_DESC result = {};
  result.StencilFailOp = toDX12StencilOp(desc.stencil_fail_op);
  result.StencilDepthFailOp = toDX12StencilOp(desc.depth_fail_op);
  result.StencilPassOp = toDX12StencilOp(desc.pass_op);
  result.StencilFunc = toDX12CompareFunc(desc.compare_func);
  return result;
}

static auto isDX12StencilFormat(PixelFormat pf) -> bool {
  return pf == PixelFormat::Stencil8;
}

static auto toDX12Filter(FilterMode min_filter, FilterMode mag_filter, MipmapMode mip_mode) -> D3D12_FILTER {
  // D3D12_FILTER bit layout: mip = bit 0, mag = bit 2, min = bit 4 (1 = linear).
  uint32_t bits = 0;
  if (mip_mode == MipmapMode::Linear) {
    bits |= 0x1;
  }
  if (mag_filter == FilterMode::Linear) {
    bits |= 0x4;
  }
  if (min_filter == FilterMode::Linear) {
    bits |= 0x10;
  }
  return static_cast<D3D12_FILTER>(bits);
}

static auto toDX12TextureAddressMode(WrapMode mode) -> D3D12_TEXTURE_ADDRESS_MODE {
  switch (mode) {
    case WrapMode::Repeat: return D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    case WrapMode::MirrorRepeat: return D3D12_TEXTURE_ADDRESS_MODE_MIRROR;
    case WrapMode::ClampToEdge: return D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    default: return D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  }
}

static auto toDX12SamplerDesc(const SamplerDesc& desc) -> D3D12_SAMPLER_DESC {
  D3D12_SAMPLER_DESC sampler_desc = {};
  sampler_desc.Filter = toDX12Filter(desc.min_filter, desc.mag_filter, desc.mipmap_mode);
  sampler_desc.AddressU = toDX12TextureAddressMode(desc.wrap_s);
  sampler_desc.AddressV = toDX12TextureAddressMode(desc.wrap_t);
  sampler_desc.AddressW = toDX12TextureAddressMode(desc.wrap_r);
  sampler_desc.MaxAnisotropy = 1;
  sampler_desc.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
  sampler_desc.MinLOD = desc.min_lod;
  sampler_desc.MaxLOD = desc.mipmap_mode == MipmapMode::None ? desc.min_lod : desc.max_lod;
  return sampler_desc;
}

static auto toDX12PrimitiveTopology(PrimitiveMode mode) -> D3D_PRIMITIVE_TOPOLOGY {
  if (mode == PrimitiveMode::TriangleStrip) return D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP;
  return D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
}

/// Gives `object` the label of what it was made for: the name the debug layer, DRED and
/// capture tools show instead of a bare address.
static void setDebugName(ID3D12Object* object, std::string_view label) {
  if (!object || label.empty()) return;
  const int size = MultiByteToWideChar(CP_UTF8, 0, label.data(), static_cast<int>(label.size()), nullptr, 0);
  if (size <= 0) return;
  std::wstring name(static_cast<size_t>(size), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, label.data(), static_cast<int>(label.size()), name.data(), size);
  object->SetName(name.c_str());
}

static auto toUtf8(std::wstring_view value) -> std::string {
  if (value.empty()) return {};
  int size = WideCharToMultiByte(
      CP_UTF8,
      0,
      value.data(),
      static_cast<int>(value.size()),
      nullptr,
      0,
      nullptr,
      nullptr
  );
  std::string result(size, '\0');
  WideCharToMultiByte(
      CP_UTF8,
      0,
      value.data(),
      static_cast<int>(value.size()),
      result.data(),
      size,
      nullptr,
      nullptr
  );
  return result;
}

constexpr uint32_t RG_MAX_BINDINGS = 32;

struct DX12DescriptorAllocation {
  D3D12_CPU_DESCRIPTOR_HANDLE cpu = {};
  D3D12_GPU_DESCRIPTOR_HANDLE gpu = {};
  UINT index = UINT_MAX;
};

/// Descriptor heap suballocator. A shader-visible heap must stay one heap (it is bound as a
/// whole), so its capacity is fixed; CPU-only heaps (RTV / DSV) are addressed by handle alone,
/// so they grow by adding chunks instead of failing once the initial heap is full.
class DX12DescriptorAllocator {
private:
  struct Chunk {
    ComPtr<ID3D12DescriptorHeap> heap;
    D3D12_CPU_DESCRIPTOR_HANDLE cpu_start = {};
    D3D12_GPU_DESCRIPTOR_HANDLE gpu_start = {};
  };

  ID3D12Device* device = nullptr;
  D3D12_DESCRIPTOR_HEAP_TYPE type = {};
  std::vector<Chunk> chunks;

  UINT descriptor_size = 0;
  UINT chunk_capacity = 0; // descriptors per chunk
  UINT used = 0;           // highest index handed out (never reused directly)
  bool has_gpu = false;
  bool growable = false;

  std::vector<UINT> free_indices;
  /// Textures and samplers are made and let go of on whatever thread the application uses.
  std::mutex mutex;

  auto addChunk() -> bool {
    D3D12_DESCRIPTOR_HEAP_DESC desc = {};
    desc.NumDescriptors = chunk_capacity;
    desc.Type = type;
    desc.Flags = has_gpu ? D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE : D3D12_DESCRIPTOR_HEAP_FLAG_NONE;

    Chunk chunk;
    if (FAILED(device->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&chunk.heap))) || !chunk.heap) {
      return false;
    }
    chunk.cpu_start = chunk.heap->GetCPUDescriptorHandleForHeapStart();
    if (has_gpu) {
      chunk.gpu_start = chunk.heap->GetGPUDescriptorHandleForHeapStart();
    }
    chunks.push_back(std::move(chunk));
    return true;
  }

public:
  void init(
      ID3D12Device* device_in,
      D3D12_DESCRIPTOR_HEAP_TYPE type_in,
      UINT capacity,
      bool shader_visible) {

    device = device_in;
    type = type_in;
    has_gpu = shader_visible;
    growable = !shader_visible;
    chunk_capacity = capacity ? capacity : 1;
    descriptor_size = device->GetDescriptorHandleIncrementSize(type);
    addChunk();
  }

  auto allocate() -> DX12DescriptorAllocation {
    std::lock_guard lock(mutex);
    UINT index;

    if (!free_indices.empty()) {
      index = free_indices.back();
      free_indices.pop_back();
    } else {
      if (used >= chunk_capacity * static_cast<UINT>(chunks.size())) {
        // A shader-visible heap cannot grow: the descriptor table it backs is bound as one heap.
        if (!growable || !addChunk()) return {};
      }
      index = used++;
    }

    const UINT chunk_index = index / chunk_capacity;
    const UINT slot = index % chunk_capacity;
    if (chunk_index >= chunks.size()) return {};
    const Chunk& chunk = chunks[chunk_index];

    DX12DescriptorAllocation a = {};
    a.index = index;
    a.cpu.ptr = chunk.cpu_start.ptr + slot * descriptor_size;

    if (has_gpu) {
      a.gpu.ptr = chunk.gpu_start.ptr + slot * descriptor_size;
    }

    return a;
  }

  inline void free(const DX12DescriptorAllocation& allocation) {
    free(allocation.index);
  }

  void free(UINT index) {
    if (index == UINT_MAX) return;
    std::lock_guard lock(mutex);
    free_indices.push_back(index);
  }

  /// Handed out and not given back.
  auto liveCount() -> UINT {
    std::lock_guard lock(mutex);
    return used - static_cast<UINT>(free_indices.size());
  }

  /// Only meaningful for a shader-visible (non-growable) allocator.
  auto getHeap() const -> ID3D12DescriptorHeap* {
    return chunks.empty() ? nullptr : chunks.front().heap.Get();
  }
};

// The GPU trace (DX12GpuTrace) is compiled in only with REGFX_GPU_TRACE=ON: without it the
// backend makes no timestamp queries, builds no span names and reads no environment.
#if defined(REGFX_ENABLE_GPU_TRACE)
#define RG_GPU_TRACE(call) call
#else
#define RG_GPU_TRACE(call) ((void) 0)
#endif

#if defined(REGFX_ENABLE_GPU_TRACE)
/// GPU time by pass and program, from timestamp queries (REGFX_GPU_TRACE=<buffers per report>,
/// off by default). A command buffer marks the start of a span wherever what it draws changes
/// - a pass begins, another program is set - and the time to the next mark is that span's.
/// The marks of a buffer are read back when it is next reset, which a caller only does once
/// the GPU has run it. Summed over the device and printed to stderr every so many buffers.
class DX12GpuTrace {
public:
  static constexpr UINT MAX_MARKS = 4096;

  struct Span {
    std::string key;
    uint32_t draws = 0;
    uint64_t instances = 0;
  };

  struct Stat {
    double ms = 0.0;
    uint64_t spans = 0;
    uint64_t draws = 0;
    uint64_t instances = 0;
  };

  bool enabled = false;
  uint32_t report_every = 0;
  double ms_per_tick = 0.0;

  std::mutex mutex;
  std::unordered_map<std::string, Stat> stats;
  uint32_t buffers = 0;
  double total_ms = 0.0;

  void init(ID3D12CommandQueue* queue) {
    const char* env = std::getenv("REGFX_GPU_TRACE");
    if (!env || !*env) return;
    const int every = std::atoi(env);
    if (every <= 0) return;
    UINT64 frequency = 0;
    if (FAILED(queue->GetTimestampFrequency(&frequency)) || frequency == 0) return;
    ms_per_tick = 1000.0 / static_cast<double>(frequency);
    report_every = static_cast<uint32_t>(every);
    enabled = true;
  }

  /// `ticks` has one more entry than `spans`: the mark that ended the last of them.
  void collect(const std::vector<Span>& spans, const UINT64* ticks) {
    if (spans.empty()) return;
    std::lock_guard lock(mutex);
    const UINT64 first = ticks[0], last = ticks[spans.size()];
    if (last < first) return; // the buffer was reset before the GPU ran it
    for (size_t i = 0; i < spans.size(); i++) {
      if (ticks[i + 1] < ticks[i]) continue;
      Stat& stat = stats[spans[i].key];
      stat.ms += static_cast<double>(ticks[i + 1] - ticks[i]) * ms_per_tick;
      stat.spans++;
      stat.draws += spans[i].draws;
      stat.instances += spans[i].instances;
    }
    total_ms += static_cast<double>(last - first) * ms_per_tick;
    if (++buffers >= report_every) {
      report();
    }
  }

  void report() {
    std::vector<std::pair<std::string, Stat>> rows(stats.begin(), stats.end());
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
    const double n = static_cast<double>(buffers);
    std::fprintf(stderr, "regfx gpu trace: %u command buffers, %.4f ms GPU each\n", buffers, total_ms / n);
    std::fprintf(stderr, "  %8s %6s %8s %8s %10s  %s\n", "ms", "%", "spans", "draws", "instances", "target | program  (per buffer)");
    for (const auto& [key, stat] : rows) {
      std::fprintf(stderr, "  %8.4f %5.1f%% %8.2f %8.2f %10.1f  %s\n", stat.ms / n, total_ms > 0.0 ? 100.0 * stat.ms / total_ms : 0.0,
                   static_cast<double>(stat.spans) / n, static_cast<double>(stat.draws) / n,
                   static_cast<double>(stat.instances) / n, key.c_str());
    }
    std::fflush(stderr);
    stats.clear();
    buffers = 0;
    total_ms = 0.0;
  }
};
#endif

class DX12DevicePrivate;

/// Whether `hr` is a success. A failure of `call` is written to stderr, and one that says the
/// device was removed makes it lost (see Device::isLost); that is told once, with the reason.
static auto checkResult(DX12DevicePrivate* device, HRESULT hr, const char* call) -> bool;

/// Device::isLost of `device`.
static auto isDeviceLost(const DX12DevicePrivate* device) -> bool;
/// A command list and its allocator, kept until the queue has run the submission that ended at
/// `value` of the device's retire fence (0: never submitted, let go of now).
static void retireList(DX12DevicePrivate* device, ComPtr<ID3D12CommandAllocator>&& allocator,
                       ComPtr<ID3D12GraphicsCommandList>&& list, UINT64 value);
/// Blocks until the submission that ended at `value` of the retire fence has run.
static void waitForSubmission(DX12DevicePrivate* device, UINT64 value);

class DX12Resource {
public:
  ComPtr<ID3D12Resource> resource = {};
  D3D12_RESOURCE_STATES current_state = D3D12_RESOURCE_STATE_COMMON;

  void transitionResource(ID3D12GraphicsCommandList* command_list, D3D12_RESOURCE_STATES new_state) {
    if (current_state == new_state) return;

    D3D12_RESOURCE_BARRIER barrier = {};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
    barrier.Transition.pResource = resource.Get();
    barrier.Transition.StateBefore = current_state;
    barrier.Transition.StateAfter = new_state;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

    command_list->ResourceBarrier(1, &barrier);
    current_state = new_state;
  }
};

class DX12Texture : public DX12Resource, public Texture {
public:
  DX12DevicePrivate* pimpl = nullptr;
  DXGI_FORMAT format = {};
  TextureDesc desc = {};
  bool present_after_render = false;
  bool is_stencil = false;

  DX12DescriptorAllocation srv;
  DX12DescriptorAllocation rtv;
  DX12DescriptorAllocation dsv;

  DX12Texture() = default;
  ~DX12Texture() override;

  /// RTV for this texture, created on first use. Render targets outnumber the ones actually
  /// rendered to in a frame (pooled layers, cached masks), so the descriptor is only spent
  /// when the texture really becomes an attachment. Null handle if the heap is exhausted.
  auto rtvHandle() -> D3D12_CPU_DESCRIPTOR_HANDLE;

  auto getDesc() const -> const TextureDesc& final {
    return desc;
  }
};

class DX12Sampler : public Sampler {
public:
  DX12DevicePrivate* pimpl = nullptr;
  SamplerDesc desc = {};
  DX12DescriptorAllocation sampler = {};

  ~DX12Sampler() override;

  auto getDesc() const -> const SamplerDesc& final {
    return desc;
  }
};

class DX12Buffer : public DX12Resource, public Buffer {
public:
  DX12DevicePrivate* pimpl = nullptr;
  size_t size = 0;
  uint8_t* mapped_data = nullptr;
  D3D12_GPU_VIRTUAL_ADDRESS gpu_address = 0;

  /// GetGPUVirtualAddress() is a call into the driver, and a buffer is asked for its address
  /// on every bind and every draw: ask once.
  auto gpuAddress() -> D3D12_GPU_VIRTUAL_ADDRESS {
    if (gpu_address == 0 && resource) {
      gpu_address = resource->GetGPUVirtualAddress();
    }
    return gpu_address;
  }

  explicit DX12Buffer() {}

  /// Like a texture, the resource is kept until the GPU is done with it: a transient page
  /// or an instance buffer is often let go of right after the commands that read it were
  /// recorded, and Direct3D 12 keeps nothing alive for the GPU. A buffer freed under a
  /// running command list is a page fault, and the device is removed.
  ~DX12Buffer() override;

  void copyHostBuffer(size_t offset, ByteView bytes) final {
    const uint8_t* data = bytes.data();
    const size_t len = bytes.size();
    RG_CHECK(data);
    RG_CHECK(len > 0);
    RG_CHECK(offset <= size && len <= size - offset);
    // A range past the end is a write past the mapping: refused in release builds too.
    if (!data || len == 0 || offset > size || len > size - offset || !resource) return;

    if (mapped_data) {
      memcpy(mapped_data + offset, data, len);
    } else {
      uint8_t* temp_mapped = nullptr;
      D3D12_RANGE read_range = {0, 0};

      HRESULT hr = resource->Map(0, &read_range, reinterpret_cast<void**>(&temp_mapped));
      if (SUCCEEDED(hr)) {
        memcpy(temp_mapped + offset, data, len);

        D3D12_RANGE write_range = {offset, offset + len};
        resource->Unmap(0, &write_range);
      }
    }
  }

  auto getMappedData() -> uint8_t* final { return mapped_data; }
};

/// The root parameter of every binding of a program. Looked up on each bind, so it is an
/// array by binding number and not a hash map.
class DX12BindingLocations {
  std::array<int32_t, RG_MAX_BINDINGS> locations;

public:
  DX12BindingLocations() { locations.fill(-1); }

  void set(uint8_t binding, uint32_t location) {
    RG_CHECK(binding < RG_MAX_BINDINGS);
    if (binding < RG_MAX_BINDINGS) {
      locations[binding] = static_cast<int32_t>(location);
    }
  }

  /// -1 if the program has no such binding.
  auto find(uint8_t binding) const -> int32_t {
    return binding < RG_MAX_BINDINGS ? locations[binding] : -1;
  }
};

class DX12RenderProgram : public Program {
public:
  std::vector<uint8_t> vertex_dxil;
  std::vector<uint8_t> fragment_dxil;
  ComPtr<ID3D12RootSignature> root_signature;
#if defined(REGFX_ENABLE_GPU_TRACE)
  std::string label;
#endif
  std::vector<D3D12_INPUT_ELEMENT_DESC> input_elements;
  DX12BindingLocations texture_locations;
  DX12BindingLocations sampler_locations;
  DX12BindingLocations ubo_locations;
  uint32_t geometry_stride = 0;
  uint32_t instance_stride = 0;

  DX12RenderProgram() {}
  ~DX12RenderProgram() override = default;
};

class DX12RenderPipeline : public Pipeline {
public:
  Arc<DX12RenderProgram> program;
  ComPtr<ID3D12PipelineState> pso;
  D3D12_PRIMITIVE_TOPOLOGY primitive_topology = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
  bool stencil_enabled = false;

  ~DX12RenderPipeline() override = default;
};

class DX12ComputeProgram : public Program {
public:
  std::vector<uint8_t> compute_dxil;
  ComPtr<ID3D12RootSignature> root_signature;
  std::unordered_map<uint8_t, uint32_t> texture_locations;
  std::unordered_map<uint8_t, uint32_t> sampler_locations;
  std::unordered_map<uint8_t, uint32_t> ubo_locations;
  std::unordered_map<uint8_t, uint32_t> storage_locations;

  DX12ComputeProgram() {}
  ~DX12ComputeProgram() override = default;
};

class DX12ComputePipeline : public Pipeline {
public:
  Arc<DX12ComputeProgram> program;
  ComPtr<ID3D12PipelineState> pso;
  ~DX12ComputePipeline() override = default;
};

/// The events threads wait for fences with: one per waiting thread, not per fence. A fence may
/// be waited for on two threads at once (a presenting thread and the one recycling transient
/// memory), and an auto-reset event shared by both loses a wakeup when one thread's ResetEvent
/// clears the signal meant for the other.
///
/// An event is never closed, a thread that ends hands its event to the next one: a wait that
/// timed out leaves its SetEventOnCompletion with the fence, which sets the event whenever the
/// fence gets there -- by then a closed handle may name something else entirely.
class DX12WaitEvents {
public:
  /// The event of the calling thread, or null where none could be made.
  static auto ofThread() -> HANDLE {
    struct Slot {
      HANDLE handle = pool().take();
      ~Slot() { pool().give(handle); }
    };
    static thread_local Slot slot;
    return slot.handle;
  }

private:
  std::mutex mutex;
  std::vector<HANDLE> idle;

  /// Never destroyed: threads may end, and give their event back, after the statics are gone.
  static auto pool() -> DX12WaitEvents& {
    static auto* events = new DX12WaitEvents();
    return *events;
  }

  auto take() -> HANDLE {
    {
      std::lock_guard lock(mutex);
      if (!idle.empty()) {
        HANDLE handle = idle.back();
        idle.pop_back();
        return handle;
      }
    }
    HANDLE handle = CreateEvent(nullptr, FALSE, FALSE, nullptr);
    if (!handle) {
      std::fprintf(stderr, "regfx d3d12: CreateEvent failed: %lu\n", GetLastError());
    }
    return handle;
  }

  void give(HANDLE handle) {
    if (!handle) return;
    std::lock_guard lock(mutex);
    idle.push_back(handle);
  }
};

/// Blocks the calling thread until `fence` has reached `value` or `timeout_ns` has passed
/// (UINT64_MAX: for as long as it takes). True when the fence got there.
static auto waitForFenceValue(ID3D12Fence* fence, UINT64 value, uint64_t timeout_ns) -> bool {
  if (fence->GetCompletedValue() >= value) return true;
  // Nothing to wait for, and nothing left behind with the fence.
  if (timeout_ns == 0) return false;
  const bool forever = timeout_ns == UINT64_MAX;
  HANDLE event = DX12WaitEvents::ofThread();
  if (!event) {
    // Without an event SetEventOnCompletion itself waits, and only without a limit.
    return forever && SUCCEEDED(fence->SetEventOnCompletion(value, nullptr)) && fence->GetCompletedValue() >= value;
  }
  const auto start = std::chrono::steady_clock::now();
  ResetEvent(event);
  if (FAILED(fence->SetEventOnCompletion(value, event))) return fence->GetCompletedValue() >= value;
  for (;;) {
    DWORD timeout_ms = INFINITE;
    if (!forever) {
      const auto elapsed = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
      const uint64_t remaining = elapsed < timeout_ns ? timeout_ns - elapsed : 0;
      // Rounded up, and never INFINITE (0xFFFFFFFF) by truncation.
      timeout_ms = static_cast<DWORD>(std::min<uint64_t>(remaining / 1000000 + (remaining % 1000000 != 0 ? 1 : 0), INFINITE - 1));
    }
    const DWORD result = WaitForSingleObject(event, timeout_ms);
    if (fence->GetCompletedValue() >= value) return true;
    if (result == WAIT_FAILED) {
      std::fprintf(stderr, "regfx d3d12: WaitForSingleObject failed: %lu\n", GetLastError());
      return false;
    }
    if (result != WAIT_OBJECT_0) return false;
    // Woken, and not there: that was what an earlier wait of this thread, one that timed out,
    // left with its fence. Ours is still to come.
  }
}

class DX12Fence : public Fence {
public:
  const DX12DevicePrivate* owner = nullptr;
  ComPtr<ID3D12Fence> fence;
  UINT64 signal_value = 0;
  bool submitted = false;

  ~DX12Fence() override = default;

  void wait(uint64_t timeout_ns) final {
    if (!fence || !submitted || isDeviceLost(owner)) return;
    waitForFenceValue(fence.Get(), signal_value, timeout_ns);
  }

  void reset() final {
    if (!fence) return;
    if (submitted && !isDeviceLost(owner) && fence->GetCompletedValue() < signal_value) {
      return;
    }
    submitted = false;
  }

  /// A fence of a lost device counts as signaled: what it waits for will never run.
  auto isSignaled() -> bool final {
    return submitted && fence && (isDeviceLost(owner) || fence->GetCompletedValue() >= signal_value);
  }

  auto isPending() -> bool final {
    return submitted && fence && !isSignaled();
  }
};

class DX12RenderPass;
class DX12BlitPass;
class DX12ComputePass;

class DX12CommandBuffer : public CommandBuffer {
public:
  DX12DevicePrivate* owner = nullptr;
  /// DX12DevicePrivate::pending_lists: what is retired while a list is recorded, or is
  /// recorded and not submitted yet, is kept until that list has been submitted and has run.
  std::atomic<uint32_t>* pending_lists = nullptr;
  ComPtr<ID3D12Device> device;
  ComPtr<ID3D12CommandAllocator> cmd_allocator;
  ComPtr<ID3D12GraphicsCommandList> cmd_list;
  ID3D12DescriptorHeap* srv_heap = nullptr;
  ID3D12DescriptorHeap* sampler_heap = nullptr;
  DX12DescriptorAllocation default_sampler = {};
  bool recording = false;
  bool closed = false;  // the last end() closed the list: it may be submitted
  bool pending = false; // counted in pending_lists: opened since it was last submitted
  /// The retire fence's value signaled behind the last submission of this list (0: none yet).
  /// Until the fence is there the GPU may still run it: its allocator cannot be reset, nor it
  /// or the allocator let go of (Direct3D 12 keeps neither alive for the GPU).
  UINT64 submitted_value = 0;
#if defined(REGFX_ENABLE_GPU_TRACE)
  // GPU trace (see DX12GpuTrace): null unless it is on.
  DX12GpuTrace* trace = nullptr;
  ComPtr<ID3D12QueryHeap> trace_heap;
  ComPtr<ID3D12Resource> trace_readback;
  std::vector<DX12GpuTrace::Span> trace_spans;
  bool trace_resolved = false;
#endif
  std::vector<UniquePtr<DX12RenderPass>> render_pass_pool;
  std::vector<UniquePtr<DX12BlitPass>> blit_pass_pool;
  std::vector<UniquePtr<DX12ComputePass>> compute_pass_pool;

public:
  explicit DX12CommandBuffer() {}
  ~DX12CommandBuffer() override {
    if (recording) {
      cmd_list->Close();
      recording = false;
    }
    setPending(false);
    // A buffer may be dropped right after its submit, while the GPU runs it: the allocator
    // holds the commands, so both wait for the queue like a retired texture does.
    retireList(owner, std::move(cmd_allocator), std::move(cmd_list), submitted_value);
  }

  void setPending(bool value) {
    if (pending == value) return;
    pending = value;
    if (!pending_lists) return;
    if (value) {
      pending_lists->fetch_add(1, std::memory_order_acq_rel);
    } else {
      pending_lists->fetch_sub(1, std::memory_order_acq_rel);
    }
  }

  /// Opens the list for recording: what begin() and reset() share.
  void open() {
    closed = false;
    // Before anything is recorded: what is retired from now on may be used by it.
    setPending(true);
    // The allocator's memory is the last submission's commands: not reset under the GPU.
    waitForSubmission(owner, submitted_value);
    RG_GPU_TRACE(traceCollect());
    if (!checkResult(owner, cmd_allocator->Reset(), "ID3D12CommandAllocator::Reset")) return;
    if (!checkResult(owner, cmd_list->Reset(cmd_allocator.Get(), nullptr), "ID3D12GraphicsCommandList::Reset")) return;
    ID3D12DescriptorHeap* heaps[] = {srv_heap, sampler_heap};
    UINT heap_count = sampler_heap ? 2 : (srv_heap ? 1 : 0);
    if (heap_count) {
      cmd_list->SetDescriptorHeaps(heap_count, heaps);
    }
    recording = true;
    RG_GPU_TRACE(traceMark("(between passes)"));
  }

  /// Ends the span being timed and starts `key`.
#if defined(REGFX_ENABLE_GPU_TRACE)
  void traceMark(std::string key) {
    if (!trace || trace_spans.size() + 1 >= DX12GpuTrace::MAX_MARKS) return;
    if (!trace_spans.empty() && trace_spans.back().key == key) return;
    cmd_list->EndQuery(trace_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, static_cast<UINT>(trace_spans.size()));
    trace_spans.push_back({std::move(key), 0, 0});
  }

  void traceDraw(uint32_t instances) {
    if (!trace || trace_spans.empty()) return;
    trace_spans.back().draws++;
    trace_spans.back().instances += instances;
  }

  void traceEnd() {
    if (!trace || trace_spans.empty()) return;
    const UINT marks = static_cast<UINT>(trace_spans.size()) + 1;
    cmd_list->EndQuery(trace_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, marks - 1);
    cmd_list->ResolveQueryData(trace_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, marks, trace_readback.Get(), 0);
    trace_resolved = true;
  }

  /// What the last run of the buffer took, before it is recorded into again.
  void traceCollect() {
    if (!trace) return;
    if (trace_resolved) {
      const D3D12_RANGE read = {0, (trace_spans.size() + 1) * sizeof(UINT64)};
      void* data = nullptr;
      if (SUCCEEDED(trace_readback->Map(0, &read, &data)) && data) {
        trace->collect(trace_spans, static_cast<const UINT64*>(data));
        const D3D12_RANGE written = {0, 0};
        trace_readback->Unmap(0, &written);
      }
    }
    trace_resolved = false;
    trace_spans.clear();
  }
#endif

  void begin() final {
    if (recording) return;
    open();
  }

  /// A list that failed to close is not submitted (DX12Queue::submit drops it), but it does
  /// not record any more either.
  void end() final {
    if (!recording) return;
    RG_GPU_TRACE(traceEnd());
    closed = checkResult(owner, cmd_list->Close(), "ID3D12GraphicsCommandList::Close");
    recording = false;
  }

  /// Drops whatever was recorded; begin() opens the list again. Not opened here: a list counts
  /// in pending_lists while it is open, and nothing retired while any list is pending is let go
  /// of. Context keeps the command buffers of finished uploads reset and idle, so a reset that
  /// opened them held every retired texture -- and its shader-visible descriptor -- forever.
  void reset() final {
    if (recording) {
      cmd_list->Close();
      recording = false;
    }
    closed = false;
    // Never submitted now, so nothing it recorded will run.
    setPending(false);
  }

  auto beginRenderPass(RenderPassDesc desc) -> RenderPassEncoder* final;

  void endRenderPass(RenderPassEncoder* render_pass) final;

  auto beginBlitPass() -> BlitPassEncoder* final;

  void endBlitPass(BlitPassEncoder* blit_pass) final;

  auto beginComputePass() -> ComputePassEncoder* final;

  void endComputePass(ComputePassEncoder* compute_pass) final;
};

class DX12RenderPass : public RenderPassEncoder {
public:
  DX12CommandBuffer& command_encoder;
  DX12Texture* render_target = nullptr;
  DX12Texture* render_target1 = nullptr; // RenderPassDesc::color_attachment1
  DX12Texture* stencil_target = nullptr;
  uint32_t stencil_reference = 0;

  Arc<DX12RenderPipeline> pipeline;
  uint32_t element_count = 0;
  uint32_t instance_count = 0;

  IndexType index_type = IndexType::None;

  BufferView vertex_buffer;
  BufferView index_buffer;
  BufferView instance_buffer;
  std::array<DX12Sampler*, RG_MAX_BINDINGS> bound_samplers;

  // What the command list was last given. Consecutive draws of a canvas differ in little
  // (often one texture), and every call that repeats what is already set costs as much as
  // one that changes it. So binds only note what is wanted, and a draw sends what differs.
  // A root argument stays valid while the root signature does: setting a pipeline of the
  // same program keeps them all.
  static constexpr uint32_t MAX_ROOT_ARGUMENTS = 64;
  enum class RootKind : uint8_t {
    Table,
    Cbv,
  };
  struct RootArgument {
    UINT64 wanted = 0;
    UINT64 applied = 0; // 0: nothing set yet
    RootKind kind = RootKind::Table;
  };
  std::array<RootArgument, MAX_ROOT_ARGUMENTS> root_arguments;
  uint64_t root_dirty = 0; // arguments whose `wanted` was written since the last draw
  // Arguments that were bound to nothing (a texture or buffer that could not be made: out
  // of memory, a lost device). A draw that would read them is dropped, not sent with
  // whatever the argument held before or with an address of zero.
  uint64_t root_missing = 0;
  ID3D12PipelineState* applied_pso = nullptr;
  ID3D12RootSignature* applied_root_signature = nullptr;
  D3D12_PRIMITIVE_TOPOLOGY applied_topology = D3D_PRIMITIVE_TOPOLOGY_UNDEFINED;
  D3D12_VERTEX_BUFFER_VIEW applied_vertices = {};
  D3D12_VERTEX_BUFFER_VIEW applied_instances = {};
  D3D12_INDEX_BUFFER_VIEW applied_indices = {};
  D3D12_RECT applied_scissor = {};
  bool scissor_applied = false;

#if defined(REGFX_ENABLE_GPU_TRACE)
  std::string trace_target;
#endif

  explicit DX12RenderPass(DX12CommandBuffer& command_encoder) : command_encoder(command_encoder) {
    bound_samplers.fill(nullptr);
  }
  ~DX12RenderPass() override = default;

  void resetState() {
    render_target = nullptr;
    render_target1 = nullptr;
    stencil_target = nullptr;
    pipeline = nullptr;
    element_count = 0;
    instance_count = 0;
    index_type = IndexType::None;
    vertex_buffer = {};
    index_buffer = {};
    instance_buffer = {};
    stencil_reference = 0;
    bound_samplers.fill(nullptr);
    // Other passes used the command list since: nothing on it is known.
    root_arguments.fill(RootArgument {});
    root_dirty = 0;
    root_missing = 0;
    applied_pso = nullptr;
    applied_root_signature = nullptr;
    applied_topology = D3D_PRIMITIVE_TOPOLOGY_UNDEFINED;
    applied_vertices = {};
    applied_instances = {};
    applied_indices = {};
    scissor_applied = false;
  }

  void applyRootArgument(uint32_t index, RootKind kind, UINT64 value) {
    if (kind == RootKind::Cbv) {
      command_encoder.cmd_list->SetGraphicsRootConstantBufferView(index, value);
    } else {
      command_encoder.cmd_list->SetGraphicsRootDescriptorTable(index, D3D12_GPU_DESCRIPTOR_HANDLE {value});
    }
  }

  void setRootArgument(uint32_t index, RootKind kind, UINT64 value) {
    if (index >= MAX_ROOT_ARGUMENTS) {
      applyRootArgument(index, kind, value);
      return;
    }
    RootArgument& argument = root_arguments[index];
    argument.wanted = value;
    argument.kind = kind;
    root_dirty |= uint64_t {1} << index;
    root_missing &= ~(uint64_t {1} << index);
  }

  void setRootArgumentMissing(int32_t index) {
    if (index >= 0 && index < static_cast<int32_t>(MAX_ROOT_ARGUMENTS)) {
      root_missing |= uint64_t {1} << index;
    }
  }

  void flushRootArguments() {
    for (uint64_t dirty = root_dirty; dirty != 0; dirty &= dirty - 1) {
      const uint32_t index = static_cast<uint32_t>(std::countr_zero(dirty));
      RootArgument& argument = root_arguments[index];
      if (argument.wanted == argument.applied) continue;
      applyRootArgument(index, argument.kind, argument.wanted);
      argument.applied = argument.wanted;
    }
    root_dirty = 0;
  }

  void setRenderTarget(DX12Texture* color_texture, DX12Texture* color_texture1, DX12Texture* stencil_texture) {
    render_target = color_texture;
    render_target1 = color_texture1;
    stencil_target = stencil_texture;
    if (render_target) {
      render_target->transitionResource(
        command_encoder.cmd_list.Get(),
        D3D12_RESOURCE_STATE_RENDER_TARGET
      );
    }
    if (render_target1) {
      render_target1->transitionResource(command_encoder.cmd_list.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET);
    }
    D3D12_CPU_DESCRIPTOR_HANDLE rtv_handles[2] = {
      render_target ? render_target->rtvHandle() : D3D12_CPU_DESCRIPTOR_HANDLE {},
      render_target1 ? render_target1->rtvHandle() : D3D12_CPU_DESCRIPTOR_HANDLE {},
    };
    const D3D12_CPU_DESCRIPTOR_HANDLE rtv_handle = rtv_handles[0];
    D3D12_CPU_DESCRIPTOR_HANDLE* dsv_handle = nullptr;
    D3D12_CPU_DESCRIPTOR_HANDLE stencil_handle = {};
    if (stencil_target) {
      stencil_target->transitionResource(command_encoder.cmd_list.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE);
      stencil_handle = stencil_target->dsv.cpu;
      dsv_handle = &stencil_handle;
    }
    if (render_target && rtv_handle.ptr != 0) {
      const UINT count = rtv_handles[1].ptr != 0 ? 2 : 1;
      command_encoder.cmd_list->OMSetRenderTargets(count, rtv_handles, FALSE, dsv_handle);
    }
  }

  void setPipeline(const Arc<Pipeline>& pipeline_ptr) final {
    if (pipeline.get() != pipeline_ptr.get()) {
      pipeline = DynamicCast<DX12RenderPipeline>(pipeline_ptr);
    }
    bound_samplers.fill(nullptr);
#if defined(REGFX_ENABLE_GPU_TRACE)
    if (pipeline && command_encoder.trace) {
      RG_GPU_TRACE(command_encoder.traceMark(trace_target + " | " + (pipeline->program->label.empty() ? "?" : pipeline->program->label)));
    }
#endif
    if (pipeline) {
      auto* cmd_list = command_encoder.cmd_list.Get();
      if (pipeline->pso.Get() != applied_pso) {
        applied_pso = pipeline->pso.Get();
        cmd_list->SetPipelineState(applied_pso);
      }
      ID3D12RootSignature* root_signature = pipeline->program->root_signature.Get();
      if (root_signature != applied_root_signature) {
        // A new root signature drops every argument of the old one.
        applied_root_signature = root_signature;
        cmd_list->SetGraphicsRootSignature(root_signature);
        root_arguments.fill(RootArgument {});
        root_dirty = 0;
        root_missing = 0;
      }
      if (pipeline->primitive_topology != applied_topology) {
        applied_topology = pipeline->primitive_topology;
        cmd_list->IASetPrimitiveTopology(applied_topology);
      }
      if (pipeline->stencil_enabled) {
        cmd_list->OMSetStencilRef(static_cast<UINT>(stencil_reference));
      }
    }
  }

  void setViewport(Viewport viewport) final {
    D3D12_VIEWPORT d3d12_viewport;
    d3d12_viewport.TopLeftX = viewport.x;
    d3d12_viewport.TopLeftY = viewport.y;
    d3d12_viewport.Width = viewport.width;
    d3d12_viewport.Height = viewport.height;
    d3d12_viewport.MinDepth = 0.0f;
    d3d12_viewport.MaxDepth = 1.0f;
    command_encoder.cmd_list->RSSetViewports(1, &d3d12_viewport);
  }

  void setScissor(Scissor scissor) final {
    D3D12_RECT rect;
    rect.left = static_cast<LONG>(scissor.x);
    rect.top = static_cast<LONG>(scissor.y);
    rect.right = static_cast<LONG>(scissor.x + scissor.width);
    rect.bottom = static_cast<LONG>(scissor.y + scissor.height);
    if (scissor_applied && rect.left == applied_scissor.left && rect.top == applied_scissor.top &&
        rect.right == applied_scissor.right && rect.bottom == applied_scissor.bottom) {
      return;
    }
    applied_scissor = rect;
    scissor_applied = true;
    command_encoder.cmd_list->RSSetScissorRects(1, &rect);
  }

  void setElementCount(uint32_t count) final {
    element_count = count;
  }

  void setInstanceCount(uint32_t count) final {
    instance_count = count;
  }

  void setIndexType(IndexType type) final {
    index_type = type;
  }

  void setVertexBuffer(BufferView buffer_view) final {
    vertex_buffer = std::move(buffer_view);
  }

  void setIndexBuffer(BufferView buffer_view) final {
    index_buffer = std::move(buffer_view);
  }

  void setInstanceBuffer(BufferView buffer_view) final {
    instance_buffer = std::move(buffer_view);
  }

  void bindTexture(uint8_t binding, const Arc<Texture>& texture_ptr) final {
    RG_CHECK(pipeline);
    RG_CHECK(binding < RG_MAX_BINDINGS);
    if (!pipeline || binding >= RG_MAX_BINDINGS) return;
    const DX12RenderProgram& program = *pipeline->program;
    const int32_t location = program.texture_locations.find(binding);
    RG_CHECK(location >= 0);
    if (location < 0) return;
    auto* texture = DynamicCast<DX12Texture>(texture_ptr.get());
    if (!texture || !texture->resource || texture->srv.gpu.ptr == 0) {
      setRootArgumentMissing(location);
      return;
    }
    texture->transitionResource(
      command_encoder.cmd_list.Get(),
      D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
    );
    setRootArgument(static_cast<uint32_t>(location), RootKind::Table, texture->srv.gpu.ptr);
    const int32_t sampler_location = program.sampler_locations.find(binding);
    if (sampler_location >= 0) {
      auto* bound_sampler = bound_samplers[binding];
      auto sampler_gpu = bound_sampler ? bound_sampler->sampler.gpu : command_encoder.default_sampler.gpu;
      setRootArgument(static_cast<uint32_t>(sampler_location), RootKind::Table, sampler_gpu.ptr);
    }
  }

  /// A null sampler is the default one, as if none had been bound.
  void bindSampler(uint8_t binding, const Arc<Sampler>& sampler_ptr) final {
    RG_CHECK(pipeline);
    RG_CHECK(binding < RG_MAX_BINDINGS);
    if (!pipeline || binding >= RG_MAX_BINDINGS) return;
    auto* sampler = DynamicCast<DX12Sampler>(sampler_ptr.get());
    if (sampler && sampler->sampler.gpu.ptr == 0) {
      sampler = nullptr;
    }
    bound_samplers[binding] = sampler;
    const int32_t location = pipeline->program->sampler_locations.find(binding);
    RG_CHECK(location >= 0);
    if (location < 0) return;
    const D3D12_GPU_DESCRIPTOR_HANDLE gpu = sampler ? sampler->sampler.gpu : command_encoder.default_sampler.gpu;
    setRootArgument(static_cast<uint32_t>(location), RootKind::Table, gpu.ptr);
  }

  void bindUniform(uint8_t binding, BufferView buffer_view) final {
    RG_CHECK(pipeline);
    if (!pipeline) return;
    const int32_t location = pipeline->program->ubo_locations.find(binding);
    RG_CHECK(location >= 0);
    if (location < 0) return;
    auto* buffer = DynamicCast<DX12Buffer>(buffer_view.buffer.get());
    const D3D12_GPU_VIRTUAL_ADDRESS address = buffer ? buffer->gpuAddress() : 0;
    if (address == 0) {
      setRootArgumentMissing(location);
      return;
    }
    setRootArgument(static_cast<uint32_t>(location), RootKind::Cbv, address + buffer_view.range.offset);
  }

  void setStencilReference(uint32_t reference) final {
    stencil_reference = reference;
    if (pipeline && pipeline->stencil_enabled) {
      command_encoder.cmd_list->OMSetStencilRef(static_cast<UINT>(stencil_reference));
    }
  }

  /// The buffer of `view` if it can be read from, else null.
  static auto readableBuffer(const BufferView& view) -> DX12Buffer* {
    auto* buffer = DynamicCast<DX12Buffer>(view.buffer.get());
    return buffer && buffer->gpuAddress() != 0 ? buffer : nullptr;
  }

  /// Whether the draw has all it reads. One that does not is dropped: that is what a
  /// resource that could not be made (out of memory, a lost device) costs, instead of a
  /// crash or the GPU reading address zero.
  auto drawable() const -> bool {
    if (!pipeline || root_missing != 0 || !render_target) return false;
    const DX12RenderProgram& program = *pipeline->program;
    if (program.geometry_stride != 0 && !readableBuffer(vertex_buffer)) return false;
    if (program.instance_stride != 0 && !readableBuffer(instance_buffer)) return false;
    if (index_type != IndexType::None && !readableBuffer(index_buffer)) return false;
    return true;
  }

  void draw() final {
    RG_CHECK(pipeline);
    if (!drawable()) return;

    auto* cmd_list = command_encoder.cmd_list.Get();
    flushRootArguments();
    RG_GPU_TRACE(command_encoder.traceDraw(instance_count > 0 ? instance_count : 1));

    if (vertex_buffer.buffer) {
      auto* vb = DynamicCast<DX12Buffer>(vertex_buffer.buffer.get());
      D3D12_VERTEX_BUFFER_VIEW vb_view = {};
      vb_view.BufferLocation = vb->gpuAddress() + vertex_buffer.range.offset;
      vb_view.SizeInBytes = static_cast<UINT>(vertex_buffer.range.length);
      vb_view.StrideInBytes = pipeline->program->geometry_stride;
      if (!(vb->current_state & D3D12_RESOURCE_STATE_GENERIC_READ)) {
        vb->transitionResource(cmd_list, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER | D3D12_RESOURCE_STATE_INDEX_BUFFER);
      }
      if (!sameView(vb_view, applied_vertices)) {
        applied_vertices = vb_view;
        cmd_list->IASetVertexBuffers(0, 1, &vb_view);
      }
    }

    if (instance_buffer.buffer) {
      auto* ib_buf = DynamicCast<DX12Buffer>(instance_buffer.buffer.get());
      D3D12_VERTEX_BUFFER_VIEW ib_view = {};
      ib_view.BufferLocation = ib_buf->gpuAddress() + instance_buffer.range.offset;
      ib_view.SizeInBytes = static_cast<UINT>(instance_buffer.range.length);
      ib_view.StrideInBytes = pipeline->program->instance_stride;
      if (!(ib_buf->current_state & D3D12_RESOURCE_STATE_GENERIC_READ)) {
        ib_buf->transitionResource(cmd_list, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER | D3D12_RESOURCE_STATE_INDEX_BUFFER);
      }
      if (!sameView(ib_view, applied_instances)) {
        applied_instances = ib_view;
        cmd_list->IASetVertexBuffers(1, 1, &ib_view);
      }
    }

    if (index_type == IndexType::None) {
      cmd_list->DrawInstanced(element_count, instance_count > 0 ? instance_count : 1, 0, 0);
    } else {
      auto* idx_buf = DynamicCast<DX12Buffer>(index_buffer.buffer.get());
      D3D12_INDEX_BUFFER_VIEW idx_view = {};
      idx_view.BufferLocation = idx_buf->gpuAddress() + index_buffer.range.offset;
      idx_view.SizeInBytes = static_cast<UINT>(index_buffer.range.length);
      idx_view.Format = (index_type == IndexType::UInt16) ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT;
      if (!(idx_buf->current_state & D3D12_RESOURCE_STATE_GENERIC_READ)) {
        idx_buf->transitionResource(cmd_list, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER | D3D12_RESOURCE_STATE_INDEX_BUFFER);
      }
      if (idx_view.BufferLocation != applied_indices.BufferLocation || idx_view.SizeInBytes != applied_indices.SizeInBytes ||
          idx_view.Format != applied_indices.Format) {
        applied_indices = idx_view;
        cmd_list->IASetIndexBuffer(&idx_view);
      }
      cmd_list->DrawIndexedInstanced(element_count, instance_count > 0 ? instance_count : 1, 0, 0, 0);
    }
  }

  static auto sameView(const D3D12_VERTEX_BUFFER_VIEW& a, const D3D12_VERTEX_BUFFER_VIEW& b) -> bool {
    return a.BufferLocation == b.BufferLocation && a.SizeInBytes == b.SizeInBytes && a.StrideInBytes == b.StrideInBytes;
  }
};

class DX12BlitPass : public BlitPassEncoder {
public:
  DX12CommandBuffer& command_encoder;

  explicit DX12BlitPass(DX12CommandBuffer& command_encoder) : command_encoder(command_encoder) {}
  ~DX12BlitPass() override = default;

  void generateMipmap(const Arc<Texture>& texture_ptr) final {
  }

  void copyBufferToTexture(BufferView src, const Arc<Texture>& dst, uint32_t dst_x, uint32_t dst_y, Size size) final {
    copyRegion(std::move(src), dst, 0, dst_x, dst_y, size);
  }

  void copyBufferToTextureLevel(BufferView src, const Arc<Texture>& dst, uint32_t mip_level, Size size) final {
    copyRegion(std::move(src), dst, mip_level, 0, 0, size);
  }

  void copyRegion(BufferView src, const Arc<Texture>& dst, uint32_t mip_level, uint32_t dst_x, uint32_t dst_y, Size size) {
    auto* buffer = DynamicCast<DX12Buffer>(src.buffer.get());
    auto texture = DynamicCast<DX12Texture>(dst);
    // (An upload whose staging memory could not be had, or a texture that could not be made.)
    if (!buffer || !buffer->resource || !texture || !texture->resource) return;

    RG_CHECK(mip_level < std::max(texture->desc.mip_levels, 1u));
    const uint32_t texture_width = mip_level < 32 ? std::max(texture->desc.size.width >> mip_level, 1u) : 1u;
    const uint32_t texture_height = mip_level < 32 ? std::max(texture->desc.size.height >> mip_level, 1u) : 1u;

    RG_CHECK(dst_x < texture_width);
    RG_CHECK(dst_y < texture_height);
    RG_CHECK(dst_x + size.width <= texture_width);
    RG_CHECK(dst_y + size.height <= texture_height);
    RG_CHECK(size.width > 0);
    RG_CHECK(size.height > 0);
    // A copy outside the level removes the device: refused in release builds too.
    if (mip_level >= std::max(texture->desc.mip_levels, 1u) || size.width == 0 || size.height == 0 ||
        dst_x >= texture_width || dst_y >= texture_height || size.width > texture_width - dst_x ||
        size.height > texture_height - dst_y) {
      return;
    }

    if (!(buffer->current_state & D3D12_RESOURCE_STATE_GENERIC_READ)) {
      buffer->transitionResource(command_encoder.cmd_list.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE);
    }
    texture->transitionResource(command_encoder.cmd_list.Get(), D3D12_RESOURCE_STATE_COPY_DEST);

    D3D12_RESOURCE_DESC region_desc = {};
    region_desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    region_desc.Width = size.width;
    region_desc.Height = size.height;
    region_desc.DepthOrArraySize = 1;
    region_desc.MipLevels = 1;
    region_desc.Format = texture->format;
    region_desc.SampleDesc.Count = 1;
    region_desc.SampleDesc.Quality = 0;
    region_desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;

    D3D12_PLACED_SUBRESOURCE_FOOTPRINT layout = {};
    UINT num_rows = 0;
    UINT64 row_size_in_bytes = 0;
    UINT64 total_bytes = 0;

    command_encoder.device->GetCopyableFootprints(
        &region_desc,
        0,
        1,
        0,
        &layout,
        &num_rows,
        &row_size_in_bytes,
        &total_bytes);

    RG_CHECK(src.range.offset + total_bytes <= buffer->size);
    if (src.range.offset > buffer->size || total_bytes > buffer->size - src.range.offset) {
      // The rows of the copy do not fit the staging buffer. (The states were already changed
      // above: put the texture back where a draw expects it.)
      texture->transitionResource(command_encoder.cmd_list.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
      return;
    }

    D3D12_TEXTURE_COPY_LOCATION dst_loc = {};
    dst_loc.pResource = texture->resource.Get();
    dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    dst_loc.SubresourceIndex = mip_level;

    D3D12_TEXTURE_COPY_LOCATION src_loc = {};
    src_loc.pResource = buffer->resource.Get();
    src_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    src_loc.PlacedFootprint = layout;
    src_loc.PlacedFootprint.Offset = src.range.offset;

    D3D12_BOX src_box = {};
    src_box.right = size.width;
    src_box.bottom = size.height;
    src_box.back = 1;

    command_encoder.cmd_list->CopyTextureRegion(&dst_loc, dst_x, dst_y, 0, &src_loc, &src_box);
    texture->transitionResource(command_encoder.cmd_list.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  }

  /// Level 0 of `src` over level 0 of `dst`: the part both have, if their sizes differ.
  void copyTexture(const Arc<Texture>& src_ptr, const Arc<Texture>& dst_ptr) final {
    if (!src_ptr || !dst_ptr) return;
    const Size src_size = src_ptr->getDesc().size;
    const Size dst_size = dst_ptr->getDesc().size;
    Size size = {};
    size.width = std::min(src_size.width, dst_size.width);
    size.height = std::min(src_size.height, dst_size.height);
    copyTextureToTextureLevel(src_ptr, 0, 0, dst_ptr, 0, size);
  }

  void copyTextureToTextureLevel(const Arc<Texture>& src_ptr, uint32_t src_x, uint32_t src_y, const Arc<Texture>& dst_ptr,
                                 uint32_t dst_level, Size size) final {
    auto* src = DynamicCast<DX12Texture>(src_ptr.get());
    auto* dst = DynamicCast<DX12Texture>(dst_ptr.get());
    if (!src || !src->resource || !dst || !dst->resource) return;
    RG_CHECK(dst_level < std::max(dst->desc.mip_levels, 1u));
    RG_CHECK(src_x + size.width <= src->desc.size.width);
    RG_CHECK(src_y + size.height <= src->desc.size.height);
    {
      const uint32_t levels = std::max(dst->desc.mip_levels, 1u);
      if (dst_level >= levels || size.width == 0 || size.height == 0) return;
      const uint32_t dst_width = std::max(dst->desc.size.width >> dst_level, 1u);
      const uint32_t dst_height = std::max(dst->desc.size.height >> dst_level, 1u);
      if (src_x > src->desc.size.width || size.width > src->desc.size.width - src_x || src_y > src->desc.size.height ||
          size.height > src->desc.size.height - src_y || size.width > dst_width || size.height > dst_height) {
        return;
      }
    }

    auto* cmd_list = command_encoder.cmd_list.Get();
    src->transitionResource(cmd_list, D3D12_RESOURCE_STATE_COPY_SOURCE);
    dst->transitionResource(cmd_list, D3D12_RESOURCE_STATE_COPY_DEST);

    D3D12_TEXTURE_COPY_LOCATION src_loc = {};
    src_loc.pResource = src->resource.Get();
    src_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    src_loc.SubresourceIndex = 0;

    D3D12_TEXTURE_COPY_LOCATION dst_loc = {};
    dst_loc.pResource = dst->resource.Get();
    dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    dst_loc.SubresourceIndex = dst_level;

    D3D12_BOX box = {};
    box.left = src_x;
    box.top = src_y;
    box.right = src_x + size.width;
    box.bottom = src_y + size.height;
    box.back = 1;

    cmd_list->CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, &box);
    dst->transitionResource(cmd_list, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  }
};

class DX12ComputePass : public ComputePassEncoder {
public:
  DX12CommandBuffer& command_encoder;
  DX12ComputePipeline* pipeline = nullptr;
  std::array<DX12Sampler*, RG_MAX_BINDINGS> bound_samplers;
  // Something the pipeline reads was bound to nothing (see DX12RenderPass::root_missing):
  // dispatches are dropped until another pipeline is set.
  bool missing = false;

  explicit DX12ComputePass(DX12CommandBuffer& command_encoder) : command_encoder(command_encoder) { bound_samplers.fill(nullptr); }
  ~DX12ComputePass() override = default;

  void resetState() {
    pipeline = nullptr;
    missing = false;
    bound_samplers.fill(nullptr);
  }

  void setPipeline(Pipeline* pipeline_ptr) final {
    pipeline = DynamicCast<DX12ComputePipeline>(pipeline_ptr);
    bound_samplers.fill(nullptr);
    missing = false;
    RG_CHECK(pipeline);
    if (!pipeline) return;
    command_encoder.cmd_list->SetPipelineState(pipeline->pso.Get());
    command_encoder.cmd_list->SetComputeRootSignature(pipeline->program->root_signature.Get());
  }

  void bindTexture(uint8_t binding, const Arc<Texture>& texture_ptr) final {
    RG_CHECK(pipeline);
    RG_CHECK(binding < RG_MAX_BINDINGS);
    if (!pipeline || binding >= RG_MAX_BINDINGS) return;
    auto it = pipeline->program->texture_locations.find(binding);
    RG_CHECK(it != pipeline->program->texture_locations.end());
    if (it == pipeline->program->texture_locations.end()) return;
    auto* texture = DynamicCast<DX12Texture>(texture_ptr.get());
    if (!texture || !texture->resource || texture->srv.gpu.ptr == 0) {
      missing = true;
      return;
    }
    texture->transitionResource(command_encoder.cmd_list.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    command_encoder.cmd_list->SetComputeRootDescriptorTable(it->second, texture->srv.gpu);
    auto sampler_it = pipeline->program->sampler_locations.find(binding);
    if (sampler_it != pipeline->program->sampler_locations.end()) {
      auto* bound_sampler = bound_samplers[binding];
      auto sampler_gpu = bound_sampler ? bound_sampler->sampler.gpu : command_encoder.default_sampler.gpu;
      command_encoder.cmd_list->SetComputeRootDescriptorTable(sampler_it->second, sampler_gpu);
    }
  }

  /// A null sampler is the default one, as if none had been bound.
  void bindSampler(uint8_t binding, const Arc<Sampler>& sampler_ptr) final {
    RG_CHECK(pipeline);
    RG_CHECK(binding < RG_MAX_BINDINGS);
    if (!pipeline || binding >= RG_MAX_BINDINGS) return;
    auto* sampler = DynamicCast<DX12Sampler>(sampler_ptr.get());
    if (sampler && sampler->sampler.gpu.ptr == 0) {
      sampler = nullptr;
    }
    bound_samplers[binding] = sampler;
    auto it = pipeline->program->sampler_locations.find(binding);
    RG_CHECK(it != pipeline->program->sampler_locations.end());
    if (it == pipeline->program->sampler_locations.end()) return;
    command_encoder.cmd_list->SetComputeRootDescriptorTable(it->second, sampler ? sampler->sampler.gpu : command_encoder.default_sampler.gpu);
  }

  void bindUniform(uint8_t binding, BufferView view) final {
    RG_CHECK(pipeline);
    if (!pipeline) return;
    auto it = pipeline->program->ubo_locations.find(binding);
    RG_CHECK(it != pipeline->program->ubo_locations.end());
    if (it == pipeline->program->ubo_locations.end()) return;
    auto* buffer = DynamicCast<DX12Buffer>(view.buffer.get());
    const D3D12_GPU_VIRTUAL_ADDRESS address = buffer ? buffer->gpuAddress() : 0;
    if (address == 0) {
      missing = true;
      return;
    }
    command_encoder.cmd_list->SetComputeRootConstantBufferView(it->second, address + view.range.offset);
  }

  void bindStorage(uint8_t binding, BufferView view) final {
    RG_CHECK(pipeline);
    if (!pipeline) return;
    auto it = pipeline->program->storage_locations.find(binding);
    RG_CHECK(it != pipeline->program->storage_locations.end());
    if (it == pipeline->program->storage_locations.end()) return;
    auto* buffer = DynamicCast<DX12Buffer>(view.buffer.get());
    const D3D12_GPU_VIRTUAL_ADDRESS address = buffer ? buffer->gpuAddress() : 0;
    if (address == 0) {
      missing = true;
      return;
    }
    buffer->transitionResource(command_encoder.cmd_list.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    command_encoder.cmd_list->SetComputeRootUnorderedAccessView(it->second, address + view.range.offset);
  }

  void dispatch(uint32_t groups_x, uint32_t groups_y, uint32_t groups_z) final {
    RG_CHECK(pipeline);
    if (!pipeline || missing) return;
    command_encoder.cmd_list->Dispatch(groups_x, groups_y, groups_z);
  }
};

auto DX12CommandBuffer::beginRenderPass(RenderPassDesc desc) -> RenderPassEncoder* {
  auto texture = DynamicCast<DX12Texture>(desc.color_attachment.texture);
  RG_CHECK(texture);
  auto texture1 = DynamicCast<DX12Texture>(desc.color_attachment1.texture);
  auto stencil_texture = DynamicCast<DX12Texture>(desc.stencil_attachment.texture);
  DX12RenderPass* render_pass = nullptr;
  if (!render_pass_pool.empty()) {
    render_pass = render_pass_pool.back().release();
    render_pass_pool.pop_back();
  } else {
    render_pass = New<DX12RenderPass>(heapAlloc(), *this);
  }
  render_pass->resetState();
#if defined(REGFX_ENABLE_GPU_TRACE)
  if (trace) {
    const TextureDesc& target_desc = texture->desc;
    render_pass->trace_target = (target_desc.label.empty() ? std::string("surface") : target_desc.label) + " " +
                                std::to_string(target_desc.size.width) + "x" + std::to_string(target_desc.size.height);
    RG_GPU_TRACE(traceMark(render_pass->trace_target + (desc.color_attachment.load_op == LoadOp::Clear ? " | (begin, clear)" : " | (begin)")));
  }
#endif
  render_pass->setRenderTarget(texture.get(), texture1.get(), stencil_texture.get());
  const auto clearTarget = [&](DX12Texture* target, const RenderPassColorAttachment& attachment) {
    if (!target || attachment.load_op != LoadOp::Clear) return;
    FLOAT clear_color[4] = { attachment.clear_color.r, attachment.clear_color.g, attachment.clear_color.b, attachment.clear_color.a };
    D3D12_CPU_DESCRIPTOR_HANDLE rtv_handle = target->rtvHandle();
    if (rtv_handle.ptr != 0) {
      cmd_list->ClearRenderTargetView(rtv_handle, clear_color, 0, nullptr);
    }
  };
  clearTarget(texture.get(), desc.color_attachment);
  clearTarget(texture1.get(), desc.color_attachment1);
  if (stencil_texture && desc.stencil_attachment.load_op == LoadOp::Clear) {
    cmd_list->ClearDepthStencilView(stencil_texture->dsv.cpu, D3D12_CLEAR_FLAG_STENCIL, 1.0f, desc.stencil_attachment.clear_stencil, 0, nullptr);
  }
  return render_pass;
}

void DX12CommandBuffer::endRenderPass(RenderPassEncoder* render_pass_ptr) {
  auto* render_pass = DynamicCast<DX12RenderPass>(render_pass_ptr);
  RG_CHECK(render_pass);
  if (render_pass->render_target && render_pass->render_target->present_after_render) {
    render_pass->render_target->transitionResource(cmd_list.Get(), D3D12_RESOURCE_STATE_PRESENT);
  }
  RG_GPU_TRACE(traceMark("(between passes)"));
  render_pass_pool.emplace_back(render_pass, &heapAlloc());
}

auto DX12CommandBuffer::beginBlitPass() -> BlitPassEncoder* {
  DX12BlitPass* blit_pass = nullptr;
  if (!blit_pass_pool.empty()) {
    blit_pass = blit_pass_pool.back().release();
    blit_pass_pool.pop_back();
  } else {
    blit_pass = New<DX12BlitPass>(heapAlloc(), *this);
  }
  RG_GPU_TRACE(traceMark("(blit pass)"));
  return blit_pass;
}

void DX12CommandBuffer::endBlitPass(BlitPassEncoder* blit_pass_ptr) {
  auto* blit_pass = DynamicCast<DX12BlitPass>(blit_pass_ptr);
  RG_CHECK(blit_pass);
  RG_GPU_TRACE(traceMark("(between passes)"));
  blit_pass_pool.emplace_back(blit_pass, &heapAlloc());
}

auto DX12CommandBuffer::beginComputePass() -> ComputePassEncoder* {
  DX12ComputePass* pass = nullptr;
  if (!compute_pass_pool.empty()) {
    pass = compute_pass_pool.back().release();
    compute_pass_pool.pop_back();
  } else {
    pass = New<DX12ComputePass>(heapAlloc(), *this);
  }
  pass->resetState();
  RG_GPU_TRACE(traceMark("(compute pass)"));
  return pass;
}

void DX12CommandBuffer::endComputePass(ComputePassEncoder* compute_pass_ptr) {
  auto* pass = DynamicCast<DX12ComputePass>(compute_pass_ptr);
  RG_CHECK(pass);
  RG_GPU_TRACE(traceMark("(between passes)"));
  compute_pass_pool.emplace_back(pass, &heapAlloc());
}

/// Lets go of what was retired (DX12DevicePrivate::retire) that the GPU is done with.
static void collectRetired(DX12DevicePrivate* device);

/// Gives the closed list of `command_buffer` to the queue: what was retired while it was
/// recorded waits for it to run, and no longer. Then `fence`, if any, is signaled.
static void executeList(DX12DevicePrivate* device, DX12CommandBuffer* command_buffer, DX12Fence* fence);

class DX12Queue : public Queue {
public:
  ComPtr<ID3D12CommandQueue> command_queue;
  ComPtr<ID3D12Fence> wait_fence;
  UINT64 wait_value = 0;
  /// waitIdle may be called on several threads: its fence is made, and signaled, by one at a time.
  std::mutex wait_mutex;
  DX12DevicePrivate* owner = nullptr;

  ~DX12Queue() override = default;

  void submit(CommandBuffer* command_buffer_ptr, Fence* fence_ptr) final {
    auto* command_buffer = DynamicCast<DX12CommandBuffer>(command_buffer_ptr);
    RG_CHECK(command_buffer);
    if (!command_buffer) return;
    auto* fence = DynamicCast<DX12Fence>(fence_ptr);
    RG_CHECK(fence || !fence_ptr);
    command_buffer->end();
    if (isDeviceLost(owner)) {
      // Nothing runs any more: the fence counts as signaled (DX12Fence::isSignaled).
      if (fence) {
        fence->submitted = true;
      }
      command_buffer->setPending(false);
      collectRetired(owner);
      return;
    }
    // A list that is still open, or that failed to close, cannot be executed.
    if (command_buffer->recording || !command_buffer->closed) return;
    executeList(owner, command_buffer, fence);
  }

  void waitIdle() final {
    if (!isDeviceLost(owner)) {
      ID3D12Fence* fence = nullptr;
      UINT64 value = 0;
      {
        std::lock_guard lock(wait_mutex);
        if (!wait_fence) {
          ComPtr<ID3D12Device> device;
          if (SUCCEEDED(command_queue->GetDevice(IID_PPV_ARGS(&device))) &&
              !checkResult(owner, device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&wait_fence)), "ID3D12Device::CreateFence")) {
            wait_fence.Reset();
          }
        }
        // (A value that was not signaled is not handed out: nothing would ever reach it.)
        if (wait_fence && checkResult(owner, command_queue->Signal(wait_fence.Get(), wait_value + 1), "ID3D12CommandQueue::Signal")) {
          fence = wait_fence.Get();
          value = ++wait_value;
        }
      }
      if (fence) {
        waitForFenceValue(fence, value, UINT64_MAX);
      }
    }
    collectRetired(owner);
  }
};

class DX12DevicePrivate {
public:
  ID3D12Device* device = nullptr;
  DX12Queue graphics_queue;
  DX12DescriptorAllocator srv_allocator;
  DX12DescriptorAllocator sampler_allocator;
  DX12DescriptorAllocator rtv_allocator;
  DX12DescriptorAllocator dsv_allocator;
  DX12DescriptorAllocation default_sampler = {};
#if defined(REGFX_ENABLE_GPU_TRACE)
  DX12GpuTrace gpu_trace;
#endif

  // --- Loss of the device (see Device::isLost) -------------------------------------------------
  std::atomic<bool> lost {false};

  static auto isRemoval(HRESULT hr) -> bool {
    return hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET || hr == DXGI_ERROR_DEVICE_HUNG ||
           hr == DXGI_ERROR_DRIVER_INTERNAL_ERROR;
  }

  /// Whether the device is gone, given that `call` returned `hr`. The first time that is
  /// found, it is told on stderr with the reason the device gives.
  auto noteRemoval(HRESULT hr, const char* call) -> bool {
    if (lost.load(std::memory_order_acquire)) return true;
    const HRESULT reason = device->GetDeviceRemovedReason();
    if (!isRemoval(hr) && reason == S_OK) return false;
    if (!lost.exchange(true)) {
      std::fprintf(stderr,
                   "regfx d3d12: the device was removed (noticed in %s, 0x%08lx; reason 0x%08lx). "
                   "Nothing is drawn until it is made anew.\n",
                   call, static_cast<unsigned long>(hr), static_cast<unsigned long>(reason));
      std::fflush(stderr);
    }
    return true;
  }

  // --- Resources that are released once the GPU is done with them -----------------------------
  //
  // A texture or buffer may lose its last reference while a command list that uses it is
  // still running, or still being recorded: an image the application dropped after drawing
  // it, a page of an atlas that started over, a transient page let go of. Direct3D 12 keeps
  // nothing alive for the GPU, and a descriptor that is given to the next texture changes
  // what the commands already submitted read. So the resource and its descriptors are kept
  // until a fence signaled behind those commands has passed.
  struct Retired {
    ComPtr<ID3D12Resource> resource;
    DX12DescriptorAllocation srv;
    DX12DescriptorAllocation rtv;
    DX12DescriptorAllocation dsv;
    UINT64 value = 0; // of retire_fence; 0 until the lists being recorded when it was retired are submitted
    DX12DescriptorAllocation sampler;
    // A command list and its allocator (DX12CommandBuffer let go of after a submit).
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
  };
  /// Resources are let go of on whatever thread the application drops them.
  std::mutex retire_mutex;
  std::vector<Retired> retired;
  ComPtr<ID3D12Fence> retire_fence;
  UINT64 retire_value = 0; // the last value signaled, after the last submit
  /// Command lists of the device opened since they were last submitted (DX12CommandBuffer::pending).
  std::atomic<uint32_t> pending_lists {0};

  void freeDescriptors(const DX12DescriptorAllocation& srv, const DX12DescriptorAllocation& rtv, const DX12DescriptorAllocation& dsv,
                       const DX12DescriptorAllocation& sampler = {}) {
    if (sampler.index != UINT_MAX) {
      sampler_allocator.free(sampler);
    }
    if (srv.index != UINT_MAX) {
      srv_allocator.free(srv);
    }
    if (rtv.index != UINT_MAX) {
      rtv_allocator.free(rtv);
    }
    if (dsv.index != UINT_MAX) {
      dsv_allocator.free(dsv);
    }
  }

  void collectRetiredLocked() {
    if (retired.empty()) return;
    // A lost device runs nothing: all of it can go.
    const bool all = lost.load(std::memory_order_acquire) || !retire_fence;
    const UINT64 done = all ? UINT64_MAX : retire_fence->GetCompletedValue();
    std::erase_if(retired, [&](const Retired& r) {
      if (!all && (r.value == 0 || r.value > done)) return false;
      freeDescriptors(r.srv, r.rtv, r.dsv, r.sampler);
      return true;
    });
  }

  void collectRetired() {
    std::lock_guard lock(retire_mutex);
    collectRetiredLocked();
  }

  void retireList(ComPtr<ID3D12CommandAllocator>&& allocator, ComPtr<ID3D12GraphicsCommandList>&& list, UINT64 value) {
    std::lock_guard lock(retire_mutex);
    collectRetiredLocked();
    if (value != 0 && retire_fence && !lost.load(std::memory_order_acquire) && retire_fence->GetCompletedValue() < value) {
      Retired r;
      r.value = value;
      r.allocator = std::move(allocator);
      r.list = std::move(list);
      retired.push_back(std::move(r));
    }
    // Otherwise it has run (or nothing runs any more): the ComPtrs let go of them here.
  }

  void waitForSubmission(UINT64 value) {
    if (value == 0 || !retire_fence || lost.load(std::memory_order_acquire)) return;
    waitForFenceValue(retire_fence.Get(), value, UINT64_MAX);
  }

  /// `sampler`: a slot of the shader-visible sampler heap. Like an SRV, a recorded or running
  /// list reads it through the heap, so it cannot be handed to another sampler before then.
  void retire(ComPtr<ID3D12Resource>&& resource, const DX12DescriptorAllocation& srv, const DX12DescriptorAllocation& rtv,
              const DX12DescriptorAllocation& dsv, const DX12DescriptorAllocation& sampler = {}) {
    std::lock_guard lock(retire_mutex);
    collectRetiredLocked();
    if (retire_fence && !lost.load(std::memory_order_acquire)) {
      if (pending_lists.load(std::memory_order_acquire) != 0) {
        // A list being recorded may use it: it waits for that list to be submitted and run.
        retired.push_back({std::move(resource), srv, rtv, dsv, 0, sampler});
        return;
      }
      if (retire_value != 0 && retire_fence->GetCompletedValue() < retire_value) {
        retired.push_back({std::move(resource), srv, rtv, dsv, retire_value, sampler});
        return;
      }
    }
    // Nothing that may use it is recorded or running (or there is no way to tell): now.
    resource.Reset();
    freeDescriptors(srv, rtv, dsv, sampler);
  }

  /// Under the lock of retire(): nothing retired between the list leaving the pending ones
  /// and the signal behind it can be let go of before the list has run.
  void execute(DX12CommandBuffer* command_buffer, DX12Fence* fence) {
    std::lock_guard lock(retire_mutex);
    ID3D12CommandQueue* queue = graphics_queue.command_queue.Get();
    ID3D12CommandList* lists[] = {command_buffer->cmd_list.Get()};
    queue->ExecuteCommandLists(1, lists);
    command_buffer->closed = false;
    command_buffer->setPending(false);
    if (fence) {
      fence->signal_value++;
      fence->submitted = true;
      checkResult(this, queue->Signal(fence->fence.Get(), fence->signal_value), "ID3D12CommandQueue::Signal");
    }
    // (A removal is otherwise only noticed when a call fails, which may be long after.)
    noteRemoval(S_OK, "ID3D12CommandQueue::ExecuteCommandLists");
    if (retire_fence && !lost.load(std::memory_order_acquire) &&
        checkResult(this, queue->Signal(retire_fence.Get(), retire_value + 1), "ID3D12CommandQueue::Signal")) {
      retire_value++;
      command_buffer->submitted_value = retire_value;
      // What waited for the lists being recorded: those are all submitted now.
      if (pending_lists.load(std::memory_order_acquire) == 0) {
        for (Retired& r : retired) {
          if (r.value == 0) {
            r.value = retire_value;
          }
        }
      }
    }
    collectRetiredLocked();
  }

  DX12DevicePrivate(ID3D12Device* device_in, ID3D12CommandQueue* queue)
      : device(device_in) {
    graphics_queue.command_queue = queue;
    graphics_queue.owner = this;
#if defined(REGFX_ENABLE_GPU_TRACE)
    gpu_trace.init(queue);
#endif
    srv_allocator.init(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8192, true);
    sampler_allocator.init(device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 256, true);
    // CPU-only heaps grow by chunks of this size, so these are a starting point, not a limit.
    rtv_allocator.init(device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 256, false);
    dsv_allocator.init(device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 32, false);

    if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&retire_fence)))) {
      std::fprintf(stderr, "regfx d3d12: no fence for released resources; they are let go of at once\n");
      retire_fence.Reset();
    }

    default_sampler = sampler_allocator.allocate();
    if (default_sampler.cpu.ptr != 0) {
      SamplerDesc desc = {};
      D3D12_SAMPLER_DESC sampler_desc = toDX12SamplerDesc(desc);
      device->CreateSampler(&sampler_desc, default_sampler.cpu);
    }
  }

  ~DX12DevicePrivate() {
    // The device goes when the queue is idle: what was waiting for the GPU goes with it.
    graphics_queue.waitIdle();
    graphics_queue.owner = nullptr;
    for (Retired& r : retired) {
      freeDescriptors(r.srv, r.rtv, r.dsv, r.sampler);
    }
    retired.clear();
    if (default_sampler.cpu.ptr != 0) {
      sampler_allocator.free(default_sampler);
    }
  }
};

static auto checkResult(DX12DevicePrivate* device, HRESULT hr, const char* call) -> bool {
  if (SUCCEEDED(hr)) return true;
  // (A removal is told once, not by every call that fails because of it.)
  if (device && device->noteRemoval(hr, call)) return false;
  std::fprintf(stderr, "regfx d3d12: %s failed: 0x%08lx\n", call, static_cast<unsigned long>(hr));
  return false;
}

static auto isDeviceLost(const DX12DevicePrivate* device) -> bool {
  return device && device->lost.load(std::memory_order_acquire);
}

static void collectRetired(DX12DevicePrivate* device) {
  if (device) {
    device->collectRetired();
  }
}

static void retireList(DX12DevicePrivate* device, ComPtr<ID3D12CommandAllocator>&& allocator,
                       ComPtr<ID3D12GraphicsCommandList>&& list, UINT64 value) {
  if (device) device->retireList(std::move(allocator), std::move(list), value);
}

static void waitForSubmission(DX12DevicePrivate* device, UINT64 value) {
  if (device) device->waitForSubmission(value);
}

static void executeList(DX12DevicePrivate* device, DX12CommandBuffer* command_buffer, DX12Fence* fence) {
  device->execute(command_buffer, fence);
}

DX12Texture::~DX12Texture() {
  if (!pimpl) return;
  if (present_after_render) {
    // A swapchain buffer: the swapchain cannot be resized while anything refers to it, and
    // the application waits for the GPU before it does that.
    // Its SRV is another matter: a list that sampled the surface (a backdrop effect) reads
    // the slot of the shader-visible heap until it has run.
    resource.Reset();
    pimpl->freeDescriptors({}, rtv, dsv);
    pimpl->retire({}, srv, {}, {});
    return;
  }
  pimpl->retire(std::move(resource), srv, rtv, dsv);
}

DX12Buffer::~DX12Buffer() {
  if (mapped_data && resource) {
    // (Unmapping an upload heap does not change what the GPU reads.)
    resource->Unmap(0, nullptr);
    mapped_data = nullptr;
  }
  if (pimpl && resource) {
    pimpl->retire(std::move(resource), {}, {}, {});
  }
}

auto DX12Texture::rtvHandle() -> D3D12_CPU_DESCRIPTOR_HANDLE {
  if (rtv.cpu.ptr != 0) return rtv.cpu;
  if (!pimpl || !resource || is_stencil) return {};
  rtv = pimpl->rtv_allocator.allocate();
  if (rtv.cpu.ptr == 0) return {};

  D3D12_RENDER_TARGET_VIEW_DESC rtv_desc = {};
  rtv_desc.Format = format;
  rtv_desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
  rtv_desc.Texture2D.MipSlice = 0;
  rtv_desc.Texture2D.PlaneSlice = 0;
  pimpl->device->CreateRenderTargetView(resource.Get(), &rtv_desc, rtv.cpu);
  return rtv.cpu;
}

DX12Sampler::~DX12Sampler() {
  if (pimpl && sampler.index != UINT_MAX) {
    pimpl->retire({}, {}, {}, {}, sampler);
  }
}

auto DX12Device::Create(ID3D12Device* device, ID3D12CommandQueue* command_queue) -> DX12Device* {
  return new DX12Device(New<DX12DevicePrivate>(heapAlloc(), device, command_queue));
}

DX12Device::DX12Device(DX12DevicePrivate* pimpl_in)
    : pimpl(pimpl_in) {}
DX12Device::~DX12Device() {
  Delete(heapAlloc(), pimpl);
}

auto DX12Device::wrapFramebuffer(ID3D12Resource* resource) -> Arc<Texture> {
  if (!resource) return nullptr;
  D3D12_RESOURCE_DESC resource_desc = resource->GetDesc();
  if (resource_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D) {
    return nullptr;
  }
  if (resource_desc.Width == 0 || resource_desc.Height == 0) {
    return nullptr;
  }
  if (resource_desc.Format == DXGI_FORMAT_UNKNOWN) {
    return nullptr;
  }
  auto res = NewResource<DX12Texture>();
  if (!res) return nullptr;
  res->pimpl = pimpl;
  res->desc.size.width = static_cast<uint32_t>(resource_desc.Width);
  res->desc.size.height = static_cast<uint32_t>(resource_desc.Height);
  res->desc.pixel_format = fromDXGIFormat(resource_desc.Format);
  res->desc.mip_levels = resource_desc.MipLevels;
  res->desc.usage = RG_TEXTURE_USAGE_RENDER_TARGET;

  res->format = resource_desc.Format;
  res->resource = resource;
  res->current_state = D3D12_RESOURCE_STATE_PRESENT;
  res->present_after_render = true;

  res->srv = pimpl->srv_allocator.allocate();
  if (res->srv.cpu.ptr != 0) {
    D3D12_SHADER_RESOURCE_VIEW_DESC srv_desc = {};
    srv_desc.Format = resource_desc.Format;
    srv_desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    srv_desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv_desc.Texture2D.MipLevels = resource_desc.MipLevels;
    pimpl->device->CreateShaderResourceView(res->resource.Get(), &srv_desc, res->srv.cpu);
  }

  // The RTV is created when the swap chain image is first rendered to (see rtvHandle()).
  return res;
}

auto DX12Device::wrapExternalTexture(ID3D12Resource* resource, D3D12_RESOURCE_STATES state) -> Arc<Texture> {
  if (!resource) return nullptr;
  if ((resource->GetDesc().Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) == 0) return nullptr;
  Arc<Texture> wrapped = wrapFramebuffer(resource);
  auto* texture = DynamicCast<DX12Texture>(wrapped.get());
  if (!texture) return nullptr;
  // Not a swapchain buffer: nothing transitions it to PRESENT behind the application's back,
  // and it is let go of the way any texture is, once the GPU is done with it.
  texture->present_after_render = false;
  texture->current_state = state;
  return wrapped;
}

auto DX12Device::releaseExternalTexture(CommandBuffer* command_buffer, Texture* texture_ptr, D3D12_RESOURCE_STATES state) -> bool {
  auto* cmd = DynamicCast<DX12CommandBuffer>(command_buffer);
  auto* texture = DynamicCast<DX12Texture>(texture_ptr);
  if (!cmd || !texture || !cmd->recording) return false;
  texture->transitionResource(cmd->cmd_list.Get(), state);
  return true;
}

auto DX12Device::getBackendType() -> BackendType {
  return BackendType::DirectX12;
}

auto DX12Device::getDeviceName() -> std::string {
  ComPtr<IDXGIAdapter> adapter;
  LUID luid = pimpl->device->GetAdapterLuid();

  ComPtr<IDXGIFactory4> factory;
  HRESULT hr = CreateDXGIFactory2(0, IID_PPV_ARGS(&factory));
  if (FAILED(hr)) return {};

  hr = factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter));
  if (FAILED(hr)) return {};

  DXGI_ADAPTER_DESC adapter_desc = {};
  hr = adapter->GetDesc(&adapter_desc);
  if (FAILED(hr)) return {};

  return toUtf8(adapter_desc.Description);
}

auto DX12Device::getMemoryInfo() -> MemoryInfo {
  return { 256, 256 };
}

auto DX12Device::getFeatures() -> DeviceFeatures {
  DeviceFeatures features;
  // Dual-source blending is part of feature level 11_0, which this backend already requires.
  features.dual_source_blending = true;
  features.texture_level_copy = true;
  // Up to eight render targets with independent blend: feature level 10_0.
  features.second_color_attachment = true;
  features.texture_readback = true;
  return features;
}

auto DX12Device::isLost() -> bool {
  return isDeviceLost(pimpl);
}

auto DX12Device::getGraphicsQueue() -> Queue* {
  return &pimpl->graphics_queue;
}

auto DX12Device::getComputeQueue() -> Queue* {
  return &pimpl->graphics_queue;
}

auto DX12Device::createRenderProgram(RenderProgramDesc desc, ErrorCallback error_callback) -> Arc<Program> {
  if (isDeviceLost(pimpl)) return nullptr;
  auto program = NewResource<DX12RenderProgram>();
  if (!program) return nullptr;

  program->vertex_dxil.assign(desc.vertex_code.begin(), desc.vertex_code.end());
  program->fragment_dxil.assign(desc.fragment_code.begin(), desc.fragment_code.end());

  program->geometry_stride = desc.layout.geometry_stride;
  program->instance_stride = desc.layout.instance_stride;
#if defined(REGFX_ENABLE_GPU_TRACE)
  program->label = std::string(desc.label);
#endif

  std::vector<D3D12_ROOT_PARAMETER> root_parameters;
  root_parameters.reserve(desc.layout.bindings.size() * 2);

  std::vector<D3D12_DESCRIPTOR_RANGE> descriptor_ranges;
  descriptor_ranges.reserve(desc.layout.bindings.size() * 2);
  auto binding_register = [&desc](const Binding& binding) -> UINT {
    UINT index = 0;
    for (const Binding& other : desc.layout.bindings) {
      if (other.type == binding.type &&
          other.visibility == binding.visibility &&
          other.binding < binding.binding) {
        index++;
      }
    }
    return index;
  };

  for (size_t i = 0; i < desc.layout.bindings.size(); ++i) {
    const Binding& binding = desc.layout.bindings[i];
    D3D12_ROOT_PARAMETER param = {};
    switch (binding.visibility) {
      case ShaderVisibility::VERTEX:
        param.ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
        break;
      case ShaderVisibility::FRAGMENT:
        param.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        break;
      default:
        param.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        break;
    }
    if (binding.type == BindingType::CombinedImageSampler) {
      UINT texture_index = binding_register(binding);

      D3D12_DESCRIPTOR_RANGE range = {};
      range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
      range.NumDescriptors = 1;
      range.BaseShaderRegister = texture_index;
      range.RegisterSpace = 0;
      range.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;

      descriptor_ranges.push_back(range);

      param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      param.DescriptorTable.NumDescriptorRanges = 1;
      param.DescriptorTable.pDescriptorRanges = &descriptor_ranges[descriptor_ranges.size() - 1];

      program->texture_locations.set(binding.binding, static_cast<uint32_t>(root_parameters.size()));
      root_parameters.push_back(param);

      D3D12_DESCRIPTOR_RANGE sampler_range = {};
      sampler_range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
      sampler_range.NumDescriptors = 1;
      sampler_range.BaseShaderRegister = texture_index;
      sampler_range.RegisterSpace = 0;
      sampler_range.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;

      descriptor_ranges.push_back(sampler_range);

      D3D12_ROOT_PARAMETER sampler_param = {};
      sampler_param.ShaderVisibility = param.ShaderVisibility;
      sampler_param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      sampler_param.DescriptorTable.NumDescriptorRanges = 1;
      sampler_param.DescriptorTable.pDescriptorRanges = &descriptor_ranges[descriptor_ranges.size() - 1];

      program->sampler_locations.set(binding.binding, static_cast<uint32_t>(root_parameters.size()));
      root_parameters.push_back(sampler_param);
    } else if (binding.type == BindingType::UniformBuffer) {
      // Always a root CBV, never root constants: the data of a uniform lives in an upload
      // heap, and SetGraphicsRoot32BitConstants would have to read it back from there. That
      // memory is write-combined, so reading it costs microseconds per bind - most of the
      // time of encoding an ordinary frame. A CBV only takes the address.
      param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
      param.Descriptor.ShaderRegister = binding_register(binding);
      param.Descriptor.RegisterSpace = 0;

      program->ubo_locations.set(binding.binding, static_cast<uint32_t>(root_parameters.size()));

      root_parameters.push_back(param);
    }
  }

  D3D12_ROOT_SIGNATURE_DESC root_desc = {};
  root_desc.NumParameters = static_cast<UINT>(root_parameters.size());
  root_desc.pParameters = root_parameters.empty() ? nullptr : root_parameters.data();
  root_desc.NumStaticSamplers = 0;
  root_desc.pStaticSamplers = nullptr;
  root_desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;

  ID3DBlob* serialized_root = nullptr;
  ComPtr<ID3DBlob> error_blob;

  HRESULT hr = D3D12SerializeRootSignature(
      &root_desc,
      D3D_ROOT_SIGNATURE_VERSION_1,
      &serialized_root,
      &error_blob
  );

  if (FAILED(hr)) {
    if (serialized_root) {
      serialized_root->Release();
    }
    if (error_callback.proc) {
      std::string_view message = "Failed to serialize root signature";
      if (error_blob) {
        message = std::string_view(static_cast<const char*>(error_blob->GetBufferPointer()), error_blob->GetBufferSize() - 1);
      }
      error_callback.proc(error_callback.context, message);
    }
    return nullptr;
  }

  hr = pimpl->device->CreateRootSignature(
      0,
      serialized_root->GetBufferPointer(),
      serialized_root->GetBufferSize(),
      IID_PPV_ARGS(&program->root_signature)
  );

  serialized_root->Release();

  if (!checkResult(pimpl, hr, "ID3D12Device::CreateRootSignature")) {
    if (error_callback.proc) {
      error_callback.proc(error_callback.context, "Failed to create root signature");
    }
    return nullptr;
  }

  program->input_elements.resize(desc.layout.attributes.size());
  for (size_t i = 0; i < desc.layout.attributes.size(); i++) {
    const VertexAttribute& src = desc.layout.attributes[i];
    D3D12_INPUT_ELEMENT_DESC& dst = program->input_elements[i];
    dst.SemanticName = "TEXCOORD";
    dst.SemanticIndex = src.location;
    switch (src.format) {
      case VertexFormat::Float:
        dst.Format = DXGI_FORMAT_R32_FLOAT;
        break;
      case VertexFormat::Float2:
        dst.Format = DXGI_FORMAT_R32G32_FLOAT;
        break;
      case VertexFormat::Float3:
        dst.Format = DXGI_FORMAT_R32G32B32_FLOAT;
        break;
      case VertexFormat::Float4:
        dst.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
        break;
      case VertexFormat::Int:
        dst.Format = DXGI_FORMAT_R32_SINT;
        break;
      case VertexFormat::Int2:
        dst.Format = DXGI_FORMAT_R32G32_SINT;
        break;
      case VertexFormat::Int3:
        dst.Format = DXGI_FORMAT_R32G32B32_SINT;
        break;
      case VertexFormat::Int4:
        dst.Format = DXGI_FORMAT_R32G32B32A32_SINT;
        break;
      case VertexFormat::UInt:
        dst.Format = DXGI_FORMAT_R32_UINT;
        break;
      case VertexFormat::UInt2:
        dst.Format = DXGI_FORMAT_R32G32_UINT;
        break;
      case VertexFormat::UInt3:
        dst.Format = DXGI_FORMAT_R32G32B32_UINT;
        break;
      case VertexFormat::UInt4:
        dst.Format = DXGI_FORMAT_R32G32B32A32_UINT;
        break;
    }
    if (src.binding == VertexBinding::Instance) {
      dst.InputSlot = 1;
      dst.InputSlotClass = D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA;
      dst.InstanceDataStepRate = 1;
    } else {
      dst.InputSlot = 0;
      dst.InputSlotClass = D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA;
      dst.InstanceDataStepRate = 0;
    }
    dst.AlignedByteOffset = src.offset;
  }

  return program;
}

auto DX12Device::createComputeProgram(ComputeProgramDesc desc, ErrorCallback error_callback) -> Arc<Program> {
  if (isDeviceLost(pimpl)) return nullptr;
  auto program = NewResource<DX12ComputeProgram>();
  if (!program) return nullptr;
  program->compute_dxil.assign(desc.compute_code.begin(), desc.compute_code.end());

  std::vector<D3D12_ROOT_PARAMETER> root_parameters;
  root_parameters.reserve(desc.layout.bindings.size() * 2);
  std::vector<D3D12_DESCRIPTOR_RANGE> descriptor_ranges;
  descriptor_ranges.reserve(desc.layout.bindings.size() * 2);

  auto binding_register = [&desc](const Binding& binding) -> UINT {
    UINT index = 0;
    for (const Binding& other : desc.layout.bindings) {
      if (other.type == binding.type && other.binding < binding.binding) {
        index++;
      }
    }
    return index;
  };

  for (const Binding& binding : desc.layout.bindings) {
    D3D12_ROOT_PARAMETER param = {};
    param.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    if (binding.type == BindingType::CombinedImageSampler) {
      UINT texture_index = binding_register(binding);
      D3D12_DESCRIPTOR_RANGE range = {};
      range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
      range.NumDescriptors = 1;
      range.BaseShaderRegister = texture_index;
      range.RegisterSpace = 0;
      range.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
      descriptor_ranges.push_back(range);

      param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      param.DescriptorTable.NumDescriptorRanges = 1;
      param.DescriptorTable.pDescriptorRanges = &descriptor_ranges.back();
      program->texture_locations[binding.binding] = static_cast<uint32_t>(root_parameters.size());
      root_parameters.push_back(param);

      D3D12_DESCRIPTOR_RANGE sampler_range = {};
      sampler_range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
      sampler_range.NumDescriptors = 1;
      sampler_range.BaseShaderRegister = texture_index;
      sampler_range.RegisterSpace = 0;
      sampler_range.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
      descriptor_ranges.push_back(sampler_range);

      D3D12_ROOT_PARAMETER sampler_param = {};
      sampler_param.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
      sampler_param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      sampler_param.DescriptorTable.NumDescriptorRanges = 1;
      sampler_param.DescriptorTable.pDescriptorRanges = &descriptor_ranges.back();
      program->sampler_locations[binding.binding] = static_cast<uint32_t>(root_parameters.size());
      root_parameters.push_back(sampler_param);
    } else if (binding.type == BindingType::UniformBuffer) {
      param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
      param.Descriptor.ShaderRegister = binding_register(binding);
      param.Descriptor.RegisterSpace = 0;
      program->ubo_locations[binding.binding] = static_cast<uint32_t>(root_parameters.size());
      root_parameters.push_back(param);
    } else if (binding.type == BindingType::StorageBuffer) {
      param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
      param.Descriptor.ShaderRegister = binding_register(binding);
      param.Descriptor.RegisterSpace = 0;
      program->storage_locations[binding.binding] = static_cast<uint32_t>(root_parameters.size());
      root_parameters.push_back(param);
    }
  }

  D3D12_ROOT_SIGNATURE_DESC root_sig_desc = {};
  root_sig_desc.NumParameters = static_cast<UINT>(root_parameters.size());
  root_sig_desc.pParameters = root_parameters.data();
  root_sig_desc.NumStaticSamplers = 0;
  root_sig_desc.pStaticSamplers = nullptr;
  root_sig_desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;

  ComPtr<ID3DBlob> signature;
  ComPtr<ID3DBlob> error;
  HRESULT hr = D3D12SerializeRootSignature(&root_sig_desc, D3D_ROOT_SIGNATURE_VERSION_1, &signature, &error);
  if (FAILED(hr)) {
    if (error_callback.proc && error) {
      error_callback.proc(error_callback.context, static_cast<const char*>(error->GetBufferPointer()));
    }
    return nullptr;
  }
  hr = pimpl->device->CreateRootSignature(0, signature->GetBufferPointer(), signature->GetBufferSize(), IID_PPV_ARGS(&program->root_signature));
  if (!checkResult(pimpl, hr, "ID3D12Device::CreateRootSignature")) {
    if (error_callback.proc) {
      error_callback.proc(error_callback.context, "Failed to create root signature");
    }
    return nullptr;
  }
  return program;
}

auto DX12Device::createRenderPipeline(RenderPipelineDesc desc) -> Arc<Pipeline> {
  if (isDeviceLost(pimpl)) return nullptr;
  auto program = DynamicCast<DX12RenderProgram>(desc.program);
  if (!program) {
    return nullptr;
  }

  D3D12_GRAPHICS_PIPELINE_STATE_DESC pso_desc = {};
  pso_desc.pRootSignature = program->root_signature.Get();

  pso_desc.VS = {
    program->vertex_dxil.data(),
    program->vertex_dxil.size()
  };
  pso_desc.PS = {
    program->fragment_dxil.data(),
    program->fragment_dxil.size()
  };

  const bool second_target = desc.color_desc1.pixel_format != PixelFormat::Unknown;
  pso_desc.BlendState.AlphaToCoverageEnable = FALSE;
  pso_desc.BlendState.IndependentBlendEnable = second_target ? TRUE : FALSE;

  const auto setBlend = [](D3D12_RENDER_TARGET_BLEND_DESC& rt_blend, const ColorAttachmentDesc& color) {
    rt_blend.BlendEnable = color.blending_enabled;
    rt_blend.LogicOpEnable = FALSE;
    rt_blend.SrcBlend = toDX12BlendFactor(color.src_color_blend_factor);
    rt_blend.DestBlend = toDX12BlendFactor(color.dst_color_blend_factor);
    rt_blend.BlendOp = toDX12BlendOp(color.color_blend_op);
    rt_blend.SrcBlendAlpha = toDX12BlendFactor(color.src_alpha_blend_factor);
    rt_blend.DestBlendAlpha = toDX12BlendFactor(color.dst_alpha_blend_factor);
    rt_blend.BlendOpAlpha = toDX12BlendOp(color.alpha_blend_op);
    rt_blend.LogicOp = D3D12_LOGIC_OP_NOOP;
    rt_blend.RenderTargetWriteMask = color.write_enabled ? D3D12_COLOR_WRITE_ENABLE_ALL : 0;
  };
  setBlend(pso_desc.BlendState.RenderTarget[0], desc.color_desc);
  if (second_target) {
    setBlend(pso_desc.BlendState.RenderTarget[1], desc.color_desc1);
  }

  pso_desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
  pso_desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
  pso_desc.RasterizerState.FrontCounterClockwise = FALSE;
  pso_desc.RasterizerState.DepthBias = 0;
  pso_desc.RasterizerState.DepthBiasClamp = 0.0f;
  pso_desc.RasterizerState.SlopeScaledDepthBias = 0.0f;
  pso_desc.RasterizerState.DepthClipEnable = TRUE;
  pso_desc.RasterizerState.MultisampleEnable = FALSE;
  pso_desc.RasterizerState.AntialiasedLineEnable = FALSE;
  pso_desc.RasterizerState.ForcedSampleCount = 0;
  pso_desc.RasterizerState.ConservativeRaster = D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF;

  pso_desc.DepthStencilState.DepthEnable = FALSE;
  pso_desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
  pso_desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
  pso_desc.DepthStencilState.StencilEnable = desc.stencil_desc.enabled && desc.stencil_desc.pixel_format == PixelFormat::Stencil8;
  pso_desc.DepthStencilState.StencilReadMask = desc.stencil_desc.front.read_mask;
  pso_desc.DepthStencilState.StencilWriteMask = desc.stencil_desc.front.write_mask;
  pso_desc.DepthStencilState.FrontFace = toDX12StencilFaceDesc(desc.stencil_desc.front);
  pso_desc.DepthStencilState.BackFace = toDX12StencilFaceDesc(desc.stencil_desc.back);

  pso_desc.SampleMask = UINT_MAX;

  pso_desc.InputLayout.pInputElementDescs = program->input_elements.data();
  pso_desc.InputLayout.NumElements = static_cast<UINT>(program->input_elements.size());

  pso_desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;

  pso_desc.NumRenderTargets = second_target ? 2 : 1;
  pso_desc.RTVFormats[0] = toDXGIFormat(desc.color_desc.pixel_format);
  if (second_target) {
    pso_desc.RTVFormats[1] = toDXGIFormat(desc.color_desc1.pixel_format);
  }
  pso_desc.DSVFormat = desc.stencil_desc.pixel_format == PixelFormat::Stencil8 ? DXGI_FORMAT_D24_UNORM_S8_UINT : DXGI_FORMAT_UNKNOWN;

  pso_desc.SampleDesc.Count = 1;
  pso_desc.SampleDesc.Quality = 0;

  ID3D12PipelineState* pso = nullptr;
  HRESULT hr = pimpl->device->CreateGraphicsPipelineState(
      &pso_desc,
      IID_PPV_ARGS(&pso)
  );

  if (!checkResult(pimpl, hr, "ID3D12Device::CreateGraphicsPipelineState")) {
    return nullptr;
  }

  auto pipeline = NewResource<DX12RenderPipeline>();
  if (!pipeline) {
    pso->Release();
    return nullptr;
  }

  pipeline->program = program;
  pipeline->pso = pso;
  pipeline->primitive_topology = toDX12PrimitiveTopology(desc.primitive_mode);
  pipeline->stencil_enabled = pso_desc.DepthStencilState.StencilEnable;

  return pipeline;
}

auto DX12Device::createComputePipeline(ComputePipelineDesc desc) -> Arc<Pipeline> {
  if (isDeviceLost(pimpl)) return nullptr;
  auto program = DynamicCast<DX12ComputeProgram>(desc.program);
  if (!program) return nullptr;
  D3D12_COMPUTE_PIPELINE_STATE_DESC pso_desc = {};
  pso_desc.pRootSignature = program->root_signature.Get();
  pso_desc.CS = {program->compute_dxil.data(), program->compute_dxil.size()};
  ID3D12PipelineState* pso = nullptr;
  HRESULT hr = pimpl->device->CreateComputePipelineState(&pso_desc, IID_PPV_ARGS(&pso));
  if (!checkResult(pimpl, hr, "ID3D12Device::CreateComputePipelineState")) return nullptr;
  auto pipeline = NewResource<DX12ComputePipeline>();
  if (!pipeline) {
    pso->Release();
    return nullptr;
  }
  pipeline->program = program;
  pipeline->pso = pso;
  return pipeline;
}

auto DX12Device::createTexture(TextureDesc desc) -> Arc<Texture> {
  if (desc.size.width == 0 || desc.size.height == 0) return nullptr;
  if (isDeviceLost(pimpl)) return nullptr;

  auto format = toDXGIFormat(desc.pixel_format);
  if (format == DXGI_FORMAT_UNKNOWN) return nullptr;
  // (0 levels would be a full chain to Direct3D, with a view of none of it.)
  desc.mip_levels = std::clamp<uint32_t>(desc.mip_levels, 1, calculateMipLevels(desc.size.width, desc.size.height));
  pimpl->collectRetired(); // the memory of textures the GPU is done with, before more is asked for
  bool is_stencil_texture = isDX12StencilFormat(desc.pixel_format);
  DXGI_FORMAT resource_format = is_stencil_texture ? DXGI_FORMAT_R24G8_TYPELESS : format;

  D3D12_RESOURCE_DESC d3d_desc = {};
  d3d_desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  d3d_desc.Alignment = 0;
  d3d_desc.Width = desc.size.width;
  d3d_desc.Height = desc.size.height;
  d3d_desc.DepthOrArraySize = 1;
  d3d_desc.MipLevels = desc.mip_levels;
  d3d_desc.Format = resource_format;
  d3d_desc.SampleDesc.Count = 1;
  d3d_desc.SampleDesc.Quality = 0;
  d3d_desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
  d3d_desc.Flags = is_stencil_texture
      ? D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
      : ((desc.usage & RG_TEXTURE_USAGE_RENDER_TARGET) ? D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET : D3D12_RESOURCE_FLAG_NONE);

  D3D12_CLEAR_VALUE clear_value = {};
  D3D12_CLEAR_VALUE* optimized_clear_value = nullptr;
  if (is_stencil_texture) {
    clear_value.Format = format;
    clear_value.DepthStencil.Depth = 1.0f;
    clear_value.DepthStencil.Stencil = 0;
    optimized_clear_value = &clear_value;
  } else if ((desc.usage & RG_TEXTURE_USAGE_RENDER_TARGET) && desc.optimized_clear_color.has_value()) {
    clear_value.Format = format;
    clear_value.Color[0] = desc.optimized_clear_color->r;
    clear_value.Color[1] = desc.optimized_clear_color->g;
    clear_value.Color[2] = desc.optimized_clear_color->b;
    clear_value.Color[3] = desc.optimized_clear_color->a;
    optimized_clear_value = &clear_value;
  }

  D3D12_HEAP_PROPERTIES heap_props = {};
  heap_props.Type = D3D12_HEAP_TYPE_DEFAULT;
  heap_props.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
  heap_props.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
  heap_props.CreationNodeMask = 1;
  heap_props.VisibleNodeMask = 1;

  auto res = NewResource<DX12Texture>();
  if (!res) return nullptr;
  res->pimpl = pimpl;

  res->desc = desc;
  res->format = format;
  res->is_stencil = is_stencil_texture;

  HRESULT hr = pimpl->device->CreateCommittedResource(
      &heap_props,
      D3D12_HEAP_FLAG_NONE,
      &d3d_desc,
      D3D12_RESOURCE_STATE_COMMON,
      optimized_clear_value,
      IID_PPV_ARGS(&res->resource));
  if (!checkResult(pimpl, hr, "ID3D12Device::CreateCommittedResource (texture)")) {
    return nullptr;
  }
  setDebugName(res->resource.Get(), desc.label);

  if (!is_stencil_texture) {
    res->srv = pimpl->srv_allocator.allocate();
    if (res->srv.cpu.ptr == 0) {
      std::fprintf(stderr, "regfx d3d12: the shader-visible descriptor heap is full; a texture is not made\n");
      static std::atomic<bool> reported {false};
      if (!reported.exchange(true)) {
        size_t retired = 0;
        size_t unassigned = 0;
        {
          std::lock_guard lock(pimpl->retire_mutex);
          retired = pimpl->retired.size();
          for (const auto& r : pimpl->retired) unassigned += r.value == 0 ? 1 : 0;
        }
        // Retired textures still hold their descriptors; many of them waiting for a submit means
        // a command list was left open (see DX12CommandBuffer::reset).
        std::fprintf(stderr,
                     "regfx d3d12: descriptors in use %u, retired textures %zu (waiting for a submit: %zu), "
                     "command lists open %u\n",
                     pimpl->srv_allocator.liveCount(), retired, unassigned, pimpl->pending_lists.load());
      }
      res->resource.Reset();
      return nullptr;
    }

    D3D12_SHADER_RESOURCE_VIEW_DESC srv_desc = {};
    srv_desc.Format = format;
    srv_desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    srv_desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv_desc.Texture2D.MipLevels = d3d_desc.MipLevels;
    pimpl->device->CreateShaderResourceView(res->resource.Get(), &srv_desc, res->srv.cpu);
  }

  if (is_stencil_texture) {
    res->dsv = pimpl->dsv_allocator.allocate();
    if (res->dsv.cpu.ptr == 0) {
      if (res->srv.cpu.ptr != 0) {
        pimpl->srv_allocator.free(res->srv);
      }
      res->resource.Reset();
      return nullptr;
    }

    D3D12_DEPTH_STENCIL_VIEW_DESC dsv_desc = {};
    dsv_desc.Format = format;
    dsv_desc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
    dsv_desc.Flags = D3D12_DSV_FLAG_NONE;
    pimpl->device->CreateDepthStencilView(res->resource.Get(), &dsv_desc, res->dsv.cpu);
  }
  // RENDER_TARGET textures get their RTV on first use (see rtvHandle()).

  return res;
}

auto DX12Device::createSampler(SamplerDesc desc) -> Arc<Sampler> {
  if (isDeviceLost(pimpl)) return nullptr;
  auto sampler = NewResource<DX12Sampler>();
  if (!sampler) return nullptr;
  sampler->pimpl = pimpl;

  sampler->desc = std::move(desc);
  sampler->sampler = pimpl->sampler_allocator.allocate();
  if (sampler->sampler.cpu.ptr == 0) {
    std::fprintf(stderr, "regfx d3d12: the sampler descriptor heap is full; a sampler is not made\n");
    return nullptr;
  }

  D3D12_SAMPLER_DESC sampler_desc = toDX12SamplerDesc(sampler->desc);
  pimpl->device->CreateSampler(&sampler_desc, sampler->sampler.cpu);
  return sampler;
}

auto DX12Device::createBuffer(BufferDesc desc) -> Arc<Buffer> {
  if (!desc.size) return nullptr;
  if (isDeviceLost(pimpl)) return nullptr;

  auto buffer = NewResource<DX12Buffer>();
  if (!buffer) return nullptr;
  buffer->pimpl = pimpl;
  buffer->size = desc.size;

  D3D12_HEAP_PROPERTIES heap_props = {};
  D3D12_RESOURCE_STATES initial_state = D3D12_RESOURCE_STATE_COMMON;

  switch (desc.mode) {
    case StorageMode::HostVisible:
      heap_props.Type = D3D12_HEAP_TYPE_UPLOAD;
      initial_state = D3D12_RESOURCE_STATE_GENERIC_READ;
      break;

    case StorageMode::DevicePrivate:
    case StorageMode::DeviceTransient:
      heap_props.Type = D3D12_HEAP_TYPE_DEFAULT;
      if (desc.usage & RG_BUFFER_USAGE_VERTEX) {
        initial_state = D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
      } else if (desc.usage & RG_BUFFER_USAGE_INDEX) {
        initial_state = D3D12_RESOURCE_STATE_INDEX_BUFFER;
      } else if (desc.usage & RG_BUFFER_USAGE_UNIFORM) {
        initial_state = D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
      } else if (desc.usage & RG_BUFFER_USAGE_STORAGE) {
        buffer->current_state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
      } else if (desc.usage & RG_BUFFER_USAGE_TRANSFER_DST) {
        initial_state = D3D12_RESOURCE_STATE_COPY_DEST;
      } else if (desc.usage & RG_BUFFER_USAGE_TRANSFER_SRC) {
        initial_state = D3D12_RESOURCE_STATE_COPY_SOURCE;
      } else {
        initial_state = D3D12_RESOURCE_STATE_COMMON;
      }
      break;
  }

  heap_props.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
  heap_props.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
  heap_props.CreationNodeMask = 1;
  heap_props.VisibleNodeMask = 1;

  D3D12_RESOURCE_DESC resource_desc = {};
  resource_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  resource_desc.Alignment = 0;
  resource_desc.Width = desc.size;
  resource_desc.Height = 1;
  resource_desc.DepthOrArraySize = 1;
  resource_desc.MipLevels = 1;
  resource_desc.Format = DXGI_FORMAT_UNKNOWN;
  resource_desc.SampleDesc.Count = 1;
  resource_desc.SampleDesc.Quality = 0;
  resource_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  resource_desc.Flags = (desc.usage & RG_BUFFER_USAGE_STORAGE) ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;

  HRESULT hr = pimpl->device->CreateCommittedResource(
    &heap_props,
    D3D12_HEAP_FLAG_NONE,
    &resource_desc,
    initial_state,
    nullptr,
    IID_PPV_ARGS(&buffer->resource)
  );

  buffer->current_state = initial_state;

  if (!checkResult(pimpl, hr, "ID3D12Device::CreateCommittedResource (buffer)")) {
    return nullptr;
  }
  setDebugName(buffer->resource.Get(), desc.label);

  if (desc.mode == StorageMode::HostVisible) {
    D3D12_RANGE read_range = {0, 0};
    hr = buffer->resource->Map(
      0,
      &read_range,
      reinterpret_cast<void**>(&buffer->mapped_data)
    );

    if (!checkResult(pimpl, hr, "ID3D12Resource::Map")) {
      buffer->mapped_data = nullptr;
      return nullptr;
    }
  }

  return buffer;
}

auto DX12Device::createFence() -> Arc<Fence> {
  if (isDeviceLost(pimpl)) return nullptr;
  auto fence = NewResource<DX12Fence>();
  if (!fence) return nullptr;
  fence->owner = pimpl;

  HRESULT hr = pimpl->device->CreateFence(
      0,
      D3D12_FENCE_FLAG_NONE,
      IID_PPV_ARGS(&fence->fence));
  if (!checkResult(pimpl, hr, "ID3D12Device::CreateFence")) {
    return nullptr;
  }

  return fence;
}

auto DX12Device::createCommandBuffer() -> Arc<CommandBuffer> {
  if (isDeviceLost(pimpl)) return nullptr;
  auto command_buffer = NewResource<DX12CommandBuffer>();
  if (!command_buffer) return nullptr;
  command_buffer->owner = pimpl;
  command_buffer->pending_lists = &pimpl->pending_lists;
  command_buffer->device = pimpl->device;
  command_buffer->srv_heap = pimpl->srv_allocator.getHeap();
  command_buffer->sampler_heap = pimpl->sampler_allocator.getHeap();
  command_buffer->default_sampler = pimpl->default_sampler;

  HRESULT hr = pimpl->device->CreateCommandAllocator(
      D3D12_COMMAND_LIST_TYPE_DIRECT,
      IID_PPV_ARGS(&command_buffer->cmd_allocator));

  if (!checkResult(pimpl, hr, "ID3D12Device::CreateCommandAllocator")) {
    return nullptr;
  }

  hr = pimpl->device->CreateCommandList(
      0,
      D3D12_COMMAND_LIST_TYPE_DIRECT,
      command_buffer->cmd_allocator.Get(),
      nullptr,
      IID_PPV_ARGS(&command_buffer->cmd_list));

  if (!checkResult(pimpl, hr, "ID3D12Device::CreateCommandList")) {
    return nullptr;
  }
  setDebugName(command_buffer->cmd_list.Get(), "regfx command list");

  command_buffer->cmd_list->Close();
  command_buffer->recording = false;

#if defined(REGFX_ENABLE_GPU_TRACE)
  if (pimpl->gpu_trace.enabled) {
    D3D12_QUERY_HEAP_DESC heap_desc = {};
    heap_desc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    heap_desc.Count = DX12GpuTrace::MAX_MARKS;
    D3D12_HEAP_PROPERTIES readback_props = {};
    readback_props.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC readback_desc = {};
    readback_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    readback_desc.Width = DX12GpuTrace::MAX_MARKS * sizeof(UINT64);
    readback_desc.Height = 1;
    readback_desc.DepthOrArraySize = 1;
    readback_desc.MipLevels = 1;
    readback_desc.SampleDesc.Count = 1;
    readback_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (SUCCEEDED(pimpl->device->CreateQueryHeap(&heap_desc, IID_PPV_ARGS(&command_buffer->trace_heap))) &&
        SUCCEEDED(pimpl->device->CreateCommittedResource(&readback_props, D3D12_HEAP_FLAG_NONE, &readback_desc,
                                                         D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                         IID_PPV_ARGS(&command_buffer->trace_readback)))) {
      command_buffer->trace = &pimpl->gpu_trace;
    }
  }
#endif

  return command_buffer;
}

void DX12Device::waitForAllFences(std::span<Fence*> fences, uint64_t timeout_ns) {
  // All of them, so one after another against a common deadline. (DX12Fence::wait takes one
  // that is already signaled.)
  const auto start = std::chrono::steady_clock::now();
  for (Fence* f : fences) {
    auto* fence = DynamicCast<DX12Fence>(f);
    RG_CHECK(fence);
    if (!fence) continue;
    uint64_t remaining = UINT64_MAX;
    if (timeout_ns != UINT64_MAX) {
      const auto elapsed = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
      remaining = elapsed < timeout_ns ? timeout_ns - elapsed : 0;
    }
    fence->wait(remaining);
  }
}

auto DX12Device::readTexture(const Arc<Texture>& texture_ptr, TextureReadback* out, std::string* error) -> bool {
  const auto fail = [error](const char* message) {
    if (error) *error = message;
    return false;
  };
  if (out == nullptr) return fail("no output given");
  auto* texture = DynamicCast<DX12Texture>(texture_ptr.get());
  if (texture == nullptr || !texture->resource) return fail("not a Direct3D 12 texture");
  if (isDeviceLost(pimpl)) return fail("the device is lost");
  if (texture->is_stencil) return fail("a stencil texture cannot be read back");
  const size_t pixel_size = bytesPerPixel(texture->desc.pixel_format);
  if (pixel_size == 0) return fail("the texture's pixel format cannot be read back");

  const D3D12_RESOURCE_DESC resource_desc = texture->resource->GetDesc();
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint = {};
  UINT rows = 0;
  UINT64 row_size = 0;
  UINT64 total = 0;
  pimpl->device->GetCopyableFootprints(&resource_desc, 0, 1, 0, &footprint, &rows, &row_size, &total);
  if (total == 0 || rows == 0) return fail("the texture has no copyable footprint");

  D3D12_HEAP_PROPERTIES heap = {};
  heap.Type = D3D12_HEAP_TYPE_READBACK;
  D3D12_RESOURCE_DESC buffer_desc = {};
  buffer_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  buffer_desc.Width = total;
  buffer_desc.Height = 1;
  buffer_desc.DepthOrArraySize = 1;
  buffer_desc.MipLevels = 1;
  buffer_desc.SampleDesc.Count = 1;
  buffer_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  ComPtr<ID3D12Resource> readback;
  if (!checkResult(pimpl,
                   pimpl->device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer_desc,
                                                          D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&readback)),
                   "ID3D12Device::CreateCommittedResource (readback)")) {
    return fail("the readback buffer could not be made");
  }

  Arc<CommandBuffer> command_buffer = createCommandBuffer();
  Arc<Fence> fence = createFence();
  auto* commands = DynamicCast<DX12CommandBuffer>(command_buffer.get());
  if (commands == nullptr || !fence) return fail("the copy could not be recorded");
  commands->begin();
  if (!commands->recording) return fail("the copy could not be recorded");
  ID3D12GraphicsCommandList* list = commands->cmd_list.Get();
  // What the texture was in is put back afterwards, so a swapchain image still goes to the
  // present it was rendered for and a render target is found where regfx left it.
  const D3D12_RESOURCE_STATES previous = texture->current_state;
  texture->transitionResource(list, D3D12_RESOURCE_STATE_COPY_SOURCE);
  D3D12_TEXTURE_COPY_LOCATION src = {};
  src.pResource = texture->resource.Get();
  src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  src.SubresourceIndex = 0;
  D3D12_TEXTURE_COPY_LOCATION dst = {};
  dst.pResource = readback.Get();
  dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
  dst.PlacedFootprint = footprint;
  list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
  texture->transitionResource(list, previous);
  pimpl->graphics_queue.submit(command_buffer.get(), fence.get());
  fence->wait(UINT64_MAX);
  if (isDeviceLost(pimpl)) return fail("the device was lost during the copy");

  const uint32_t width = texture->desc.size.width;
  const uint32_t height = std::min<uint32_t>(texture->desc.size.height, rows);
  out->size = Size {width, height};
  out->pixel_format = texture->desc.pixel_format;
  out->row_bytes = static_cast<size_t>(width) * pixel_size;
  out->pixels.assign(out->row_bytes * height, 0);

  void* mapped = nullptr;
  const D3D12_RANGE read_range = {0, static_cast<SIZE_T>(total)};
  if (!checkResult(pimpl, readback->Map(0, &read_range, &mapped), "ID3D12Resource::Map (readback)") || mapped == nullptr) {
    return fail("the readback buffer could not be mapped");
  }
  const auto* base = static_cast<const uint8_t*>(mapped) + footprint.Offset;
  for (uint32_t y = 0; y < height; ++y) {
    std::memcpy(out->pixels.data() + y * out->row_bytes, base + static_cast<size_t>(y) * footprint.Footprint.RowPitch,
                out->row_bytes);
  }
  const D3D12_RANGE written = {0, 0};
  readback->Unmap(0, &written);
  return true;
}

} // namespace regfx

#endif
