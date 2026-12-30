// Where the memory of a running regfx goes.
//
//   regfx_mem_bench [--size WxH] [--stage NAME] [--stacks N] [--assets DIR]
//
// Runs one workload after another on a single context (the scenes of regfx_gpu_bench, text
// that changes size every frame, emoji, a paragraph with font fallback, blurred layers of
// changing size, large image uploads, an SVG of paths) and prints after each, and again after
// a few hundred empty frames, what is still held:
//
//   - every GPU buffer and texture, by label, from a Device that stands between regfx and the
//     backend and remembers what it handed out;
//   - the C++ heap (operator new is replaced here and keeps a call stack per block), with the
//     functions that hold the most;
//   - everything that goes through regfx's own Allocator (FreeType);
//   - what the process and the video memory manager say, for the parts no counter sees.
//
// Windows / Direct3D 12 only, like regfx_gpu_bench. A RelWithDebInfo build has the symbols
// the call stacks are printed with.

#include "gpu_bench_scene.hpp"
#include "support/svg_scene.hpp"

#include <regfx/backend_d3d12.hpp>
#include <regfx/canvas.hpp>
#include <regfx/context.hpp>
#include <regfx/ftmgr.hpp>
#include <regfx/path.hpp>
#include <regfx/text.hpp>

#include <context_internal.hpp>
#include <util.hpp>

#include <d3d12.h>
#include <dxgi1_6.h>
#include <psapi.h>
#include <wrl/client.h>
#include <dbghelp.h>

#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <unordered_map>

using namespace regfx;
using Microsoft::WRL::ComPtr;

// ---------------------------------------------------------------------------------------------
// The C++ heap: every block with the stack that allocated it.
// ---------------------------------------------------------------------------------------------

namespace heap {

constexpr int STACK_DEPTH = 20;

template<class T>
struct RawAllocator {
  using value_type = T;
  RawAllocator() = default;
  template<class U>
  RawAllocator(const RawAllocator<U>&) {}
  auto allocate(size_t n) -> T* { return static_cast<T*>(std::malloc(n * sizeof(T))); }
  void deallocate(T* p, size_t) { std::free(p); }
  template<class U>
  auto operator==(const RawAllocator<U>&) const -> bool { return true; }
};

struct Stack {
  void* frames[STACK_DEPTH] = {};
  size_t live_bytes = 0;
  size_t live_blocks = 0;
};

struct Block {
  uint32_t size = 0;
  uint32_t stack = 0;
};

template<class K, class V>
using Map = std::unordered_map<K, V, std::hash<K>, std::equal_to<K>, RawAllocator<std::pair<const K, V>>>;

struct State {
  std::mutex mutex;
  Map<void*, Block> blocks;
  Map<uint64_t, uint32_t> stack_ids;
  std::vector<Stack, RawAllocator<Stack>> stacks;
  size_t live_bytes = 0;
  size_t peak_bytes = 0;
  size_t allocator_bytes = 0; // through regfx::Allocator (not operator new)
  size_t allocations = 0;     // blocks ever allocated
  size_t allocated_bytes = 0; // bytes ever allocated
};

State* g_state = nullptr;
thread_local bool t_inside = false;

void note(void* p, size_t size, bool through_allocator) {
  if (!g_state || t_inside || !p) return;
  t_inside = true;
  void* frames[STACK_DEPTH] = {};
  ULONG hash = 0;
  CaptureStackBackTrace(2, STACK_DEPTH, frames, &hash);
  uint64_t key = 1469598103934665603ull;
  for (void* f : frames) {
    key = (key ^ reinterpret_cast<uintptr_t>(f)) * 1099511628211ull;
  }
  {
    std::lock_guard<std::mutex> lock(g_state->mutex);
    auto [it, added] = g_state->stack_ids.try_emplace(key, static_cast<uint32_t>(g_state->stacks.size()));
    if (added) {
      Stack s;
      std::memcpy(s.frames, frames, sizeof(frames));
      g_state->stacks.push_back(s);
    }
    Stack& s = g_state->stacks[it->second];
    s.live_bytes += size;
    s.live_blocks++;
    g_state->blocks[p] = {static_cast<uint32_t>(size), it->second};
    g_state->live_bytes += size;
    g_state->allocations++;
    g_state->allocated_bytes += size;
    g_state->peak_bytes = std::max(g_state->peak_bytes, g_state->live_bytes);
    if (through_allocator) {
      g_state->allocator_bytes += size;
    }
  }
  t_inside = false;
}

void forget(void* p, bool through_allocator) {
  if (!g_state || t_inside || !p) return;
  t_inside = true;
  {
    std::lock_guard<std::mutex> lock(g_state->mutex);
    auto it = g_state->blocks.find(p);
    if (it != g_state->blocks.end()) {
      Stack& s = g_state->stacks[it->second.stack];
      s.live_bytes -= it->second.size;
      s.live_blocks--;
      g_state->live_bytes -= it->second.size;
      if (through_allocator) {
        g_state->allocator_bytes -= it->second.size;
      }
      g_state->blocks.erase(it);
    }
  }
  t_inside = false;
}

void start() {
  t_inside = true;
  g_state = new (std::malloc(sizeof(State))) State();
  t_inside = false;
}

/// Bytes the C runtime heap has in use: operator new, malloc (HarfBuzz, path meshes) and
/// regfx's Allocator together.
auto crtBusy() -> size_t {
  const HANDLE h = reinterpret_cast<HANDLE>(_get_heap_handle());
  PROCESS_HEAP_ENTRY e = {};
  size_t busy = 0;
  HeapLock(h);
  while (HeapWalk(h, &e)) {
    if (e.wFlags & PROCESS_HEAP_ENTRY_BUSY) {
      busy += e.cbData;
    }
  }
  HeapUnlock(h);
  return busy;
}

} // namespace heap

void* operator new(size_t size) {
  void* p = std::malloc(size ? size : 1);
  if (!p) {
    throw std::bad_alloc();
  }
  heap::note(p, size, false);
  return p;
}
void* operator new[](size_t size) { return operator new(size); }
void* operator new(size_t size, const std::nothrow_t&) noexcept {
  void* p = std::malloc(size ? size : 1);
  heap::note(p, size, false);
  return p;
}
void* operator new[](size_t size, const std::nothrow_t& t) noexcept { return operator new(size, t); }
void* operator new(size_t size, std::align_val_t align) {
  void* p = _aligned_malloc(size ? size : 1, static_cast<size_t>(align));
  if (!p) {
    throw std::bad_alloc();
  }
  heap::note(p, size, false);
  return p;
}
void* operator new[](size_t size, std::align_val_t align) { return operator new(size, align); }
void operator delete(void* p) noexcept {
  heap::forget(p, false);
  std::free(p);
}
void operator delete[](void* p) noexcept { operator delete(p); }
void operator delete(void* p, size_t) noexcept { operator delete(p); }
void operator delete[](void* p, size_t) noexcept { operator delete(p); }
void operator delete(void* p, std::align_val_t) noexcept {
  heap::forget(p, false);
  _aligned_free(p);
}
void operator delete[](void* p, std::align_val_t a) noexcept { operator delete(p, a); }
void operator delete(void* p, size_t, std::align_val_t a) noexcept { operator delete(p, a); }
void operator delete[](void* p, size_t, std::align_val_t a) noexcept { operator delete(p, a); }

namespace {

/// regfx's Allocator (FreeType allocates through it), counted like operator new.
class CountingAllocator final : public Allocator {
  SystemAllocator base;

public:
  auto allocate(size_t size, size_t alignment) -> void* override {
    void* p = base.allocate(size, alignment);
    heap::note(p, size, true);
    return p;
  }
  auto reallocate(void* original, size_t size, size_t alignment) -> void* override {
    heap::forget(original, true);
    void* p = base.reallocate(original, size, alignment);
    heap::note(p, size, true);
    return p;
  }
  void free(void* mem) override {
    heap::forget(mem, true);
    base.free(mem);
  }
};

// ---------------------------------------------------------------------------------------------
// The GPU: a Device that remembers what it handed out.
// ---------------------------------------------------------------------------------------------

class CountingDevice final : public Device {
public:
  struct Item {
    std::weak_ptr<Resource> resource;
    std::string label;
    size_t bytes = 0;
    bool texture = false;
    bool host = false;
  };
  struct Sum {
    size_t count = 0;
    size_t bytes = 0;
  };

  Device* inner = nullptr;
  std::vector<Item> items;
  size_t created_buffers = 0, created_textures = 0;
  size_t created_buffer_bytes = 0, created_texture_bytes = 0;

  explicit CountingDevice(Device* inner_in) : inner(inner_in) {}

  auto getBackendType() -> BackendType override { return inner->getBackendType(); }
  auto getDeviceName() -> std::string override { return inner->getDeviceName(); }
  auto getMemoryInfo() -> MemoryInfo override { return inner->getMemoryInfo(); }
  auto getFeatures() -> DeviceFeatures override { return inner->getFeatures(); }
  auto getGraphicsQueue() -> Queue* override { return inner->getGraphicsQueue(); }
  auto getComputeQueue() -> Queue* override { return inner->getComputeQueue(); }
  auto createRenderProgram(RenderProgramDesc desc, ErrorCallback cb) -> regfx::Arc<Program> override { return inner->createRenderProgram(desc, cb); }
  auto createComputeProgram(ComputeProgramDesc desc, ErrorCallback cb) -> regfx::Arc<Program> override { return inner->createComputeProgram(desc, cb); }
  auto createRenderPipeline(RenderPipelineDesc desc) -> regfx::Arc<Pipeline> override { return inner->createRenderPipeline(desc); }
  auto createComputePipeline(ComputePipelineDesc desc) -> regfx::Arc<Pipeline> override { return inner->createComputePipeline(desc); }
  auto createSampler(SamplerDesc desc) -> regfx::Arc<Sampler> override { return inner->createSampler(desc); }
  auto createFence() -> regfx::Arc<Fence> override { return inner->createFence(); }
  auto createCommandBuffer() -> regfx::Arc<CommandBuffer> override { return inner->createCommandBuffer(); }
  void waitForAllFences(std::span<Fence*> fences, uint64_t timeout_ns) override { inner->waitForAllFences(fences, timeout_ns); }

  auto createTexture(TextureDesc desc) -> regfx::Arc<Texture> override {
    regfx::Arc<Texture> t = inner->createTexture(desc);
    if (!t) return t;
    size_t bytes = 0, w = desc.size.width, h = desc.size.height;
    for (uint32_t level = 0; level < std::max(desc.mip_levels, 1u); level++) {
      bytes += w * h * bytesPerPixel(desc.pixel_format);
      w = std::max<size_t>(w / 2, 1);
      h = std::max<size_t>(h / 2, 1);
    }
    items.push_back({t, desc.label.empty() ? "(texture)" : desc.label, bytes, true, false});
    created_textures++;
    created_texture_bytes += bytes;
    return t;
  }

  auto createBuffer(BufferDesc desc) -> regfx::Arc<Buffer> override {
    regfx::Arc<Buffer> b = inner->createBuffer(desc);
    if (!b) return b;
    std::string label = desc.label;
    if (label.empty()) {
      label = desc.usage & RG_BUFFER_USAGE_TRANSFER_SRC ? "(upload buffer)" : "(buffer)";
    }
    items.push_back({b, label, desc.size, false, desc.mode == StorageMode::HostVisible});
    created_buffers++;
    created_buffer_bytes += desc.size;
    return b;
  }

  /// What is still alive, by kind and label.
  auto live() -> std::map<std::string, Sum> {
    std::erase_if(items, [](const Item& i) { return i.resource.expired(); });
    std::map<std::string, Sum> out;
    for (const Item& i : items) {
      Sum& s = out[std::string(i.texture ? "texture  " : (i.host ? "host buf " : "gpu buf  ")) + i.label];
      s.count++;
      s.bytes += i.bytes;
    }
    return out;
  }
};

// ---------------------------------------------------------------------------------------------
// The system's view
// ---------------------------------------------------------------------------------------------

struct Gpu {
  ComPtr<ID3D12Device> device;
  ComPtr<ID3D12CommandQueue> queue;
  ComPtr<IDXGIAdapter3> adapter;
  std::unique_ptr<DX12Device> backend;

  auto init() -> bool {
    ComPtr<IDXGIFactory4> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return false;
    ComPtr<IDXGIAdapter1> first;
    for (UINT i = 0; factory->EnumAdapters1(i, &first) != DXGI_ERROR_NOT_FOUND; i++) {
      if (SUCCEEDED(D3D12CreateDevice(first.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)))) break;
      first.Reset();
    }
    if (!device) return false;
    first.As(&adapter);
    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    if (FAILED(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)))) return false;
    backend.reset(DX12Device::Create(device.Get(), queue.Get()));
    return backend != nullptr;
  }

  auto makeTarget(uint32_t w, uint32_t h) -> ComPtr<ID3D12Resource> {
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rd.Width = w;
    rd.Height = h;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    rd.SampleDesc.Count = 1;
    rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    ComPtr<ID3D12Resource> res;
    device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_PRESENT, nullptr, IID_PPV_ARGS(&res));
    return res;
  }

  /// Video memory of this process: dedicated (local) and shared (non-local).
  void videoMemory(size_t& local, size_t& shared) const {
    local = shared = 0;
    if (!adapter) return;
    DXGI_QUERY_VIDEO_MEMORY_INFO info = {};
    if (SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
      local = info.CurrentUsage;
    }
    if (SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &info))) {
      shared = info.CurrentUsage;
    }
  }
};

auto loadFile(const std::filesystem::path& p) -> std::vector<uint8_t> {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) return {};
  std::vector<uint8_t> data(static_cast<size_t>(f.tellg()));
  f.seekg(0);
  f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
  return data;
}

auto shaderLoader(void*, std::string_view name, uint8_t* buffer) -> size_t {
  // Not cached: the bytes of the shaders are not regfx's memory.
  const std::vector<uint8_t> data = loadFile(std::filesystem::path(REGFX_PREBUILT_DIR) / std::string(name));
  if (buffer) {
    std::memcpy(buffer, data.data(), data.size());
  }
  return data.size();
}

void errorCallback(void*, std::string_view s) {
  std::fprintf(stderr, "regfx error: %.*s\n", static_cast<int>(s.size()), s.data());
}

auto toColor(gpubench::Rgba c) -> Color {
  return ColorF(c.r, c.g, c.b, c.a);
}

class RegfxPainter final : public gpubench::Painter {
public:
  Canvas* canvas = nullptr;
  regfx::Arc<Typeface> face;
  std::vector<regfx::Arc<Image>> images;
  std::map<int, Font> fonts; // by size in 1/4 px

  void clear(gpubench::Rgba color) override { canvas->clearColor(toColor(color)); }
  void rect(float x, float y, float w, float h, float radius, gpubench::Rgba color) override {
    Paint paint;
    paint.color = toColor(color);
    canvas->drawRoundedRect(paint, RRect {Rect::MakeXYWH(x, y, w, h), Rounding(radius)});
  }
  void gradient(float x, float y, float w, float h, float radius, gpubench::Rgba top, gpubench::Rgba bottom) override {
    Gradient g;
    g.start = {x, y};
    g.end = {x, y + h};
    g.stop_count = 2;
    g.stops[0] = 0.0f;
    g.stops[1] = 1.0f;
    g.colors[0] = toColor(top);
    g.colors[1] = toColor(bottom);
    Paint paint;
    paint.color = RG_WHITE;
    paint.color_source.fill = g;
    canvas->drawRoundedRect(paint, RRect {Rect::MakeXYWH(x, y, w, h), Rounding(radius)});
  }
  void shadow(float x, float y, float w, float h, float radius, float dy, float blur, gpubench::Rgba color) override {
    BoxShadow s;
    s.offset = {0, dy};
    s.blur_radius = blur;
    s.color = toColor(color);
    canvas->drawBoxShadow(RRect {Rect::MakeXYWH(x, y, w, h), Rounding(radius)}, s);
  }
  void image(int index, float x, float y, float w, float h, float radius) override {
    const float n = static_cast<float>(gpubench::IMAGE_SIZE);
    canvas->drawImageRRect(images[static_cast<size_t>(index) % images.size()], Rect {0, 0, n, n},
                           RRect {Rect::MakeXYWH(x, y, w, h), Rounding(radius)}, SamplingOptions::Linear(), nullptr);
  }
  void text(float x, float y, float size, gpubench::Rgba color, const char* utf8) override {
    const int key = static_cast<int>(size * 4.0f + 0.5f);
    auto it = fonts.find(key);
    if (it == fonts.end()) {
      it = fonts.emplace(key, Font(face, size)).first;
    }
    Paint paint;
    paint.color = toColor(color);
    canvas->drawText(paint, it->second, {x, y}, utf8);
  }
  void pushClip(float x, float y, float w, float h, float radius, float dx, float dy) override {
    canvas->save();
    if (radius > 0.0f) {
      canvas->clipRoundedRect(RRect {Rect::MakeXYWH(x, y, w, h), Rounding(radius)});
    } else {
      canvas->clipRect(Rect::MakeXYWH(x, y, w, h));
    }
    canvas->translate(dx, dy);
  }
  void popClip() override { canvas->restore(); }
};

constexpr double MB = 1.0 / (1024.0 * 1024.0);

struct Bench {
  Gpu gpu;
  std::unique_ptr<CountingDevice> device;
  std::unique_ptr<Context> context;
  std::unique_ptr<FtLibrary> ft;
  std::unique_ptr<FontManager> fonts;
  ComPtr<ID3D12Resource> target;
  regfx::Arc<Texture> surface;
  regfx::Arc<CommandBuffer> cmd;
  regfx::Arc<Fence> fence;
  Canvas canvas;
  uint32_t W = 1920, H = 1080;
  int stacks = 14;
  size_t peak_gpu = 0;

  template<class Draw>
  void frame(Draw&& draw) {
    canvas.setContext(context.get());
    canvas.setSurface(surface);
    draw(canvas);
    cmd->reset();
    cmd->begin();
    canvas.encodeCommands(cmd.get());
    cmd->end();
    gpu.backend->getGraphicsQueue()->submit(cmd.get(), fence.get());
    fence->wait();
    fence->reset();
    canvas.reset();
    context->resetTransientsBuffers();
    context->processEvents();
    size_t now = 0;
    for (const auto& i : device->items) {
      if (!i.resource.expired()) {
        now += i.bytes;
      }
    }
    peak_gpu = std::max(peak_gpu, now);
  }

  /// Another render target (a panel or a window frame is not 1920x1080).
  void resize(uint32_t w, uint32_t h) {
    gpu.backend->getGraphicsQueue()->waitIdle();
    W = w;
    H = h;
    surface.reset();
    target = gpu.makeTarget(W, H);
    surface = gpu.backend->wrapFramebuffer(target.Get());
  }

  /// `frames` frames of `draw` after `warmup` ones: what a frame costs once everything it needs
  /// is there (time of recording + encoding, heap blocks allocated, GPU objects created).
  template<class Draw>
  void steady(const char* name, int warmup, int frames, Draw&& draw) {
    for (int f = 0; f < warmup; f++) {
      frame([&](Canvas& c) { draw(c, f); });
    }
    const size_t blocks = heap::g_state->allocations, bytes = heap::g_state->allocated_bytes;
    const size_t bufs = device->created_buffers, texs = device->created_textures;
    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t0);
    for (int f = 0; f < frames; f++) {
      frame([&](Canvas& c) { draw(c, warmup + f); });
    }
    QueryPerformanceCounter(&t1);
    const double n = frames;
    std::printf("  [%s] steady state over %d frames: %.1f us/frame (record + encode + submit + wait), heap %.1f blocks / %.0f bytes per frame, "
                "GPU objects created per frame: %.3f buffers, %.3f textures\n",
                name, frames, static_cast<double>(t1.QuadPart - t0.QuadPart) * 1e6 / static_cast<double>(freq.QuadPart) / n,
                static_cast<double>(heap::g_state->allocations - blocks) / n, static_cast<double>(heap::g_state->allocated_bytes - bytes) / n,
                static_cast<double>(device->created_buffers - bufs) / n, static_cast<double>(device->created_textures - texs) / n);
  }

  void idle(int frames) {
    for (int i = 0; i < frames; i++) {
      frame([](Canvas& c) { c.clearColor(RG_BLACK); });
    }
  }

  void report(const char* title, bool with_stacks) {
    gpu.backend->getGraphicsQueue()->waitIdle();
    std::printf("\n=== %s\n", title);
    size_t gpu_tex = 0, gpu_host = 0, gpu_buf = 0;
    const auto live = device->live();
    std::vector<std::pair<std::string, CountingDevice::Sum>> rows(live.begin(), live.end());
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.bytes > b.second.bytes; });
    for (const auto& [name, sum] : rows) {
      if (name.rfind("texture", 0) == 0) {
        gpu_tex += sum.bytes;
      } else if (name.rfind("host", 0) == 0) {
        gpu_host += sum.bytes;
      } else {
        gpu_buf += sum.bytes;
      }
    }
    PROCESS_MEMORY_COUNTERS_EX pmc = {};
    GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc));
    size_t local = 0, shared = 0;
    gpu.videoMemory(local, shared);
    const size_t crt = heap::crtBusy();
    std::printf("  GPU objects of regfx: textures %.2f MB, host-visible buffers %.2f MB, other buffers %.2f MB  (peak of all since the last report %.2f MB)\n",
                gpu_tex * MB, gpu_host * MB, gpu_buf * MB, peak_gpu * MB);
    std::printf("  C++ heap %.2f MB (peak %.2f), of it through regfx::Allocator %.2f MB; whole C runtime heap %.2f MB\n",
                heap::g_state->live_bytes * MB, heap::g_state->peak_bytes * MB, heap::g_state->allocator_bytes * MB, crt * MB);
    std::printf("  process: private %.1f MB, working set %.1f MB; video memory: dedicated %.1f MB, shared %.1f MB\n",
                pmc.PrivateUsage * MB, pmc.WorkingSetSize * MB, local * MB, shared * MB);
    const PathStore::Memory pm = context->getPrivate()->getPathStore().getMemory(context->getPrivate()->path_frame);
    std::printf("  texture pool idle %.2f MB; path store CPU %.2f MB (meshes %.2f, draws %.2f, instances %.2f, scratch %.2f)\n",
                context->getPrivate()->texture_pool.idleBytes() * MB, pm.cpu() * MB, pm.meshes * MB, pm.draws * MB, pm.instances * MB,
                pm.scratch * MB);
    for (const auto& [name, sum] : rows) {
      if (sum.bytes < 4096) continue;
      std::printf("    %9.3f MB  x%-4zu %s\n", sum.bytes * MB, sum.count, name.c_str());
    }
    peak_gpu = 0;
    heap::g_state->peak_bytes = heap::g_state->live_bytes;
    if (with_stacks && stacks > 0) {
      reportStacks();
    }
  }

  /// The functions that hold the most heap: every block is charged to the innermost frames of
  /// its stack that are not the allocator or the standard library.
  void reportStacks() {
    heap::t_inside = true;
    {
      const HANDLE process = GetCurrentProcess();
      static bool sym = false;
      if (!sym) {
        SymSetOptions(SYMOPT_LOAD_LINES | SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS);
        SymInitialize(process, nullptr, TRUE);
        sym = true;
      }
      std::vector<heap::Stack> snapshot;
      {
        std::lock_guard<std::mutex> lock(heap::g_state->mutex);
        snapshot.assign(heap::g_state->stacks.begin(), heap::g_state->stacks.end());
      }
      std::unordered_map<void*, std::string> names;
      auto nameOf = [&](void* address) -> const std::string& {
        auto it = names.find(address);
        if (it != names.end()) return it->second;
        char buffer[sizeof(SYMBOL_INFO) + 512] = {};
        auto* info = reinterpret_cast<SYMBOL_INFO*>(buffer);
        info->SizeOfStruct = sizeof(SYMBOL_INFO);
        info->MaxNameLen = 511;
        DWORD64 displacement = 0;
        std::string name = "?";
        if (SymFromAddr(process, reinterpret_cast<DWORD64>(address), &displacement, info)) {
          name = info->Name;
        }
        return names.emplace(address, std::move(name)).first->second;
      };
      auto boring = [](const std::string& n) {
        return n.rfind("std::", 0) == 0 || n.rfind("operator new", 0) == 0 || n.find("heap::") != std::string::npos ||
               n.find("CountingAllocator") != std::string::npos || n.find("StlAllocator") != std::string::npos ||
               n.rfind("regfx::New<", 0) == 0 || n.rfind("regfx::NewResource", 0) == 0 || n == "?" ||
               n.find("SystemAllocator") != std::string::npos || n.find("ftAlloc") != std::string::npos ||
               n.find("ftRealloc") != std::string::npos || n.rfind("ft_mem_", 0) == 0 || n.rfind("FT_", 0) == 0 ||
               n.rfind("ft_", 0) == 0;
      };
      struct Row {
        size_t bytes = 0;
        size_t blocks = 0;
      };
      std::map<std::string, Row> by_site;
      for (const heap::Stack& s : snapshot) {
        if (s.live_bytes == 0) continue;
        std::string site;
        int taken = 0;
        for (void* f : s.frames) {
          if (!f) break;
          const std::string& n = nameOf(f);
          if (boring(n)) continue;
          if (!site.empty()) {
            site += " < ";
          }
          site += n.substr(0, 70);
          if (++taken == 3) break;
        }
        if (site.empty()) {
          site = "(unknown)";
        }
        Row& r = by_site[site];
        r.bytes += s.live_bytes;
        r.blocks += s.live_blocks;
      }
      std::vector<std::pair<std::string, Row>> rows(by_site.begin(), by_site.end());
      std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.bytes > b.second.bytes; });
      std::printf("  heap by call site (innermost first):\n");
      for (int i = 0; i < stacks && i < static_cast<int>(rows.size()); i++) {
        std::printf("    %9.3f MB  %7zu blocks  %s\n", rows[i].second.bytes * MB, rows[i].second.blocks, rows[i].first.c_str());
      }
    }
    heap::t_inside = false;
  }
};

} // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  Bench b;
  std::string only, assets = REGFX_TESTS_ASSETS_DIR;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    auto value = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--size") {
      if (std::sscanf(value(), "%ux%u", &b.W, &b.H) != 2) return 1;
    } else if (a == "--stage") {
      only = value();
    } else if (a == "--stacks") {
      b.stacks = std::atoi(value());
    } else if (a == "--assets") {
      assets = value();
    } else {
      std::printf("usage: regfx_mem_bench [--size WxH] [--stage NAME] [--stacks N] [--assets DIR]\n");
      return 1;
    }
  }

  heap::start();
  ALLOCATOR = std::make_unique<CountingAllocator>();
  // What the process holds after each step of starting up (private bytes: the driver's and
  // the runtime's memory is most of it, and regfx decides how much of it is asked for).
  auto step = [&](const char* what) {
    PROCESS_MEMORY_COUNTERS_EX pmc = {};
    GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc));
    size_t local = 0, shared = 0;
    b.gpu.videoMemory(local, shared);
    std::printf("  startup: %-46s private %6.1f MB, video memory %5.1f + %5.1f MB\n", what, pmc.PrivateUsage * MB, local * MB, shared * MB);
  };
  step("process started");

  if (!b.gpu.init()) {
    std::fprintf(stderr, "Direct3D 12 is not available\n");
    return 1;
  }
  step("D3D12 device, queue, regfx backend");
  b.device = std::make_unique<CountingDevice>(b.gpu.backend.get());
  b.context.reset(Context::Create(b.device.get()));
  if (!b.context->createObjects({nullptr, shaderLoader}, {nullptr, errorCallback})) {
    std::fprintf(stderr, "createObjects failed\n");
    return 1;
  }
  b.gpu.backend->getGraphicsQueue()->waitIdle();
  step("Context::createObjects (programs)");
  b.ft = std::make_unique<FtLibrary>();
  b.fonts = std::make_unique<FontManager>(b.ft.get(), b.device.get());
  b.context->setFontManager(b.fonts.get());
  b.target = b.gpu.makeTarget(b.W, b.H);
  b.surface = b.gpu.backend->wrapFramebuffer(b.target.Get());
  b.cmd = b.gpu.backend->createCommandBuffer();
  b.fence = b.gpu.backend->createFence();

  RegfxPainter painter;
  painter.canvas = &b.canvas;
  const std::vector<uint8_t> face_data = loadFile(R"(C:\Windows\Fonts\segoeui.ttf)");
  if (face_data.empty()) {
    std::fprintf(stderr, "C:\\Windows\\Fonts\\segoeui.ttf not found\n");
    return 1;
  }
  painter.face = b.fonts->loadTypeface(face_data);
  for (int i = 0; i < gpubench::IMAGE_COUNT; i++) {
    const std::vector<uint8_t> px = gpubench::makeImagePixels(i);
    painter.images.push_back(Image::MakeRaster(ImageInfo::Make(gpubench::IMAGE_SIZE, gpubench::IMAGE_SIZE, ColorType::RGBA8888), px.data(), 0, {}));
  }
  const float scale = static_cast<float>(b.W) / 1920.0f;

  std::printf("regfx memory, %ux%u target, Direct3D 12 (%s)\n", b.W, b.H, b.gpu.backend->getDeviceName().c_str());
  step("FreeType, a typeface, target, command buffer");
  b.idle(4);
  step("4 empty frames");
  b.report("start: context, programs, one typeface, 32 images of 128x128 not drawn yet", true);

  auto wanted = [&](const char* name) { return only.empty() || only == name; };
  auto stage = [&](const char* name, const char* what, auto&& run) {
    if (!wanted(name)) return;
    run();
    b.report((std::string(name) + ": " + what).c_str(), true);
    b.idle(700);
    b.report((std::string(name) + ", 700 empty frames later").c_str(), false);
  };

  for (const gpubench::Scene& scene : gpubench::scenes()) {
    stage(scene.name, scene.what, [&] {
      for (int f = 0; f < 240; f++) {
        b.frame([&](Canvas&) { scene.draw(painter, f, scale); });
      }
    });
  }

  stage("zoomtext", "a page of text whose size changes every frame (300 frames)", [&] {
    for (int f = 0; f < 300; f++) {
      b.frame([&](Canvas& c) {
        c.clearColor(RG_WHITE);
        const float size = 12.0f + 0.25f * static_cast<float>(f % 120);
        const Font font(painter.face, size);
        Paint ink;
        ink.color = RG_BLACK;
        for (int line = 0; line < 30; line++) {
          c.drawText(ink, font, {40.0f, 40.0f + size * 1.3f * static_cast<float>(line + 1)},
                     "The quick brown fox jumps over the lazy dog 0123456789 Sphinx of black quartz, judge my vow");
        }
      });
    }
  });

  stage("labels", "4000 different strings through drawText (the ShapeText cache), 100 frames", [&] {
    const Font font(painter.face, 14.0f);
    Paint ink;
    ink.color = RG_BLACK;
    for (int f = 0; f < 100; f++) {
      b.frame([&](Canvas& c) {
        c.clearColor(RG_WHITE);
        for (int i = 0; i < 40; i++) {
          char text[96];
          std::snprintf(text, sizeof(text), "Row %d of frame %d: 12:%02d:%02d, %d items", i, f, f % 60, i, f * 40 + i);
          c.drawText(ink, font, {40.0f, 30.0f + 20.0f * static_cast<float>(i)}, text);
        }
      });
    }
  });

  stage("paragraph", "system fonts indexed, a mixed-script paragraph with fallback and emoji, 120 frames", [&] {
    auto collection = FontCollection::Create(b.fonts.get());
    collection->addSystemFonts();
    std::printf("  (%zu system families indexed)\n", collection->getFamilyNames().size());
    b.report("paragraph: after indexing the system fonts alone", true);
    ParagraphStyle ps;
    ps.text_style.font_families = {"Segoe UI"};
    ps.text_style.font_size = 18.0f;
    std::string text;
    for (int p = 0; p < 12; p++) {
      text += "English text with \xD7\xA2\xD7\x91\xD7\xA8\xD7\x99\xD7\xAA and \xD8\xA7\xD9\x84\xD8\xB9\xD8\xB1\xD8\xA8\xD9\x8A\xD8\xA9, then "
              "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E\xE3\x81\xAE\xE6\x96\x87\xE7\xAB\xA0\xE3\x81\xA8\xE4\xB8\xAD\xE6\x96\x87\xE5\xAD\x97\xE7\xAC\xA6 mixed with emoji "
              "\xF0\x9F\x98\x80\xF0\x9F\x91\x8D\xF0\x9F\x8E\x89\xF0\x9F\x9A\x80\xE2\x9D\xA4 and \xE0\xA4\xB9\xE0\xA4\xBF\xE0\xA4\xA8\xE0\xA5\x8D\xE0\xA4\xA6\xE0\xA5\x80, "
              "\xE0\xB8\xA0\xE0\xB8\xB2\xE0\xB8\xA9\xE0\xB8\xB2\xE0\xB9\x84\xE0\xB8\x97\xE0\xB8\xA2. ";
    }
    ParagraphBuilder builder(collection, ps);
    builder.addText(text);
    auto paragraph = builder.build();
    paragraph->layout(static_cast<float>(b.W) - 80.0f);
    for (int f = 0; f < 120; f++) {
      b.frame([&](Canvas& c) {
        c.clearColor(RG_WHITE);
        c.drawParagraph(*paragraph, {40.0f, 40.0f - static_cast<float>(f % 30)});
      });
    }
  });

  stage("blur", "12 blurred layers whose size changes every frame, 240 frames", [&] {
    for (int f = 0; f < 240; f++) {
      b.frame([&](Canvas& c) {
        c.clearColor(RG_WHITE);
        for (int i = 0; i < 12; i++) {
          const float w = 200.0f + static_cast<float>((f * 7 + i * 53) % 400);
          const float h = 150.0f + static_cast<float>((f * 5 + i * 31) % 300);
          const float x = 30.0f + 150.0f * static_cast<float>(i % 6), y = 30.0f + 480.0f * static_cast<float>(i / 6);
          LayerRec rec;
          rec.bounds = Rect::MakeXYWH(x, y, w, h);
          rec.image_filter = ImageFilter::Blur(6.0f, 6.0f);
          c.saveLayer(rec);
          Paint p;
          p.color = ColorF(0.2f, 0.4f + 0.04f * static_cast<float>(i), 0.9f);
          c.drawRoundedRect(p, RRect {Rect::MakeXYWH(x + 20, y + 20, w - 40, h - 40), Rounding(24)});
          c.restore();
        }
      });
    }
  });

  stage("bigimages", "24 images of 2048x2048 created and drawn over 24 frames, then dropped", [&] {
    std::vector<regfx::Arc<Image>> big;
    for (int f = 0; f < 60; f++) {
      if (f < 24) {
        std::vector<uint8_t> px(2048u * 2048u * 4u, static_cast<uint8_t>(40 + f * 8));
        big.push_back(Image::MakeRaster(ImageInfo::Make(2048, 2048, ColorType::RGBA8888), std::move(px)));
      }
      b.frame([&](Canvas& c) {
        c.clearColor(RG_BLACK);
        for (size_t i = 0; i < big.size(); i++) {
          c.drawImageRect(big[i], Rect::MakeXYWH(20.0f + 75.0f * static_cast<float>(i), 20, 70, 70), SamplingOptions::Linear(), nullptr);
        }
      });
    }
    b.report("bigimages: while the 24 images are alive", false);
  });

  stage("svg", "Ghostscript tiger, fixed, then zooming and rotating (120 frames each)", [&] {
    svgscene::Scene scene;
    const std::string file = (std::filesystem::path(assets) / "Ghostscript_Tiger.svg").string();
    if (!svgscene::load(file, scene)) {
      std::printf("  (%s not found)\n", file.c_str());
      return;
    }
    struct Item {
      Path path;
      Matrix2D m;
      Paint fill, stroke;
      bool has_fill = false, has_stroke = false;
    };
    std::vector<Item> items;
    for (const svgscene::Shape& sh : scene.shapes) {
      Item it;
      size_t pi = 0;
      for (uint8_t v : sh.verbs) {
        switch (v) {
          case svgscene::MOVE: it.path.moveTo(sh.pts[pi], sh.pts[pi + 1]); pi += 2; break;
          case svgscene::LINE: it.path.lineTo(sh.pts[pi], sh.pts[pi + 1]); pi += 2; break;
          case svgscene::CUBIC:
            it.path.cubicTo(sh.pts[pi], sh.pts[pi + 1], sh.pts[pi + 2], sh.pts[pi + 3], sh.pts[pi + 4], sh.pts[pi + 5]);
            pi += 6;
            break;
          default: it.path.close(); break;
        }
      }
      if (sh.even_odd) {
        it.path.setFillRule(FillRule::EvenOdd);
      }
      it.m = Matrix2D(sh.m[0], sh.m[1], sh.m[2], sh.m[3], sh.m[4], sh.m[5]);
      it.has_fill = sh.has_fill;
      it.has_stroke = sh.has_stroke;
      it.fill.color = ColorF(sh.fill[0], sh.fill[1], sh.fill[2], sh.fill[3]);
      it.stroke.color = ColorF(sh.stroke[0], sh.stroke[1], sh.stroke[2], sh.stroke[3]);
      it.stroke.style = PaintStyle::Stroke;
      it.stroke.stroke.width = sh.stroke_width;
      items.push_back(std::move(it));
    }
    for (int mode : {0, 2}) {
      for (int f = 0; f < 120; f++) {
        b.frame([&](Canvas& c) {
          c.clearColor(RG_WHITE);
          float v[6];
          svgscene::viewMatrix(scene, mode, f, static_cast<float>(b.W), static_cast<float>(b.H), v);
          c.concat(Matrix2D(v[0], v[1], v[2], v[3], v[4], v[5]));
          for (const Item& it : items) {
            c.save();
            c.concat(it.m);
            if (it.has_fill) {
              c.drawPath(it.fill, it.path);
            }
            if (it.has_stroke) {
              c.drawPath(it.stroke, it.path);
            }
            c.restore();
          }
        });
      }
      if (mode == 0) {
        b.report("svg: fixed view", false);
      }
    }
  });

  // The cheap end: what a desktop environment draws all day in a process of its own.
  const uint32_t full_w = b.W, full_h = b.H;
  stage("statusbar", "a 1920x32 panel: workspaces, a title, a clock that ticks every 60 frames (600 frames)", [&] {
    b.resize(1920, 32);
    const Font font(painter.face, 13.0f);
    const Font bold(painter.face, 14.0f);
    auto draw = [&](Canvas& c, int f) {
      c.clearColor(ColorF(0.09f, 0.09f, 0.11f, 1.0f));
      Paint p;
      for (int i = 0; i < 8; i++) {
        p.color = i == (f / 240) % 8 ? ColorF(0.30f, 0.52f, 0.95f, 1.0f) : ColorF(0.18f, 0.18f, 0.22f, 1.0f);
        c.drawRoundedRect(p, RRect {Rect::MakeXYWH(8.0f + 30.0f * static_cast<float>(i), 5, 24, 22), Rounding(6)});
        char n[4];
        std::snprintf(n, sizeof(n), "%d", i + 1);
        Paint ink;
        ink.color = RG_WHITE;
        c.drawText(ink, font, {16.0f + 30.0f * static_cast<float>(i), 21}, n);
      }
      Paint ink;
      ink.color = ColorF(0.9f, 0.9f, 0.92f, 1.0f);
      c.drawText(ink, bold, {820, 21}, "regfx â mem_bench.cpp");
      char clock[64];
      const int s = f / 60;
      std::snprintf(clock, sizeof(clock), "Fri 13 Nov  12:%02d:%02d", (s / 60) % 60, s % 60);
      c.drawText(ink, font, {1750, 21}, clock);
      p.color = ColorF(0.25f, 0.8f, 0.4f, 1.0f);
      c.drawRoundedRect(p, RRect {Rect::MakeXYWH(1690, 11, 26, 11), Rounding(3)});
      c.drawText(ink, font, {1650, 21}, "87%");
      p.color = ColorF(0.9f, 0.9f, 0.92f, 1.0f);
      c.drawCircle(p, {1630, 16}, 4.0f);
    };
    b.steady("statusbar", 120, 480, draw);
  });

  stage("decoration", "an 816x648 window frame: shadow, rounded border, title bar, title, three buttons (600 frames)", [&] {
    b.resize(816 + 64, 648 + 64);
    const Font font(painter.face, 13.0f);
    auto draw = [&](Canvas& c, int f) {
      c.clearColor(ColorF(0, 0, 0, 0));
      const Rect frame_rect = Rect::MakeXYWH(32, 24, 816, 648);
      BoxShadow sh;
      sh.offset = {0, 8};
      sh.blur_radius = 24.0f;
      sh.color = ColorF(0, 0, 0, 0.45f);
      c.drawBoxShadow(RRect {frame_rect, Rounding(10)}, sh);
      Paint p;
      p.color = ColorF(0.16f, 0.16f, 0.19f, 1.0f);
      c.drawRoundedRect(p, RRect {frame_rect, Rounding(10)});
      p.color = ColorF(0.21f, 0.21f, 0.25f, 1.0f);
      c.save();
      c.clipRoundedRect(RRect {frame_rect, Rounding(10)});
      c.drawRect(p, Rect::MakeXYWH(32, 24, 816, 34));
      c.restore();
      Paint border;
      border.color = ColorF(1, 1, 1, 0.12f);
      border.style = PaintStyle::Stroke;
      border.stroke.width = 1.0f;
      c.drawRoundedRect(border, RRect {frame_rect, Rounding(10)});
      Paint ink;
      ink.color = ColorF(0.92f, 0.92f, 0.94f, 1.0f);
      c.drawText(ink, font, {380, 46}, "Terminal â ~/Projects/regfx");
      const int hover = (f / 90) % 4; // the pointer passes over the buttons
      const Color colors[3] = {ColorF(0.96f, 0.36f, 0.34f, 1.0f), ColorF(0.98f, 0.74f, 0.25f, 1.0f), ColorF(0.33f, 0.80f, 0.36f, 1.0f)};
      for (int i = 0; i < 3; i++) {
        p.color = colors[i];
        if (hover == i) {
          p.color.a = 0.7f;
        }
        c.drawCircle(p, {52.0f + 20.0f * static_cast<float>(i), 41}, 6.0f);
      }
    };
    b.steady("decoration", 120, 480, draw);
  });
  b.resize(full_w, full_h);

  b.gpu.backend->getGraphicsQueue()->waitIdle();
  return 0;
}
