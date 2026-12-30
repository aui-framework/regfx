// Waiting for the fences of the Direct3D 12 backend: Fence::wait and Queue::waitIdle return
// when the GPU is done with what they wait for, not before and not never -- with several
// threads on one fence, and after a wait that timed out.
//
// The queue is held back with ID3D12CommandQueue::Wait on a fence of the test's own, so what
// "the GPU is not done yet" means does not depend on how fast the machine is.

#include <regfx/backend_d3d12.hpp>

#include <d3d12.h>
#include <wrl/client.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <thread>
#include <vector>

using namespace regfx;
using Microsoft::WRL::ComPtr;

namespace {

using Clock = std::chrono::steady_clock;

auto millisecondsSince(Clock::time_point start) -> double {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

int failures = 0;

void expect(bool condition, const char* what) {
  if (condition) return;
  std::printf("FAILED: %s\n", what);
  failures++;
}

/// A test that hangs is a test that failed: `seconds` for the work between two calls.
class Watchdog {
public:
  explicit Watchdog(int seconds) : thread([this, seconds] {
    int last = beats.load();
    auto since = Clock::now();
    while (!stop.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      const int now = beats.load();
      if (now != last) {
        last = now;
        since = Clock::now();
      } else if (millisecondsSince(since) > seconds * 1000.0) {
        std::printf("FAILED: hang in \"%s\"\n", stage.load());
        std::fflush(stdout);
        std::_Exit(2);
      }
    }
  }) {}

  ~Watchdog() {
    stop = true;
    thread.join();
  }

  void beat(const char* now_in) {
    stage = now_in;
    beats++;
  }

private:
  std::atomic<int> beats{0};
  std::atomic<const char*> stage{"start"};
  std::atomic<bool> stop{false};
  std::thread thread;
};

struct Gpu {
  ComPtr<ID3D12Device> d3d;
  ComPtr<ID3D12CommandQueue> queue;
  std::unique_ptr<DX12Device> device;
  /// The queue runs nothing past hold() until open() of the value hold() returned.
  ComPtr<ID3D12Fence> gate;
  UINT64 gate_value = 0;
  regfx::Arc<CommandBuffer> cmd;

  auto init() -> bool {
    if (FAILED(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d3d)))) return false;
    D3D12_COMMAND_QUEUE_DESC desc = {};
    desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    if (FAILED(d3d->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)))) return false;
    if (FAILED(d3d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate)))) return false;
    device.reset(DX12Device::Create(d3d.Get(), queue.Get()));
    if (!device) return false;
    cmd = device->createCommandBuffer();
    return cmd != nullptr;
  }

  auto hold() -> UINT64 {
    queue->Wait(gate.Get(), ++gate_value);
    return gate_value;
  }

  void open(UINT64 value) { gate->Signal(value); }

  /// An empty list, and `fence` behind it.
  void submit(Fence* fence) {
    cmd->reset();
    cmd->begin();
    cmd->end();
    device->getGraphicsQueue()->submit(cmd.get(), fence);
  }
};

/// `waiters` threads wait for the same fence, `iterations` times over. With `held`, all of them
/// are inside the wait when the fence is signaled; without, it is signaled at any moment of it.
void manyWaiters(Gpu& gpu, Watchdog& watchdog, bool held, int waiters, int iterations) {
  const char* name = held ? "several threads wait for one fence, signaled while they wait"
                          : "several threads wait for one fence, signaled at any moment";
  auto fence = gpu.device->createFence();
  std::atomic<int> generation{0}, done{0}, early{0};
  std::atomic<bool> stop{false};
  std::vector<std::thread> threads;
  for (int t = 0; t < waiters; t++) {
    threads.emplace_back([&, t] {
      std::minstd_rand random(1234 + t);
      int seen = 0;
      for (;;) {
        int now;
        while ((now = generation.load(std::memory_order_acquire)) == seen) {
          if (stop.load()) return;
          std::this_thread::yield();
        }
        seen = now;
        for (volatile int spin = static_cast<int>(random() % 3000); spin > 0; spin = spin - 1) {
        }
        fence->wait(UINT64_MAX);
        if (!fence->isSignaled()) {
          early++;
        }
        done.fetch_add(1, std::memory_order_release);
      }
    });
  }
  for (int i = 0; i < iterations; i++) {
    watchdog.beat(name);
    const UINT64 held_at = held ? gpu.hold() : 0;
    gpu.submit(fence.get());
    done.store(0);
    generation.fetch_add(1, std::memory_order_release);
    if (held) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      gpu.open(held_at);
    }
    while (done.load(std::memory_order_acquire) != waiters) {
      std::this_thread::yield();
    }
    fence->reset();
  }
  stop = true;
  for (std::thread& thread : threads) {
    thread.join();
  }
  expect(early.load() == 0, name);
}

/// A wait with a limit ends at the limit, on a fence that is not signaled.
void timedWait(Gpu& gpu, Watchdog& watchdog) {
  watchdog.beat("a wait with a limit");
  auto fence = gpu.device->createFence();
  const UINT64 held_at = gpu.hold();
  gpu.submit(fence.get());
  const auto start = Clock::now();
  fence->wait(50'000'000);
  const double waited = millisecondsSince(start);
  expect(!fence->isSignaled(), "a held fence is not signaled");
  expect(waited >= 45.0 && waited < 2000.0, "a wait of 50 ms takes 50 ms");
  const auto again = Clock::now();
  fence->wait(0);
  expect(millisecondsSince(again) < 20.0, "a wait of no time does not wait");
  gpu.open(held_at);
  fence->wait(UINT64_MAX);
  expect(fence->isSignaled(), "the fence is signaled once the queue runs");
}

/// A wait that timed out on one fence, then waits of the same thread for what comes later in
/// the queue: the first fence being signaled must not end them.
void waitAfterTimeout(Gpu& gpu, Watchdog& watchdog) {
  watchdog.beat("a wait after one that timed out");
  auto first = gpu.device->createFence();
  auto second = gpu.device->createFence();
  const UINT64 first_held = gpu.hold();
  gpu.submit(first.get());
  first->wait(1'000'000);
  expect(!first->isSignaled(), "the first fence is still held");
  const UINT64 second_held = gpu.hold();
  gpu.submit(second.get());
  std::thread opener([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    gpu.open(first_held);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    gpu.open(second_held);
  });
  const auto start = Clock::now();
  second->wait(UINT64_MAX);
  expect(second->isSignaled(), "a wait without a limit returns with its fence signaled");
  expect(millisecondsSince(start) >= 350.0, "a wait is not ended by another fence of an earlier wait");
  opener.join();

  // The same through Queue::waitIdle.
  watchdog.beat("waitIdle after a wait that timed out");
  auto third = gpu.device->createFence();
  const UINT64 third_held = gpu.hold();
  gpu.submit(third.get());
  third->wait(1'000'000);
  const UINT64 idle_held = gpu.hold();
  std::thread idle_opener([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    gpu.open(third_held);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    gpu.open(idle_held);
  });
  const auto idle_start = Clock::now();
  gpu.device->getGraphicsQueue()->waitIdle();
  expect(millisecondsSince(idle_start) >= 350.0, "waitIdle is not ended by a fence of an earlier wait");
  idle_opener.join();
}

/// Queue::waitIdle on several threads at once.
void manyIdleWaiters(Gpu& gpu, Watchdog& watchdog) {
  const char* name = "several threads in waitIdle";
  for (int i = 0; i < 200; i++) {
    watchdog.beat(name);
    const UINT64 held_at = gpu.hold();
    std::atomic<int> early{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; t++) {
      threads.emplace_back([&] {
        gpu.device->getGraphicsQueue()->waitIdle();
        if (gpu.gate->GetCompletedValue() < held_at) {
          early++;
        }
      });
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    gpu.open(held_at);
    for (std::thread& thread : threads) {
      thread.join();
    }
    expect(early.load() == 0, name);
  }
}

} // namespace

int main() {
  Gpu gpu;
  if (!gpu.init()) {
    std::printf("no Direct3D 12 device\n");
    return 1;
  }
  Watchdog watchdog(10);
  timedWait(gpu, watchdog);
  waitAfterTimeout(gpu, watchdog);
  manyWaiters(gpu, watchdog, true, 4, 200);
  manyWaiters(gpu, watchdog, false, 4, 20000);
  manyIdleWaiters(gpu, watchdog);
  if (failures != 0) {
    std::printf("%d check(s) failed\n", failures);
    return 1;
  }
  std::printf("ok\n");
  return 0;
}
