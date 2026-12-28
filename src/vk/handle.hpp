#pragma once

// What every object of the backend shares: the dispatch table and the device it was made
// for, and what outlives the single objects - the things waiting for the GPU to be done
// with them, the handles that were destroyed, the render passes and framebuffers.

#include "api.hpp"
#include "caches.hpp"
#include "gpu_trace.hpp"

#include <util.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <thread>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace regfx {

constexpr uint32_t RG_MAX_BINDINGS = 32;

using VKDispatch = vk::detail::DispatchLoaderDynamic;

struct VKHandle;

/// The objects a descriptor set may name that were destroyed.
///
/// Vulkan hands a destroyed object's handle to the next one made, so a set kept from an
/// earlier frame is only what the handles it was written with say while none of them was
/// destroyed. Image views, samplers, buffers and set layouts are written down here when they
/// go; a command buffer drops the sets that name one before it looks any set up.
class VKDestroyedLog {
public:
  /// How many objects were written down so far. A command buffer that has seen as many has
  /// nothing to drop: the one thing a draw has to read.
  auto epoch() const -> uint64_t {
    return count.load(std::memory_order_relaxed);
  }

  /// Writes `object` down as destroyed. Call before it is: from here on no set is found by
  /// its handle.
  template <typename OBJECT>
  void note(OBJECT object) {
    if (!object) return;
    std::lock_guard lock(mutex);
    if (handles.size() >= MAX_KEPT) {
      handles.erase(handles.begin(), handles.begin() + MAX_KEPT / 2);
      first += MAX_KEPT / 2;
    }
    handles.push_back(vkHandleBits(object));
    count.store(first + handles.size(), std::memory_order_relaxed);
  }

  /// Appends what was destroyed since `seen` objects were written down to `out` and moves
  /// `seen` on to now. False if the list no longer goes back that far: anything may be gone.
  auto since(uint64_t& seen, std::vector<uint64_t>& out) -> bool {
    std::lock_guard lock(mutex);
    const bool known = seen >= first;
    if (known) {
      out.insert(out.end(), handles.begin() + static_cast<ptrdiff_t>(seen - first), handles.end());
    }
    seen = first + handles.size();
    return known;
  }

private:
  /// The list is cut in half when it gets this long. Whoever has not looked since then drops
  /// every set it keeps.
  static constexpr size_t MAX_KEPT = 4096;

  std::atomic<uint64_t> count {0};
  std::mutex mutex;
  std::vector<uint64_t> handles; // the last ones, as vkHandleBits
  uint64_t first = 0;            // how many were written down before handles[0]
};

/// What is left of an object that was let go: destroyed once the GPU is done with it.
struct VKRetired {
  VkImage image = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkFramebuffer framebuffer = VK_NULL_HANDLE;
  VkBuffer buffer = VK_NULL_HANDLE;
  VkSampler sampler = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
  // Of a command buffer or a fence the application let go of while the batch they were
  // submitted with may still be running: a pool takes its command buffer or its sets with it.
  VkCommandPool command_pool = VK_NULL_HANDLE;
  VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
  VkQueryPool query_pool = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  VKAllocation allocation; // from VKHandle::allocator
  bool mapped = false;     // `allocation` is mapped
};

/// The queue of the device, and the objects that wait for it: textures, buffers, samplers,
/// pipelines and their layouts.
///
/// A texture may be let go while a command buffer that draws with it is still running (a
/// pooled layer that was trimmed, an atlas page, an image the application dropped after
/// drawing it), or has not even been submitted. Waiting for the device there stalled the
/// frame for as long as the GPU was busy, every time a texture went away. Instead what it
/// owned goes through three lists:
/// - `held` while a command buffer that was being recorded when it went may still name it;
/// - `waiting` once every such command buffer is on the queue;
/// - `pending` once a batch with a fence was put on the queue behind them: it is destroyed
///   when that fence has signaled (looked at on every submit and creation).
///
/// The fence is the one of the next command buffer that is submitted - the caller's, or one
/// of the queue's own if the caller gave none - so the queue is given nothing but what the
/// application submits.
class VKRetireQueue {
public:
  explicit VKRetireQueue(VKHandle& handle) : handle(handle) {}

  void setQueue(VkQueue vk_queue) {
    queue = vk_queue;
  }

  /// A command buffer starts recording: what is let go from now on may be named by it. The
  /// number is given back to submit() or endRecording().
  auto beginRecording() -> uint64_t;

  /// The command buffer of `serial` is not going to be submitted (it was reset or destroyed).
  void endRecording(uint64_t& serial);

  /// Puts `cmd` on the queue, with `fence` behind it if there is one. `serial`: what
  /// beginRecording() returned for it, or 0. `fence_owner`: the object `fence` belongs to,
  /// if the queue may watch that fence to learn when the batch has run; it is kept alive
  /// while it does.
  auto submit(VkCommandBuffer cmd, uint64_t& serial, VkFence fence, Arc<Resource> fence_owner = nullptr) -> VkResult;

  /// `fence` is about to be reset by its owner, who found it signaled: what waited for it
  /// is destroyed, and the queue looks at it no more.
  void fenceReset(VkFence fence);

  /// Waits for everything submitted. What waited for that is destroyed.
  void waitIdle();

  /// Destroys what the GPU is done with.
  void collect();

  /// Takes over what an object owned. `wait`: destroy it before returning, whatever the GPU
  /// is doing (nothing recorded may name it then).
  void retire(VKRetired&& object, bool wait = false);

  /// The device goes away: nothing is submitted any more, everything is destroyed now. What
  /// is retired afterwards is destroyed at once.
  void close();

private:
  struct Held {
    VKRetired object;
    uint64_t before = 0; // command buffers with a serial up to this one may name it
  };

  void destroy(std::vector<VKRetired>& objects);
  void destroyAllLocked();
  void flushLocked();
  void collectLocked();
  void releaseHeldLocked();
  auto idleLocked() const -> bool {
    return submits == submits_done && !fenceBusyLocked();
  }
  /// Whether `pending` is behind a fence already: there is one such fence at a time.
  auto fenceBusyLocked() const -> bool {
    return fence_pending || watched != VK_NULL_HANDLE;
  }
  void fenceSignaledLocked();

  VKHandle& handle;
  /// Guards the queue (it takes one caller at a time) and everything below.
  std::mutex mutex;
  VkQueue queue = VK_NULL_HANDLE;
  uint64_t submits = 0;       // batches given to the queue
  uint64_t submits_done = 0;  // of them, known to have run
  uint64_t recordings = 0;    // command buffers that began recording
  std::vector<uint64_t> open; // the serials of those not submitted yet
  std::vector<Held> held;
  std::vector<VKRetired> waiting;
  std::vector<VKRetired> pending;
  VkFence fence = VK_NULL_HANDLE; // the queue's own, for batches the caller gave no fence
  bool fence_pending = false;      // `pending` is behind it
  VkFence watched = VK_NULL_HANDLE; // or the caller's fence `pending` (if any) is behind
  Arc<Resource> watched_owner;
  /// The thread that is letting go of watched_owner under the mutex: if that was the last
  /// reference, the fence retires itself from there (see retire()).
  std::atomic<std::thread::id> dropping_owner {};
  void dropWatchedOwnerLocked() {
    if (!watched_owner) return;
    dropping_owner.store(std::this_thread::get_id(), std::memory_order_relaxed);
    watched_owner = nullptr;
    dropping_owner.store(std::thread::id {}, std::memory_order_relaxed);
  }
  uint64_t fence_submits = 0;       // the batches that have run when that fence signals
};

struct VKHandle {
  VKDispatch vk;
  const VkAllocationCallbacks* vk_allocator = nullptr;
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice physical_device = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  bool dynamic_rendering_supported = false;
  bool dual_source_blending = false;
  bool independent_blend = false; // VkInitInfo::enable_independent_blend
  /// The queue the device was given can run compute work. A queue that draws need not (some
  /// phones have none that does both): then there are no compute programs, pipelines or
  /// passes, and no barrier names the compute stage, which such a queue does not have.
  bool compute_supported = false;
  /// The shader stages that sample textures on this queue: the fragment stage, and the
  /// compute stage if the queue has one.
  VkPipelineStageFlags sampling_stages = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
  /// Where the memory of textures and buffers comes from: VkInitInfo::device_allocator, or
  /// the built-in one. It goes with the handle, after the last object made with it.
  std::unique_ptr<VKAllocator> allocator;
  /// False once the VKDevice is gone: what is destroyed after it is destroyed at once, and
  /// nothing is made any more.
  std::atomic<bool> alive {true};

  VKDestroyedLog destroyed;
  VKRetireQueue retired {*this};

  /// Destroys `object` with `fn`, a vkDestroy* of the dispatch table. Null is nothing to destroy.
  template <typename FN, typename OBJECT>
  void destroy(FN VKDispatch::* fn, OBJECT object) const {
    if (object) {
      (vk.*fn)(device, object, vk_allocator);
    }
  }

  /// What a texture is sampled with when no sampler is bound for it. One for the device: a
  /// sampler per texture was thousands of identical objects, and devices only allow a few
  /// thousand samplers at all (maxSamplerAllocationCount).
  VkSampler default_sampler = VK_NULL_HANDLE;

  /// VkInitInfo::error_callback: where a call that failed is told to the application.
  ErrorCallback error_callback = {};

  /// Tells the application what went wrong: through `cb` if the call was given one, else
  /// through the callback the device was made with.
  void report(std::string_view message, ErrorCallback cb = {}) const {
    const ErrorCallback& to = cb.proc ? cb : error_callback;
    if (to.proc) {
      to.proc(to.context, message);
    }
  }

  /// The device was lost (VK_ERROR_DEVICE_LOST): nothing submitted runs any more and no
  /// fence will signal. See Device::isLost for what the backend does from then on.
  std::atomic<bool> lost {false};

  /// Looks at what a call returned: the first one that says the device is lost makes it so,
  /// and is told to the application.
  auto noteResult(VkResult result, std::string_view call) -> VkResult {
    if (result == VK_ERROR_DEVICE_LOST && !lost.exchange(true)) {
      report(regfx::format("The Vulkan device was lost (reported by {}). Nothing is drawn until it is made anew.", call));
    }
    return result;
  }

  /// Whether `result` is a success. A failure of `call` is reported (see report).
  auto check(VkResult result, std::string_view call, ErrorCallback cb = {}) -> bool {
    if (result == VK_SUCCESS) return true;
    // (The loss of the device is told once, not by every call that fails because of it.)
    const bool was_lost = lost;
    noteResult(result, call);
    if (!was_lost && result != VK_ERROR_DEVICE_LOST && (cb.proc || error_callback.proc)) {
      report(regfx::format("Call {} failed: {}", call, static_cast<int>(result)), cb);
    }
    return false;
  }

  /// What the device can do with each PixelFormat, by its number: asked once, when the
  /// device is made, instead of every time a mip chain is generated.
  enum : uint8_t {
    FORMAT_BLIT = 1 << 0,          // an image of it can be blit from and into
    FORMAT_FILTER_LINEAR = 1 << 1, // and sampled, or blit, with linear filtering
    FORMAT_RENDER_TARGET = 1 << 2, // an image of it can be an attachment of a pass
    FORMAT_SAMPLED = 1 << 3,       // an image of it can be read by a shader
  };
  std::array<uint8_t, static_cast<size_t>(PixelFormat::R32G32B32A32Float) + 1> format_caps {};

  /// VkInitInfo::enable_debug_names: objects are given the labels of their descriptions, for
  /// the validation layers and capture tools to show.
  bool debug_names = false;

  template <typename OBJECT>
  void setName(VkObjectType type, OBJECT object, std::string_view label) const {
    if (!debug_names || !vk.vkSetDebugUtilsObjectNameEXT || label.empty() || !object) return;
    const std::string name(label);
    VkDebugUtilsObjectNameInfoEXT info = {};
    info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT;
    info.objectType = type;
    info.objectHandle = vkHandleBits(object);
    info.pObjectName = name.c_str();
    vk.vkSetDebugUtilsObjectNameEXT(device, &info);
  }

  // --- Render passes and framebuffers of a device without dynamic rendering -----------------
  //
  // Found by what they are made of and kept for the life of the device; a framebuffer goes
  // with the texture whose view it is made of (see getVKRenderPass and its neighbours).
  // Textures may be let go on any thread, so the two maps have a lock of their own.
  std::mutex cache_mutex;
  std::unordered_map<RenderPassKey, VkRenderPass, RenderPassKeyHash> render_passes;
  std::unordered_map<FramebufferKey, VkFramebuffer, FramebufferKeyHash> framebuffers;

#if defined(REGFX_ENABLE_GPU_TRACE)
  /// GPU time by pass (see VKGpuTrace): off unless REGFX_GPU_TRACE asks for it.
  VKGpuTrace gpu_trace;
#endif
};

inline void VKRetireQueue::destroy(std::vector<VKRetired>& objects) {
  for (VKRetired& r : objects) {
    handle.destroy(&VKDispatch::vkDestroyFramebuffer, r.framebuffer);
    handle.destroy(&VKDispatch::vkDestroyImageView, r.view);
    handle.destroy(&VKDispatch::vkDestroyImage, r.image);
    handle.destroy(&VKDispatch::vkDestroyBuffer, r.buffer);
    handle.destroy(&VKDispatch::vkDestroySampler, r.sampler);
    handle.destroy(&VKDispatch::vkDestroyPipeline, r.pipeline);
    handle.destroy(&VKDispatch::vkDestroyPipelineLayout, r.pipeline_layout);
    handle.destroy(&VKDispatch::vkDestroyDescriptorPool, r.descriptor_pool);
    handle.destroy(&VKDispatch::vkDestroyQueryPool, r.query_pool);
    handle.destroy(&VKDispatch::vkDestroyCommandPool, r.command_pool);
    handle.destroy(&VKDispatch::vkDestroyFence, r.fence);
    if (r.allocation.memory && handle.allocator) {
      if (r.mapped) {
        handle.allocator->unmapMemory(r.allocation);
      }
      handle.allocator->freeMemory(r.allocation);
    }
  }
  objects.clear();
}

/// Everything submitted has run: what was waiting for that goes now. (Locked.)
inline void VKRetireQueue::destroyAllLocked() {
  destroy(pending);
  destroy(waiting);
  if (fence_pending) {
    if (!handle.lost) {
      handle.vk.vkResetFences(handle.device, 1, &fence);
    }
    fence_pending = false;
  }
  watched = VK_NULL_HANDLE;
  dropWatchedOwnerLocked();
  submits_done = submits;
}

/// Everything that waits for the queue, now: waits for it. (Locked.)
inline void VKRetireQueue::flushLocked() {
  if (waiting.empty() && pending.empty() && !fenceBusyLocked()) return;
  if (!handle.lost) {
    handle.noteResult(queue ? handle.vk.vkQueueWaitIdle(queue) : handle.vk.vkDeviceWaitIdle(handle.device), "vkQueueWaitIdle");
  }
  destroyAllLocked();
}

/// The fence `pending` is behind has signaled: it goes. (Locked.)
inline void VKRetireQueue::fenceSignaledLocked() {
  destroy(pending);
  if (fence_pending) {
    handle.vk.vkResetFences(handle.device, 1, &fence);
    fence_pending = false;
  }
  watched = VK_NULL_HANDLE;
  dropWatchedOwnerLocked();
  submits_done = std::max(submits_done, fence_submits);
}

/// Destroys what the GPU is done with. What it is not done with gets its fence at the next
/// submit. (Locked.)
inline void VKRetireQueue::collectLocked() {
  if (handle.lost) {
    // Nothing runs on a lost device, and no fence of it signals.
    destroyAllLocked();
    return;
  }
  const VkFence busy = fence_pending ? fence : watched;
  if (busy != VK_NULL_HANDLE && handle.noteResult(handle.vk.vkGetFenceStatus(handle.device, busy), "vkGetFenceStatus") == VK_SUCCESS) {
    fenceSignaledLocked();
  }
  if (!waiting.empty() && idleLocked()) {
    destroy(waiting); // nothing of ours is on the queue
  }
}

/// What was held for command buffers that are all on the queue by now (or never will be)
/// waits for the queue from here on. (Locked.)
inline void VKRetireQueue::releaseHeldLocked() {
  if (held.empty()) return;
  const uint64_t oldest_open = open.empty() ? UINT64_MAX : *std::min_element(open.begin(), open.end());
  size_t kept = 0;
  for (Held& item : held) {
    if (item.before < oldest_open) {
      waiting.push_back(std::move(item.object));
    } else {
      held[kept++] = std::move(item);
    }
  }
  held.resize(kept);
}

inline auto VKRetireQueue::beginRecording() -> uint64_t {
  std::lock_guard lock(mutex);
  open.push_back(++recordings);
  return recordings;
}

inline void VKRetireQueue::endRecording(uint64_t& serial) {
  if (serial == 0) return;
  std::lock_guard lock(mutex);
  std::erase(open, serial);
  serial = 0;
  releaseHeldLocked();
  collectLocked();
}

inline auto VKRetireQueue::submit(VkCommandBuffer cmd, uint64_t& serial, VkFence vk_fence, Arc<Resource> fence_owner) -> VkResult {
  VkSubmitInfo submit_info = {};
  submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit_info.commandBufferCount = 1;
  submit_info.pCommandBuffers = &cmd;
  std::lock_guard lock(mutex);
  collectLocked();

  // Something waits, or will once this batch is on the queue, and is behind no fence: if the
  // caller brought none, the batch gets the queue's own.
  bool own_fence = false;
  if (vk_fence == VK_NULL_HANDLE && !handle.lost && !fenceBusyLocked() && (!waiting.empty() || !held.empty())) {
    if (fence == VK_NULL_HANDLE) {
      VkFenceCreateInfo info = {};
      info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
      if (handle.vk.vkCreateFence(handle.device, &info, handle.vk_allocator, &fence) != VK_SUCCESS) {
        fence = VK_NULL_HANDLE;
      }
    }
    own_fence = fence != VK_NULL_HANDLE;
  }

  // (A lost device is given nothing more: the batch is dropped.)
  const VkResult result = handle.lost
      ? VK_ERROR_DEVICE_LOST
      : handle.noteResult(handle.vk.vkQueueSubmit(queue, 1, &submit_info, own_fence ? fence : vk_fence), "vkQueueSubmit");
  if (result == VK_SUCCESS) {
    submits++;
  }
  // Submitted or not, it is not going to be again: nothing is held for it any longer.
  if (serial != 0) {
    std::erase(open, serial);
    serial = 0;
    releaseHeldLocked();
  }
  if (result != VK_SUCCESS) return result;

  // What waits is behind this batch, so the fence of this batch is its fence. A caller's
  // fence is watched even when nothing waits: once it has signaled the queue is known to be
  // idle, and what is let go after the last frame of an application that stops drawing is
  // destroyed at once instead of waiting for a submit that may never come.
  if (own_fence) {
    fence_pending = true;
    fence_submits = submits;
    pending.swap(waiting);
  } else if (vk_fence != VK_NULL_HANDLE && fence_owner && !fenceBusyLocked()) {
    watched = vk_fence;
    watched_owner = std::move(fence_owner);
    fence_submits = submits;
    pending.swap(waiting);
  }
  return result;
}

inline void VKRetireQueue::fenceReset(VkFence vk_fence) {
  std::lock_guard lock(mutex);
  if (watched == vk_fence && vk_fence != VK_NULL_HANDLE) {
    fenceSignaledLocked();
  }
}

inline void VKRetireQueue::waitIdle() {
  std::lock_guard lock(mutex);
  if (!handle.lost) {
    handle.noteResult(handle.vk.vkQueueWaitIdle(queue), "vkQueueWaitIdle");
  }
  destroyAllLocked();
}

inline void VKRetireQueue::collect() {
  std::lock_guard lock(mutex);
  collectLocked();
}

inline void VKRetireQueue::retire(VKRetired&& object, bool wait) {
  if (dropping_owner.load(std::memory_order_relaxed) == std::this_thread::get_id()) {
    // The watched fence, let go of by the queue itself (the mutex is ours already): it has
    // signaled or the queue is idle, so nothing waits for it.
    std::vector<VKRetired> now;
    now.push_back(std::move(object));
    destroy(now);
    return;
  }
  std::lock_guard lock(mutex);
  if (wait || !handle.alive) {
    waiting.push_back(std::move(object));
    flushLocked();
  } else if (!open.empty()) {
    held.push_back({std::move(object), recordings});
  } else {
    waiting.push_back(std::move(object));
    collectLocked();
  }
}

inline void VKRetireQueue::close() {
  std::lock_guard lock(mutex);
  open.clear();
  releaseHeldLocked();
  flushLocked();
  handle.alive = false;
  handle.destroy(&VKDispatch::vkDestroyFence, std::exchange(fence, VK_NULL_HANDLE));
}

} // namespace regfx
