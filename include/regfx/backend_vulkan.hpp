#pragma once

#if defined(REGFX_GPU_VULKAN)

#include <regfx/backend.hpp>
#include <vulkan/vulkan.h>
#include <memory>

namespace regfx {

/// The memory an allocator gave a texture or a buffer. regfx keeps it for the life of the
/// resource and hands it back to the allocator as it is; it reads nothing but `memory`.
struct REGFX_API VKAllocation {
  /// The allocator's own name for the allocation (a VmaAllocation, a node of a free list).
  void* handle = nullptr;
  /// The memory object the resource is bound to. Has to be set: null means "no allocation".
  VkDeviceMemory memory = VK_NULL_HANDLE;
  /// Where in `memory` the resource is bound. For the allocator: regfx does not use it.
  VkDeviceSize offset = 0;
};

/// Where the memory of textures and buffers comes from, for an application that has an
/// allocator of its own. Without one (VkInitInfo::device_allocator) every texture and buffer
/// gets a VkDeviceMemory to itself.
///
/// An allocator may hand out parts of memory objects it shares between resources: regfx
/// never touches the memory object itself, everything goes through the allocation. The
/// allocator made the VkDevice it is given to, or was given it, so no device is passed here.
///
/// With the Vulkan Memory Allocator every function is one or two calls:
///
///     auto allocateBufferMemory(VkBuffer buffer, const VkMemoryRequirements&, uint32_t memory_type,
///                               VKAllocation* out) -> VkResult override {
///       VmaAllocationCreateInfo create = {};
///       create.memoryTypeBits = 1u << memory_type;
///       VmaAllocation allocation = nullptr;
///       VmaAllocationInfo info = {};
///       VkResult result = vmaAllocateMemoryForBuffer(vma, buffer, &create, &allocation, &info);
///       if (result != VK_SUCCESS) return result;
///       result = vmaBindBufferMemory(vma, allocation, buffer);
///       if (result != VK_SUCCESS) {
///         vmaFreeMemory(vma, allocation);
///         return result;
///       }
///       *out = {allocation, info.deviceMemory, info.offset};
///       return VK_SUCCESS;
///     }
///     void freeMemory(const VKAllocation& a) override { vmaFreeMemory(vma, VmaAllocation(a.handle)); }
///     auto mapMemory(const VKAllocation& a, void** data) -> VkResult override {
///       return vmaMapMemory(vma, VmaAllocation(a.handle), data);
///     }
///     void unmapMemory(const VKAllocation& a) override { vmaUnmapMemory(vma, VmaAllocation(a.handle)); }
///     auto flushMemory(const VKAllocation& a, VkDeviceSize offset, VkDeviceSize size) -> VkResult override {
///       return vmaFlushAllocation(vma, VmaAllocation(a.handle), offset, size);
///     }
///
/// The functions are called from whatever thread makes, writes or lets go of a resource, and
/// may be called at the same time. freeMemory may be called until the last resource of the
/// device is gone, which is when the allocator is destroyed - before that the VkDevice has
/// to stay.
class REGFX_API VKAllocator {
public:
  virtual ~VKAllocator() = default;

  /// Allocates memory for `buffer` and binds the buffer to it.
  ///
  /// `requirements`: what vkGetBufferMemoryRequirements said of the buffer. `memory_type`:
  /// the memory type regfx chose for it, one of `requirements.memoryTypeBits`; the memory
  /// has to be of exactly this type (whether it is host visible and coherent follows from
  /// it). VK_ERROR_OUT_OF_DEVICE_MEMORY makes regfx ask again with another type, if the
  /// buffer can live in one. `allocation` is left alone on failure.
  virtual auto allocateBufferMemory(
      VkBuffer buffer,
      const VkMemoryRequirements& requirements,
      uint32_t memory_type,
      VKAllocation* allocation) -> VkResult = 0;

  /// The same for an image.
  virtual auto allocateImageMemory(
      VkImage image,
      const VkMemoryRequirements& requirements,
      uint32_t memory_type,
      VKAllocation* allocation) -> VkResult = 0;

  /// Gives back what allocate*Memory returned. The resource bound to it is destroyed, and
  /// the allocation is not mapped (regfx unmaps what it mapped).
  virtual void freeMemory(const VKAllocation& allocation) = 0;

  /// The host's view of a buffer in host visible memory: `data` is where the first byte of
  /// the buffer is. regfx maps a host visible buffer once, when it is made, and keeps it
  /// mapped until it goes, so many allocations of one memory object are mapped at a time:
  /// an allocator that shares memory objects maps each of them once and counts.
  virtual auto mapMemory(const VKAllocation& allocation, void** data) -> VkResult = 0;

  /// Ends what mapMemory began.
  virtual void unmapMemory(const VKAllocation& allocation) = 0;

  /// Makes `size` bytes at `offset` of a mapped buffer (not of its memory object) that the
  /// host wrote visible to the device. Only called for memory that is not host coherent;
  /// the range is the allocator's to widen to VkPhysicalDeviceLimits::nonCoherentAtomSize.
  virtual auto flushMemory(const VKAllocation& allocation, VkDeviceSize offset, VkDeviceSize size) -> VkResult = 0;
};

struct REGFX_API VkInitInfo {
  PFN_vkGetInstanceProcAddr proc = nullptr; // Required
  VkInstance instance = VK_NULL_HANDLE; // Required
  VkPhysicalDevice physical_device = VK_NULL_HANDLE; // Required
  VkDevice device = VK_NULL_HANDLE; // Required
  uint32_t graphics_queue_family_index = 0; // Required
  /// Required. If its family also supports compute, the queue is the compute queue as well;
  /// if not (some phones have no queue that does both), Device::getComputeQueue is null and
  /// compute programs cannot be made. Nothing regfx draws itself needs compute.
  VkQueue graphics_queue = VK_NULL_HANDLE;
  VkPipelineCache pipeline_cache = VK_NULL_HANDLE; // Optional
  ErrorCallback error_callback = {}; // Optional
  const VkAllocationCallbacks* host_allocator = nullptr; // Optional
  /// Optional: where the memory of textures and buffers comes from (see VKAllocator).
  std::unique_ptr<VKAllocator> device_allocator = nullptr;
  bool enable_dynamic_rendering = false;
  /// The device was created with VkPhysicalDeviceFeatures::dualSrcBlend enabled. regfx cannot
  /// ask a device which features it was made with, so it has to be told; without it the
  /// coverage-sensitive blend modes take two offscreen layers instead of one pass
  /// (DeviceFeatures::dual_source_blending).
  bool enable_dual_source_blending = false;
  /// The device was created with VkPhysicalDeviceFeatures::independentBlend enabled: a pass
  /// may have a second color attachment with a blend state of its own
  /// (DeviceFeatures::second_color_attachment).
  bool enable_independent_blend = false;
  /// The instance was created with VK_EXT_debug_utils enabled. Textures, buffers, samplers,
  /// programs and pipelines are then given the labels of their descriptions, which the
  /// validation layers and capture tools show instead of bare handles.
  bool enable_debug_names = false;
};

class VKDevicePrivate;

class REGFX_API VKDevice : public Device {
private:
  VKDevicePrivate* pimpl;

public:
  // NOLINTNEXTLINE(readability-identifier-naming)
  static auto Create(VkInitInfo&& options) -> VKDevice*;

  ~VKDevice() override;

  auto getBackendType() -> BackendType final;

  auto getDeviceName() -> std::string final;

  auto getMemoryInfo() -> MemoryInfo final;

  auto getFeatures() -> DeviceFeatures final;

  auto readTexture(const Arc<Texture>& texture, TextureReadback* out, std::string* error = nullptr) -> bool final;

  auto isLost() -> bool final;

  auto getGraphicsQueue() -> Queue* final;

  auto getComputeQueue() -> Queue* final;

  auto createRenderProgram(RenderProgramDesc desc, ErrorCallback error_callback) -> Arc<Program> final;

  auto createComputeProgram(ComputeProgramDesc desc, ErrorCallback error_callback) -> Arc<Program> final;

  auto createRenderPipeline(RenderPipelineDesc desc) -> Arc<Pipeline> final;

  auto createComputePipeline(ComputePipelineDesc desc) -> Arc<Pipeline> final;

  auto createTexture(TextureDesc desc) -> Arc<Texture> final;

  auto wrapFramebuffer(VkImage image, VkFormat format, Size size) -> Arc<Texture>;

  /// An image the application owns and draws into itself - a frame of its own that regfx is
  /// to draw over - wrapped as a render target. regfx never destroys or presents it; it has to
  /// outlive the work submitted with it. `usage` is what the image was created with: one
  /// without VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT is refused, and one without
  /// VK_IMAGE_USAGE_SAMPLED_BIT must not be drawn with anything that reads what is under it
  /// (a backdrop filter, a blend mode that needs the destination), which samples the image.
  ///
  /// Every command buffer that draws into it brackets that drawing with acquireExternalImage
  /// and releaseExternalImage, which is what tells regfx the layout the application keeps it
  /// in. A wrapped texture is cheap: wrapping one per frame is fine.
  auto wrapExternalImage(VkImage image, VkFormat format, Size size, VkImageUsageFlags usage) -> Arc<Texture>;

  /// An image another API wrote and keeps writing - a DMA-BUF the application imported - wrapped
  /// to be sampled and nothing else. regfx never destroys it; it has to outlive every frame that
  /// draws it. It is moved into the sampled layout once, here, on a command buffer of its own:
  /// its contents are the producer's, written outside the queue, so that is the layout it is
  /// tracked in from then on. Wrap it once and keep the texture, not once per picture.
  /// `opaque`: the alpha channel holds nothing (an XRGB format) and is read as one.
  auto wrapSampledImage(VkImage image, VkFormat format, Size size, bool opaque) -> Arc<Texture>;

  /// Records the hand-over of `texture` (from wrapExternalImage) from the application to
  /// regfx, before anything regfx records into the same command buffer draws into it.
  /// `layout` is the layout the image is in when the command buffer runs; everything submitted
  /// to the queue before it is waited for. UNDEFINED discards the contents.
  auto acquireExternalImage(CommandBuffer* command_buffer, Texture* texture, VkImageLayout layout) -> bool;

  /// Records the hand-back of `texture` to the application, after everything regfx recorded
  /// into it: it is left in `layout`, with regfx's writes visible to whatever is submitted to
  /// the queue after this command buffer. UNDEFINED and PREINITIALIZED are not layouts an
  /// image can be left in.
  auto releaseExternalImage(CommandBuffer* command_buffer, Texture* texture, VkImageLayout layout) -> bool;

  // Record a full copy into a caller-owned external image. The caller synchronizes
  // external access; the destination is discarded and handed back in GENERAL.
  // The source's tracked layout is preserved. Resources must outlive submission.
  auto copyToExternalImage(CommandBuffer* command_buffer, Texture* source, VkImage destination) -> bool;

  /// Records a copy of `source` into a swapchain image the caller acquired, over the part both
  /// have, and leaves the image in VK_IMAGE_LAYOUT_PRESENT_SRC_KHR. What the image held is
  /// discarded. The caller orders the copy after the acquire and the present after the copy;
  /// the source's tracked layout is preserved. For a window composed into a texture of its own
  /// that keeps the previous frame, so that a frame only redraws what changed.
  auto copyToPresentImage(CommandBuffer* command_buffer, Texture* source, VkImage destination, Size destination_size) -> bool;

  auto createSampler(SamplerDesc desc) -> Arc<Sampler> final;

  auto createBuffer(BufferDesc desc) -> Arc<Buffer> final;

  auto createFence() -> Arc<Fence> final;

  auto createCommandBuffer() -> Arc<CommandBuffer> final;

  void waitForAllFences(std::span<Fence*> fences, uint64_t timeout_ns) final;

private:
  explicit VKDevice(VKDevicePrivate* pimpl);
};

} // namespace regfx

#endif
