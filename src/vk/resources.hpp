#pragma once

// The objects a VKDevice hands out, and how the render passes and framebuffers of devices
// without dynamic rendering are made.

#include "convert.hpp"
#include "handle.hpp"

#include <util.hpp>
#include <vec.hpp>

#include <array>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace regfx {

/// Makes the render pass that `key` describes: one color attachment, a second if the key has
/// a format for it and, if the key has a stencil format, a stencil one, in that order.
inline auto createVKRenderPass(const VKHandle& handle, const RenderPassKey& key, VkRenderPass* render_pass) -> VkResult {
  std::array<VkAttachmentDescription, 3> attachments = {};
  attachments[0].format = key.color_format;
  attachments[0].samples = VK_SAMPLE_COUNT_1_BIT;
  attachments[0].loadOp = key.color_load_op;
  attachments[0].storeOp = key.color_store_op;
  attachments[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  attachments[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  attachments[0].initialLayout = key.color_initial_layout;
  attachments[0].finalLayout = key.color_final_layout;

  std::array<VkAttachmentReference, 2> color_attachment_refs = {};
  color_attachment_refs[0].attachment = 0;
  color_attachment_refs[0].layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  uint32_t attachment_count = 1;

  const bool has_color1_attachment = key.color1_format != VK_FORMAT_UNDEFINED;
  if (has_color1_attachment) {
    VkAttachmentDescription& color1 = attachments[attachment_count];
    color1.format = key.color1_format;
    color1.samples = VK_SAMPLE_COUNT_1_BIT;
    color1.loadOp = key.color1_load_op;
    color1.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color1.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color1.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    color1.initialLayout = key.color1_layout;
    color1.finalLayout = key.color1_layout;
    color_attachment_refs[1].attachment = attachment_count;
    color_attachment_refs[1].layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    attachment_count++;
  }

  VkAttachmentReference stencil_attachment_ref = {};
  bool has_stencil_attachment = key.stencil_format != VK_FORMAT_UNDEFINED;
  if (has_stencil_attachment) {
    VkAttachmentDescription& stencil = attachments[attachment_count];
    stencil.format = key.stencil_format;
    stencil.samples = VK_SAMPLE_COUNT_1_BIT;
    stencil.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    stencil.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    stencil.stencilLoadOp = key.stencil_load_op;
    stencil.stencilStoreOp = key.stencil_store_op;
    stencil.initialLayout = key.stencil_initial_layout;
    stencil.finalLayout = key.stencil_final_layout;
    stencil_attachment_ref.attachment = attachment_count;
    stencil_attachment_ref.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    attachment_count++;
  }

  VkSubpassDescription subpass = {};
  subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
  subpass.colorAttachmentCount = has_color1_attachment ? 2 : 1;
  subpass.pColorAttachments = color_attachment_refs.data();
  if (has_stencil_attachment) {
    subpass.pDepthStencilAttachment = &stencil_attachment_ref;
  }

  VkSubpassDependency dependency = {};
  dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
  dependency.dstSubpass = 0;
  dependency.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  dependency.srcAccessMask = 0;
  dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  if (has_stencil_attachment) {
    dependency.srcStageMask |= VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    dependency.dstStageMask |= VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    dependency.dstAccessMask |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
  }

  VkRenderPassCreateInfo render_pass_info = {};
  render_pass_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
  render_pass_info.attachmentCount = attachment_count;
  render_pass_info.pAttachments = attachments.data();
  render_pass_info.subpassCount = 1;
  render_pass_info.pSubpasses = &subpass;
  render_pass_info.dependencyCount = 1;
  render_pass_info.pDependencies = &dependency;

  return handle.vk.vkCreateRenderPass(handle.device, &render_pass_info, handle.vk_allocator, render_pass);
}

/// The render pass for `key`, made the first time it is asked for. Null if it could not be
/// made, or if the device is gone.
inline auto getVKRenderPass(VKHandle& handle, const RenderPassKey& key) -> VkRenderPass {
  VkResult err = VK_SUCCESS;
  {
    std::lock_guard lock(handle.cache_mutex);
    if (!handle.alive) return VK_NULL_HANDLE;
    auto it = handle.render_passes.find(key);
    if (it != handle.render_passes.end()) return it->second;

    VkRenderPass render_pass = VK_NULL_HANDLE;
    err = createVKRenderPass(handle, key, &render_pass);
    if (err == VK_SUCCESS) {
      handle.render_passes.emplace(key, render_pass);
      return render_pass;
    }
  }
  handle.check(err, "vkCreateRenderPass");
  return VK_NULL_HANDLE;
}

/// The framebuffer for `key`, made the first time it is asked for. Null if it could not be
/// made, or if the device is gone.
inline auto getVKFramebuffer(VKHandle& handle, const FramebufferKey& key) -> VkFramebuffer {
  VkResult err = VK_SUCCESS;
  {
    std::lock_guard lock(handle.cache_mutex);
    if (!handle.alive) return VK_NULL_HANDLE;
    auto it = handle.framebuffers.find(key);
    if (it != handle.framebuffers.end()) return it->second;

    // In the order of createVKRenderPass.
    std::array<VkImageView, 3> attachments = {key.color_view};
    uint32_t attachment_count = 1;
    if (key.color1_view != VK_NULL_HANDLE) {
      attachments[attachment_count++] = key.color1_view;
    }
    if (key.stencil_view != VK_NULL_HANDLE) {
      attachments[attachment_count++] = key.stencil_view;
    }
    VkFramebufferCreateInfo framebuffer_info = {};
    framebuffer_info.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    framebuffer_info.renderPass = key.render_pass;
    framebuffer_info.attachmentCount = attachment_count;
    framebuffer_info.pAttachments = attachments.data();
    framebuffer_info.width = key.width;
    framebuffer_info.height = key.height;
    framebuffer_info.layers = 1;

    VkFramebuffer framebuffer = VK_NULL_HANDLE;
    err = handle.vk.vkCreateFramebuffer(handle.device, &framebuffer_info, handle.vk_allocator, &framebuffer);
    if (err == VK_SUCCESS) {
      handle.framebuffers.emplace(key, framebuffer);
      return framebuffer;
    }
  }
  handle.check(err, "vkCreateFramebuffer");
  return VK_NULL_HANDLE;
}

/// Forgets the framebuffers made of `image_view` and gives them to the caller, who destroys
/// them when the GPU is done with the view.
inline void takeVKFramebuffersOfView(VKHandle& handle, VkImageView image_view, std::vector<VkFramebuffer>& out) {
  std::lock_guard lock(handle.cache_mutex);
  for (auto it = handle.framebuffers.begin(); it != handle.framebuffers.end();) {
    if (it->first.color_view == image_view || it->first.color1_view == image_view || it->first.stencil_view == image_view) {
      out.push_back(it->second);
      it = handle.framebuffers.erase(it);
    } else {
      ++it;
    }
  }
}

/// Destroys every cached render pass and framebuffer. The device is going away: nothing of
/// it is on the queue any more.
inline void destroyVKCaches(VKHandle& handle) {
  std::lock_guard lock(handle.cache_mutex);
  for (auto& pair : handle.framebuffers) {
    handle.destroy(&VKDispatch::vkDestroyFramebuffer, pair.second);
  }
  handle.framebuffers.clear();
  for (auto& pair : handle.render_passes) {
    handle.destroy(&VKDispatch::vkDestroyRenderPass, pair.second);
  }
  handle.render_passes.clear();
}

class VKTexture : public Texture {
public:
  std::shared_ptr<VKHandle> handle;
  TextureDesc desc;
  VkImage image = VK_NULL_HANDLE;
  VKAllocation allocation; // (none for a swapchain image)
  VkImageView view = VK_NULL_HANDLE;
  /// The layout the whole image is in once everything recorded so far has run. It is kept
  /// while commands are recorded, not while they run, which holds because of two rules:
  /// - between passes a texture is in the layout it rests in - to be sampled if it can be,
  ///   else an attachment, a swapchain image to be presented - so a pass may be recorded
  ///   into any command buffer;
  /// - command buffers that use a texture for the first time, or present it, are submitted
  ///   in the order they were recorded.
  VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
  bool is_swapchain_image = false;
  /// The application's image (VKDevice::wrapExternalImage): not destroyed, not presented.
  bool is_external_image = false;
  /// A framebuffer was made of the view (a device without dynamic rendering): only then is
  /// there anything to look for in the cache when the texture goes.
  bool has_framebuffers = false;

  ~VKTexture() override {
    if (!handle) return;
    // From here on no descriptor set is found by this view's handle (VKDestroyedLog); the
    // handle itself is only free for another object once the view is destroyed.
    handle->destroyed.note(view);
    // The view of a swapchain image has to be gone before the application destroys the
    // swapchain, which it may do right after this: that one is waited for.
    const bool wait = is_swapchain_image;
    if (has_framebuffers) {
      std::vector<VkFramebuffer> framebuffers;
      takeVKFramebuffersOfView(*handle, view, framebuffers);
      for (VkFramebuffer framebuffer : framebuffers) {
        VKRetired retired;
        retired.framebuffer = framebuffer;
        handle->retired.retire(std::move(retired), wait);
      }
    }
    VKRetired retired;
    // A swapchain image is not ours, and neither is the application's.
    retired.image = (is_swapchain_image || is_external_image) ? VK_NULL_HANDLE : image;
    retired.view = view;
    retired.allocation = allocation;
    handle->retired.retire(std::move(retired), wait);
  }

  auto getDesc() const -> const TextureDesc& final {
    return desc;
  }

  auto getAspectMask() const -> VkImageAspectFlags {
    return getVKImageAspectMask(desc.pixel_format);
  }

  auto getAttachmentLayout() const -> VkImageLayout {
    return getVKAttachmentLayout(desc.pixel_format);
  }

  /// The barrier that moves `mip_count` levels from `old_layout` to `new_layout`, and the
  /// stages on both sides of it. What has to be done with the levels before and what waits
  /// for them follows from the two layouts alone (getVKSyncScopeForLayout). `discard`: what
  /// the levels hold is thrown away - still only after whatever used them in `old_layout`.
  struct LevelBarrier {
    VkImageMemoryBarrier barrier;
    VkPipelineStageFlags src_stage;
    VkPipelineStageFlags dst_stage;
  };
  auto levelBarrier(VkImageLayout old_layout, VkImageLayout new_layout, uint32_t base_mip, uint32_t mip_count, bool discard = false) const
      -> LevelBarrier {
    const VkImageAspectFlags aspect_mask = getAspectMask();
    const VKSyncScope src = getVKSyncScopeForLayout(old_layout, aspect_mask, handle->sampling_stages);
    const VKSyncScope dst = getVKSyncScopeForLayout(new_layout, aspect_mask, handle->sampling_stages);
    return {
      toVkImageBarrier(
          image, aspect_mask, discard ? VK_IMAGE_LAYOUT_UNDEFINED : old_layout, new_layout, src.access, dst.access, base_mip, mip_count),
      src.stage, dst.stage};
  }

  /// Moves `mip_count` levels from `old_layout` to `new_layout`. The tracked layout is the
  /// whole image's and is not touched.
  void transitionLevels(VkCommandBuffer cmd, VkImageLayout old_layout, VkImageLayout new_layout, uint32_t base_mip, uint32_t mip_count) {
    const LevelBarrier b = levelBarrier(old_layout, new_layout, base_mip, mip_count);
    handle->vk.vkCmdPipelineBarrier(cmd, b.src_stage, b.dst_stage, 0, 0, nullptr, 0, nullptr, 1, &b.barrier);
  }

  /// Two barriers of this image in one call into the driver.
  void transitionLevels(VkCommandBuffer cmd, const LevelBarrier& first, const LevelBarrier& second) {
    const VkImageMemoryBarrier barriers[] = {first.barrier, second.barrier};
    handle->vk.vkCmdPipelineBarrier(
        cmd, first.src_stage | second.src_stage, first.dst_stage | second.dst_stage, 0, 0, nullptr, 0, nullptr, 2, barriers);
  }

  /// Moves the whole image from the layout it is tracked in to `new_layout`. Nothing is done
  /// if it is there already: what is done to an image in one layout - the passes drawn into
  /// an attachment, the copies into an image being written - runs in the order it was
  /// recorded without a barrier in between.
  void transition(VkCommandBuffer cmd, VkImageLayout new_layout) {
    if (layout == new_layout) return;
    transitionLevels(cmd, layout, new_layout, 0, desc.mip_levels);
    layout = new_layout;
  }
};

/// A pipeline goes when the GPU is done with it: a command buffer that is running, or not
/// submitted yet, may draw with it.
inline void retireVKPipeline(VKHandle& handle, VkPipeline pipeline) {
  if (!pipeline) return;
  VKRetired retired;
  retired.pipeline = pipeline;
  handle.retired.retire(std::move(retired));
}

/// So does the layout of a program: a command buffer still being recorded may have bound
/// sets with it.
inline void retireVKPipelineLayout(VKHandle& handle, VkPipelineLayout layout) {
  if (!layout) return;
  VKRetired retired;
  retired.pipeline_layout = layout;
  handle.retired.retire(std::move(retired));
}

class VKSampler : public Sampler {
public:
  std::shared_ptr<VKHandle> handle;
  SamplerDesc desc = {};
  VkSampler sampler = VK_NULL_HANDLE;

  ~VKSampler() override {
    if (!handle) return;
    if (!sampler) return;
    handle->destroyed.note(sampler);
    // Like an image: a command buffer that is running, or not submitted yet, may sample with it.
    VKRetired retired;
    retired.sampler = sampler;
    handle->retired.retire(std::move(retired));
  }

  auto getDesc() const -> const SamplerDesc& final {
    return desc;
  }
};

class VKBuffer : public Buffer {
public:
  std::shared_ptr<VKHandle> handle;
  VkBuffer buffer = VK_NULL_HANDLE;
  VKAllocation allocation;
  size_t size = 0;
  bool host_visible = false;
  bool host_coherent = false;
  /// Where the first byte of a host visible buffer is: it stays mapped for its whole life
  /// (see VKDevice::createBuffer). Null for any other buffer, or if it could not be mapped.
  uint8_t* mapped_data = nullptr;

  ~VKBuffer() override {
    if (!handle) return;
    handle->destroyed.note(buffer);
    // Like an image: a command buffer that is running, or not submitted yet, may read it.
    VKRetired retired;
    retired.buffer = buffer;
    retired.allocation = allocation;
    retired.mapped = mapped_data != nullptr;
    handle->retired.retire(std::move(retired));
  }

  void copyHostBuffer(size_t offset, ByteView bytes) final {
    const uint8_t* data = bytes.data();
    const size_t len = bytes.size();
    RG_CHECK(data);
    RG_CHECK(len > 0 && "Buffer upload is empty");
    RG_CHECK(offset + len <= size && "Buffer upload out of bounds");
    RG_CHECK(allocation.memory && "Buffer has no device memory");
    RG_CHECK(host_visible && "Buffer memory is not host visible");
    if (!allocation.memory || !host_visible) return;
    // A range past the end is a write past the mapping: refused in release builds too.
    if (!data || len == 0 || offset > size || len > size - offset) return;

    // (A buffer that could not stay mapped is mapped for the copy.)
    VKAllocator& allocator = *handle->allocator;
    void* mapped = mapped_data;
    if (!mapped && (allocator.mapMemory(allocation, &mapped) != VK_SUCCESS || !mapped)) return;

    std::memcpy(static_cast<uint8_t*>(mapped) + offset, data, len);
    if (!host_coherent) {
      allocator.flushMemory(allocation, offset, len);
    }

    if (!mapped_data) {
      allocator.unmapMemory(allocation);
    }
  }

  /// Direct writes are only offered for coherent memory: nobody flushes after them.
  auto getMappedData() -> uint8_t* final { return host_coherent ? mapped_data : nullptr; }
};

class VKRenderProgram : public Program {
public:
  std::shared_ptr<VKHandle> handle;
  VkShaderModule vertex_module = VK_NULL_HANDLE;
  VkShaderModule fragment_module = VK_NULL_HANDLE;
  std::string vertex_entrypoint;
  std::string fragment_entrypoint;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
  StaticVector<VkVertexInputBindingDescription, 2> bindings = {};
  dynamic::Vector<VkVertexInputAttributeDescription> attributes;
  /// The bindings of the layout that are textures and uniform buffers, a bit each.
  uint32_t texture_bindings = 0;
  uint32_t uniform_bindings = 0;
  /// Uniform buffers are dynamic descriptors: a set says which buffer and how much of it,
  /// the offset is given when the set is bound. Draws that differ only in where their
  /// uniforms were written - most draws of a canvas - share one set. These are the uniform
  /// bindings in the order Vulkan wants their offsets, ascending.
  std::array<uint8_t, RG_MAX_BINDINGS> dynamic_uniform_bindings {};
  uint32_t dynamic_uniform_count = 0;
  VkDescriptorType uniform_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
  /// RenderProgramDesc::label, kept for the pipelines made of the program if objects are
  /// named at all (VKHandle::debug_names).
  std::string label;

  explicit VKRenderProgram()
      : attributes(heapAlloc()) {}
  ~VKRenderProgram() override {
    if (!handle) return;
    handle->destroyed.note(descriptor_set_layout);
    handle->destroy(&VKDispatch::vkDestroyShaderModule, vertex_module);
    handle->destroy(&VKDispatch::vkDestroyShaderModule, fragment_module);
    handle->destroy(&VKDispatch::vkDestroyDescriptorSetLayout, descriptor_set_layout);
    retireVKPipelineLayout(*handle, layout);
  }
};

class VKRenderPipeline : public Pipeline {
public:
  std::shared_ptr<VKHandle> handle;
  Arc<VKRenderProgram> program;
  VkPipeline pipeline = VK_NULL_HANDLE;
  bool stencil_enabled = false;

  ~VKRenderPipeline() override {
    if (!handle) return;
    retireVKPipeline(*handle, pipeline);
  }
};

class VKComputeProgram : public Program {
public:
  std::shared_ptr<VKHandle> handle;
  VkShaderModule module = VK_NULL_HANDLE;
  std::string entrypoint;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
  /// The bindings of the layout that are textures, uniform and storage buffers, a bit each.
  uint32_t texture_bindings = 0;
  uint32_t uniform_bindings = 0;
  uint32_t storage_bindings = 0;

  ~VKComputeProgram() override {
    if (!handle) return;
    handle->destroyed.note(descriptor_set_layout);
    handle->destroy(&VKDispatch::vkDestroyShaderModule, module);
    handle->destroy(&VKDispatch::vkDestroyDescriptorSetLayout, descriptor_set_layout);
    retireVKPipelineLayout(*handle, layout);
  }
};

class VKComputePipeline : public Pipeline {
public:
  std::shared_ptr<VKHandle> handle;
  Arc<VKComputeProgram> program;
  VkPipeline pipeline = VK_NULL_HANDLE;

  ~VKComputePipeline() override {
    if (!handle) return;
    retireVKPipeline(*handle, pipeline);
  }
};

class VKFence : public Fence {
public:
  std::shared_ptr<VKHandle> handle;
  VkFence fence = VK_NULL_HANDLE;
  bool submitted = false;
  /// The batch it was to signal never got to the queue (vkQueueSubmit failed): it counts as
  /// signaled, or whoever waits for it would wait forever.
  bool dropped = false;

  ~VKFence() override {
    if (!handle || !fence) return;
    if (submitted && !handle->lost) {
      // Its batch may still be running: a fence is not destroyed under a queue operation.
      VKRetired object;
      object.fence = fence;
      handle->retired.retire(std::move(object));
      return;
    }
    handle->destroy(&VKDispatch::vkDestroyFence, fence);
  }

  void wait(uint64_t timeout_ns) final {
    if (!fence || !submitted || handle->lost) return;
    handle->noteResult(handle->vk.vkWaitForFences(handle->device, 1, &fence, VK_TRUE, timeout_ns), "vkWaitForFences");
  }

  void reset() final {
    dropped = false;
    if (!fence || !submitted) return;
    if (handle->lost) {
      submitted = false;
      return;
    }
    const VkResult status = handle->noteResult(handle->vk.vkGetFenceStatus(handle->device, fence), "vkGetFenceStatus");
    if (status == VK_NOT_READY) return;
    if (status != VK_SUCCESS) {
      // (The device was just found lost: like above, there is nothing left to reset.)
      submitted = false;
      return;
    }
    // (What the queue kept behind this fence goes now: it will not see it signaled again.)
    handle->retired.fenceReset(fence);
    handle->vk.vkResetFences(handle->device, 1, &fence);
    submitted = false;
  }

  auto isSignaled() -> bool final {
    if (dropped) return true;
    if (!fence || !submitted) return false;
    if (handle->lost) return true;
    const VkResult status = handle->noteResult(handle->vk.vkGetFenceStatus(handle->device, fence), "vkGetFenceStatus");
    return status == VK_SUCCESS || status == VK_ERROR_DEVICE_LOST;
  }

  auto isPending() -> bool final {
    return fence && submitted && !isSignaled();
  }
};

} // namespace regfx
