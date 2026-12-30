#if defined(REGFX_GPU_VULKAN)

#include "command_buffer.hpp"

#include <trace.hpp>

#include <algorithm>
#include <bit>
#include <utility>

#include <util.hpp>

namespace regfx {

namespace {

/// The allocator of a device that was given none: a VkDeviceMemory per resource, bound at
/// its start.
class DefaultVKAllocator final : public VKAllocator {
public:
  /// `handle` owns the allocator (VKHandle::allocator) and has its dispatch table by now.
  explicit DefaultVKAllocator(VKHandle& handle) : handle(handle) {
    VkPhysicalDeviceProperties properties = {};
    handle.vk.vkGetPhysicalDeviceProperties(handle.physical_device, &properties);
    atom = std::max<VkDeviceSize>(properties.limits.nonCoherentAtomSize, 1);
  }

  auto allocateBufferMemory(VkBuffer buffer, const VkMemoryRequirements& requirements, uint32_t memory_type, VKAllocation* allocation)
      -> VkResult final {
    return allocateAndBind(requirements, memory_type, allocation, [&](VkDeviceMemory memory) {
      return handle.vk.vkBindBufferMemory(handle.device, buffer, memory, 0);
    });
  }

  auto allocateImageMemory(VkImage image, const VkMemoryRequirements& requirements, uint32_t memory_type, VKAllocation* allocation)
      -> VkResult final {
    return allocateAndBind(requirements, memory_type, allocation, [&](VkDeviceMemory memory) {
      return handle.vk.vkBindImageMemory(handle.device, image, memory, 0);
    });
  }

  void freeMemory(const VKAllocation& allocation) final {
    handle.vk.vkFreeMemory(handle.device, allocation.memory, handle.vk_allocator);
  }

  auto mapMemory(const VKAllocation& allocation, void** data) -> VkResult final {
    return handle.vk.vkMapMemory(handle.device, allocation.memory, 0, VK_WHOLE_SIZE, 0, data);
  }

  void unmapMemory(const VKAllocation& allocation) final {
    handle.vk.vkUnmapMemory(handle.device, allocation.memory);
  }

  auto flushMemory(const VKAllocation& allocation, VkDeviceSize offset, VkDeviceSize size) -> VkResult final {
    // Only what was written, widened to whole atoms (the memory is whole atoms long, see
    // allocateAndBind, so the range does not reach past it).
    const VkDeviceSize first = offset / atom * atom;
    VkMappedMemoryRange range = {};
    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.memory = allocation.memory;
    range.offset = first;
    range.size = (offset + size + atom - 1) / atom * atom - first;
    return handle.vk.vkFlushMappedMemoryRanges(handle.device, 1, &range);
  }

private:
  /// Allocates the memory and binds the resource to it with `bind`.
  template <typename BIND>
  auto allocateAndBind(const VkMemoryRequirements& requirements, uint32_t memory_type, VKAllocation* allocation, BIND&& bind) -> VkResult {
    VkMemoryAllocateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    info.allocationSize = (requirements.size + atom - 1) / atom * atom;
    info.memoryTypeIndex = memory_type;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkResult result = handle.vk.vkAllocateMemory(handle.device, &info, handle.vk_allocator, &memory);
    if (result != VK_SUCCESS) return result;

    result = bind(memory);
    if (result != VK_SUCCESS) {
      handle.vk.vkFreeMemory(handle.device, memory, handle.vk_allocator);
      return result;
    }
    allocation->memory = memory;
    return VK_SUCCESS;
  }

  VKHandle& handle;
  VkDeviceSize atom = 1; // VkPhysicalDeviceLimits::nonCoherentAtomSize
};

} // namespace

class VKQueue : public Queue {
public:
  std::shared_ptr<VKHandle> handle;

  void submit(CommandBuffer* command_buffer_ptr, Fence* fence_ptr) final {
    auto* command_buffer = DynamicCast<VKCommandBuffer>(command_buffer_ptr);
    RG_CHECK(command_buffer);
    auto* fence = DynamicCast<VKFence>(fence_ptr);
    RG_CHECK(fence || !fence_ptr);
    if (!command_buffer) return;
    if (!command_buffer->begun) {
      // Nothing was recorded: the batch is dropped, and its fence does not wait for it.
      handle->retired.endRecording(command_buffer->record_serial);
      if (fence) {
        fence->dropped = true;
      }
      return;
    }
    const VkResult err = handle->retired.submit(
        command_buffer->cmd_buffer, command_buffer->record_serial, fence ? fence->fence : VK_NULL_HANDLE,
        fence ? fence->shared_from_this() : nullptr);
    // (The fence of a batch a lost device dropped counts as submitted too: it is signaled.)
    if ((handle->check(err, "vkQueueSubmit") || handle->lost) && fence) {
      fence->submitted = true;
    } else if (fence) {
      fence->dropped = true; // (out of memory, say: the batch is not on the queue)
    }
  }

  void waitIdle() final {
    handle->retired.waitIdle();
  }
};

class VKDevicePrivate {
public:
  std::shared_ptr<VKHandle> handle;
  uint32_t graphics_queue_family_index = 0;
  VKQueue graphics_queue;
  VkPipelineCache pipeline_cache = VK_NULL_HANDLE;
  VkPhysicalDeviceMemoryProperties memory_properties = {};
  /// What the physical device says about itself: asked once, it does not change.
  VkPhysicalDeviceProperties device_properties = {};

  ~VKDevicePrivate() {
    if (!handle) return;
    handle->retired.close();
    handle->destroy(&VKDispatch::vkDestroySampler, std::exchange(handle->default_sampler, VK_NULL_HANDLE));
    // (After the views are gone: a framebuffer goes after the views it is made of.)
    destroyVKCaches(*handle);
  }

  /// The memory type of `type_filter` that `usable` accepts with the most `preferred` and the
  /// fewest `discouraged` properties (the first of equals), or UINT32_MAX.
  template <typename USABLE>
  auto pickMemoryType(
      uint32_t type_filter,
      VkMemoryPropertyFlags preferred,
      VkMemoryPropertyFlags discouraged,
      USABLE&& usable) const -> uint32_t {
    uint32_t best_index = UINT32_MAX;
    int32_t best_score = INT32_MIN;

    for (uint32_t i = 0; i < memory_properties.memoryTypeCount; ++i) {
      if ((type_filter & (1u << i)) == 0) continue;

      VkMemoryPropertyFlags flags = memory_properties.memoryTypes[i].propertyFlags;
      if (!usable(i, flags)) continue;

      int32_t score = static_cast<int32_t>(std::popcount(flags & preferred)) * 2;
      score -= static_cast<int32_t>(std::popcount(flags & discouraged));
      if (best_index == UINT32_MAX || score > best_score) {
        best_index = i;
        best_score = score;
      }
    }

    return best_index;
  }

  auto findMemoryType(
      uint32_t type_filter,
      VkMemoryPropertyFlags required,
      VkMemoryPropertyFlags preferred = 0,
      VkMemoryPropertyFlags discouraged = 0) const -> uint32_t {
    return pickMemoryType(type_filter, preferred, discouraged, [&](uint32_t, VkMemoryPropertyFlags flags) {
      return (flags & required) == required;
    });
  }

  auto isDeviceLocalHeap(uint32_t memory_type_index) const -> bool {
    uint32_t heap_index = memory_properties.memoryTypes[memory_type_index].heapIndex;
    return (memory_properties.memoryHeaps[heap_index].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
  }

  /// Host visible memory that is not on the device's own heap.
  auto findSharedHostMemoryType(
      uint32_t type_filter,
      VkMemoryPropertyFlags preferred = 0,
      VkMemoryPropertyFlags discouraged = 0) const -> uint32_t {
    return pickMemoryType(type_filter, preferred, discouraged, [&](uint32_t index, VkMemoryPropertyFlags flags) {
      return (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0 && !isDeviceLocalHeap(index);
    });
  }

  /// The memory type for something only the device reads and writes - a texture, a private
  /// buffer - or UINT32_MAX: on the device's own heap, and not the part of it the host can
  /// map if there is another (on a discrete card that part may be a small window into its
  /// memory, and nothing here is ever mapped). If the device's heap has no type left in
  /// `type_filter`, any type will do.
  auto pickDeviceMemoryType(uint32_t type_filter) const -> uint32_t {
    const uint32_t local = findMemoryType(type_filter, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    if (local != UINT32_MAX) return local;
    return findMemoryType(type_filter, 0, 0, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
  }

  /// The memory type for a buffer stored as `mode`, or UINT32_MAX. A host visible one goes
  /// into memory the host shares with the device, if there is such, and is coherent if it
  /// can be. (Vulkan has no transient buffers: lazily allocated memory is for attachments.)
  auto pickBufferMemoryType(uint32_t type_filter, StorageMode mode) const -> uint32_t {
    if (mode != StorageMode::HostVisible) return pickDeviceMemoryType(type_filter);
    const uint32_t shared = findSharedHostMemoryType(type_filter, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (shared != UINT32_MAX) return shared;
    return findMemoryType(type_filter, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  }

  /// Allocates with `allocate(memory type)`, starting with the type `pick(type bits)` likes
  /// best. A heap that is full is not the end: the types of `type_bits` are tried in the
  /// order `pick` prefers them until one has room (a card out of memory of its own still
  /// has the host's). NO_MEMORY_TYPE if `pick` likes none at all.
  static constexpr VkResult NO_MEMORY_TYPE = VK_RESULT_MAX_ENUM;
  template <typename PICK, typename ALLOCATE>
  auto allocateFromBestType(uint32_t type_bits, PICK&& pick, ALLOCATE&& allocate) const -> VkResult {
    VkResult result = NO_MEMORY_TYPE;
    for (;;) {
      const uint32_t index = pick(type_bits);
      if (index == UINT32_MAX) return result;
      result = allocate(index);
      if (result != VK_ERROR_OUT_OF_DEVICE_MEMORY) return result;
      type_bits &= ~(uint32_t(1) << index);
    }
  }

  /// Whether allocateFromBestType got memory for `what` (a texture, a buffer). A failure is
  /// reported.
  auto checkAllocated(VkResult result, std::string_view call, std::string_view what) const -> bool {
    if (result != NO_MEMORY_TYPE) return handle->check(result, call);
    handle->report(regfx::format("No Vulkan memory type fits the {}", what));
    return false;
  }

  void init(VkInitInfo&& options) {
    handle = std::make_shared<VKHandle>();
    handle->vk.init(options.instance, options.proc, options.device, nullptr);
    handle->vk_allocator = options.host_allocator;
    handle->error_callback = options.error_callback;
    handle->debug_names = options.enable_debug_names;
    handle->instance = options.instance;
    handle->physical_device = options.physical_device;
    handle->device = options.device;
    if (options.device_allocator) {
      handle->allocator = std::move(options.device_allocator);
    } else {
      handle->allocator = std::make_unique<DefaultVKAllocator>(*handle);
    }
    graphics_queue_family_index = options.graphics_queue_family_index;
    graphics_queue.handle = handle;
    handle->retired.setQueue(options.graphics_queue);
    pipeline_cache = options.pipeline_cache;

    handle->vk.vkGetPhysicalDeviceMemoryProperties(handle->physical_device, &memory_properties);
    handle->vk.vkGetPhysicalDeviceProperties(handle->physical_device, &device_properties);

    // Whether the queue computes as well as draws (see VKHandle::compute_supported).
    {
      uint32_t family_count = 0;
      handle->vk.vkGetPhysicalDeviceQueueFamilyProperties(handle->physical_device, &family_count, nullptr);
      std::vector<VkQueueFamilyProperties> families(family_count);
      handle->vk.vkGetPhysicalDeviceQueueFamilyProperties(handle->physical_device, &family_count, families.data());
      if (graphics_queue_family_index < family_count &&
          (families[graphics_queue_family_index].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
        handle->compute_supported = true;
        handle->sampling_stages |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      }
#if defined(REGFX_ENABLE_GPU_TRACE)
      handle->gpu_trace.init(device_properties.limits.timestampPeriod,
                             graphics_queue_family_index < family_count ? families[graphics_queue_family_index].timestampValidBits : 0);
#endif
    }

    // What the device can do with each pixel format (see VKHandle::format_caps).
    for (size_t i = 0; i < handle->format_caps.size(); ++i) {
      const VkFormat format = toVkFormat(static_cast<PixelFormat>(i));
      if (format == VK_FORMAT_UNDEFINED) continue;
      VkFormatProperties properties = {};
      handle->vk.vkGetPhysicalDeviceFormatProperties(handle->physical_device, format, &properties);
      const VkFormatFeatureFlags features = properties.optimalTilingFeatures;
      if ((features & VK_FORMAT_FEATURE_BLIT_SRC_BIT) && (features & VK_FORMAT_FEATURE_BLIT_DST_BIT)) {
        handle->format_caps[i] |= VKHandle::FORMAT_BLIT;
      }
      if (features & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) {
        handle->format_caps[i] |= VKHandle::FORMAT_FILTER_LINEAR;
      }
      const VkFormatFeatureFlags attachment = isVKStencilFormat(static_cast<PixelFormat>(i))
          ? VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT
          : VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
      if (features & attachment) {
        handle->format_caps[i] |= VKHandle::FORMAT_RENDER_TARGET;
      }
      if (features & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) {
        handle->format_caps[i] |= VKHandle::FORMAT_SAMPLED;
      }
    }

    if (options.enable_independent_blend) {
      VkPhysicalDeviceFeatures features = {};
      handle->vk.vkGetPhysicalDeviceFeatures(handle->physical_device, &features);
      handle->independent_blend = features.independentBlend == VK_TRUE;
    }

    if (options.enable_dual_source_blending) {
      // Said to be enabled; believed only if the physical device has it at all.
      VkPhysicalDeviceFeatures features = {};
      handle->vk.vkGetPhysicalDeviceFeatures(handle->physical_device, &features);
      handle->dual_source_blending = features.dualSrcBlend == VK_TRUE;
    }

    if (options.enable_dynamic_rendering) {
      VkPhysicalDeviceDynamicRenderingFeatures dynamic_rendering_features = {};
      dynamic_rendering_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;

      VkPhysicalDeviceFeatures2 features2 = {};
      features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
      features2.pNext = &dynamic_rendering_features;

      handle->vk.vkGetPhysicalDeviceFeatures2(handle->physical_device, &features2);

      if (dynamic_rendering_features.dynamicRendering && handle->vk.vkCmdBeginRendering && handle->vk.vkCmdEndRendering) {
        handle->dynamic_rendering_supported = true;
      }
    }

    const VkSamplerCreateInfo sampler_info = toVkSamplerCreateInfo(SamplerDesc {});
    if (!handle->check(handle->vk.vkCreateSampler(handle->device, &sampler_info, handle->vk_allocator, &handle->default_sampler), "vkCreateSampler")) {
      handle->default_sampler = VK_NULL_HANDLE;
    }
  }
};

auto VKDevice::Create(VkInitInfo&& options) -> VKDevice* {
  if (!options.proc ||
      options.instance == VK_NULL_HANDLE ||
      options.physical_device == VK_NULL_HANDLE ||
      options.device == VK_NULL_HANDLE ||
      options.graphics_queue == VK_NULL_HANDLE) {
    return nullptr;
  }

  auto* pimpl = New<VKDevicePrivate>(heapAlloc());
  if (!pimpl) return nullptr;
  pimpl->init(std::move(options));
  return new VKDevice(pimpl);
}

VKDevice::VKDevice(VKDevicePrivate* pimpl) : pimpl(pimpl) {}
VKDevice::~VKDevice() {
  Delete(heapAlloc(), pimpl);
}

auto VKDevice::getBackendType() -> BackendType {
  return BackendType::Vulkan;
}

auto VKDevice::getDeviceName() -> std::string {
  return pimpl->device_properties.deviceName;
}

auto VKDevice::getMemoryInfo() -> MemoryInfo {
  const VkPhysicalDeviceLimits& limits = pimpl->device_properties.limits;
  MemoryInfo info;
  info.min_uniform_alignment = static_cast<size_t>(limits.minUniformBufferOffsetAlignment);
  info.row_alignment = 1; // rows of an upload are tightly packed
  return info;
}

auto VKDevice::getFeatures() -> DeviceFeatures {
  DeviceFeatures features;
  features.dual_source_blending = pimpl->handle->dual_source_blending;
  features.texture_level_copy = true;
  features.second_color_attachment = pimpl->handle->independent_blend;
  features.texture_readback = true;
  return features;
}

auto VKDevice::isLost() -> bool {
  return pimpl->handle->lost;
}

auto VKDevice::getGraphicsQueue() -> Queue* {
  return &pimpl->graphics_queue;
}

auto VKDevice::getComputeQueue() -> Queue* {
  // (The one queue the device was given, if it computes at all.)
  return pimpl->handle->compute_supported ? &pimpl->graphics_queue : nullptr;
}

static auto createVKShaderModule(VKHandle& handle, ByteView code, VkShaderModule* module) -> VkResult {
  VkShaderModuleCreateInfo create_info = {};
  create_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  create_info.codeSize = code.size();
  create_info.pCode = reinterpret_cast<const uint32_t*>(code.data());
  return handle.vk.vkCreateShaderModule(handle.device, &create_info, handle.vk_allocator, module);
}

/// The descriptor set layout of a program. One without bindings has none: `layout` is left
/// as it is.
static auto createVKSetLayout(VKHandle& handle, std::span<const VkDescriptorSetLayoutBinding> bindings, VkDescriptorSetLayout* layout)
    -> VkResult {
  if (bindings.empty()) return VK_SUCCESS;
  VkDescriptorSetLayoutCreateInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  info.bindingCount = static_cast<uint32_t>(bindings.size());
  info.pBindings = bindings.data();
  return handle.vk.vkCreateDescriptorSetLayout(handle.device, &info, handle.vk_allocator, layout);
}

/// The pipeline layout of a program: its one set, if it has a set at all.
static auto createVKPipelineLayout(VKHandle& handle, const VkDescriptorSetLayout& set_layout, VkPipelineLayout* layout) -> VkResult {
  VkPipelineLayoutCreateInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  if (set_layout != VK_NULL_HANDLE) {
    info.setLayoutCount = 1;
    info.pSetLayouts = &set_layout;
  }
  return handle.vk.vkCreatePipelineLayout(handle.device, &info, handle.vk_allocator, layout);
}

/// Every device takes 8 dynamic uniform buffers in a set. A program with more of them, or
/// with one that cannot be bound at all, gets ordinary ones: the offsets then go into the set.
static auto pickVKUniformType(std::span<const Binding> bindings) -> VkDescriptorType {
  uint32_t uniform_count = 0;
  for (const Binding& binding : bindings) {
    if (binding.type != BindingType::UniformBuffer) continue;
    ++uniform_count;
    if (binding.binding >= RG_MAX_BINDINGS) return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
  }
  return uniform_count > 8 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
}

auto VKDevice::createRenderProgram(RenderProgramDesc desc, ErrorCallback error_callback) -> Arc<Program> {
  VKHandle& handle = *pimpl->handle;
  if (handle.lost) return nullptr;
  if (!isValidShaderCode(desc.vertex_code) || !isValidShaderCode(desc.fragment_code)) {
    handle.report("Invalid Vulkan shader bytecode", error_callback);
    return nullptr;
  }

  auto program = NewResource<VKRenderProgram>();
  if (!program) return nullptr;
  program->handle = pimpl->handle;

  VkResult err = createVKShaderModule(handle, desc.vertex_code, &program->vertex_module);
  if (!handle.check(err, "vkCreateShaderModule(vertex)", error_callback)) {
    return nullptr;
  }

  err = createVKShaderModule(handle, desc.fragment_code, &program->fragment_module);
  if (!handle.check(err, "vkCreateShaderModule(fragment)", error_callback)) {
    return nullptr;
  }

  program->vertex_entrypoint = desc.vertex_entrypoint;
  program->fragment_entrypoint = desc.fragment_entrypoint;

  {
    VkVertexInputBindingDescription binding_desc = {};
    binding_desc.binding = 0;
    binding_desc.stride = desc.layout.geometry_stride;
    binding_desc.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    program->bindings.emplace_back(binding_desc);

    if (desc.layout.instance_stride) {
      binding_desc.binding = 1;
      binding_desc.stride = desc.layout.instance_stride;
      binding_desc.inputRate = VK_VERTEX_INPUT_RATE_INSTANCE;
      program->bindings.emplace_back(binding_desc);
    }
  }

  program->attributes.resize(desc.layout.attributes.size());
  for (uint32_t i = 0; i < desc.layout.attributes.size(); ++i) {
    const auto& src = desc.layout.attributes[i];
    auto& dst = program->attributes[i];

    dst.location = src.location;
    dst.binding = (src.binding == VertexBinding::Instance) ? 1 : 0;
    dst.offset = static_cast<uint32_t>(src.offset);
    dst.format = toVkVertexFormat(src.format);
  }

  program->uniform_type = pickVKUniformType(desc.layout.bindings);
  const bool dynamic_uniforms = program->uniform_type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;

  std::vector<VkDescriptorSetLayoutBinding> descriptor_bindings;
  descriptor_bindings.reserve(desc.layout.bindings.size());
  uint32_t seen_bindings = 0;
  for (const auto& src : desc.layout.bindings) {
    VkDescriptorSetLayoutBinding dst = {};
    dst.binding = src.binding;
    dst.descriptorType = toVkDescriptorType(src.type, program->uniform_type);
    dst.descriptorCount = 1;
    dst.stageFlags = toVkShaderStages(src.visibility);
    descriptor_bindings.emplace_back(dst);

    // One that cannot be bound (the passes keep RG_MAX_BINDINGS of them), or that is there
    // twice, would be drawn with a descriptor nothing ever wrote.
    if (src.binding >= RG_MAX_BINDINGS || (seen_bindings & (uint32_t(1) << src.binding))) {
      handle.report("Invalid Vulkan program layout: a binding is out of range or declared twice", error_callback);
      return nullptr;
    }
    seen_bindings |= uint32_t(1) << src.binding;
    const uint32_t bit = uint32_t(1) << src.binding;
    if (src.type == BindingType::CombinedImageSampler) {
      program->texture_bindings |= bit;
    } else if (src.type == BindingType::UniformBuffer) {
      if (!(program->uniform_bindings & bit) && dynamic_uniforms) {
        program->dynamic_uniform_bindings[program->dynamic_uniform_count++] = static_cast<uint8_t>(src.binding);
      }
      program->uniform_bindings |= bit;
    }
  }
  std::sort(program->dynamic_uniform_bindings.begin(), program->dynamic_uniform_bindings.begin() + program->dynamic_uniform_count);

  // (What was made so far goes with the program if a later step fails.)
  err = createVKSetLayout(handle, descriptor_bindings, &program->descriptor_set_layout);
  if (!handle.check(err, "vkCreateDescriptorSetLayout", error_callback)) {
    return nullptr;
  }

  err = createVKPipelineLayout(handle, program->descriptor_set_layout, &program->layout);
  if (!handle.check(err, "vkCreatePipelineLayout", error_callback)) {
    return nullptr;
  }

  // (Kept whether or not objects are named: the GPU trace reports draws by it.)
  program->label = desc.label;
  if (handle.debug_names) {
    handle.setName(VK_OBJECT_TYPE_SHADER_MODULE, program->vertex_module, desc.label);
    handle.setName(VK_OBJECT_TYPE_SHADER_MODULE, program->fragment_module, desc.label);
    handle.setName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT, program->descriptor_set_layout, desc.label);
    handle.setName(VK_OBJECT_TYPE_PIPELINE_LAYOUT, program->layout, desc.label);
  }
  return program;
}

auto VKDevice::createComputeProgram(ComputeProgramDesc desc, ErrorCallback error_callback) -> Arc<Program> {
  VKHandle& handle = *pimpl->handle;
  if (handle.lost) return nullptr;
  if (!handle.compute_supported) {
    handle.report("The queue of the Vulkan device does not support compute", error_callback);
    return nullptr;
  }
  if (!isValidShaderCode(desc.compute_code)) {
    handle.report("Invalid Vulkan compute shader bytecode", error_callback);
    return nullptr;
  }

  auto program = NewResource<VKComputeProgram>();
  if (!program) return nullptr;
  program->handle = pimpl->handle;

  VkResult err = createVKShaderModule(handle, desc.compute_code, &program->module);
  if (!handle.check(err, "vkCreateShaderModule(compute)", error_callback)) {
    return nullptr;
  }
  program->entrypoint = desc.compute_entrypoint;

  std::vector<VkDescriptorSetLayoutBinding> descriptor_bindings;
  descriptor_bindings.reserve(desc.layout.bindings.size());
  uint32_t seen_bindings = 0;
  for (const auto& src : desc.layout.bindings) {
    VkDescriptorSetLayoutBinding dst = {};
    dst.binding = src.binding;
    dst.descriptorType = toVkDescriptorType(src.type, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    dst.descriptorCount = 1;
    dst.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    descriptor_bindings.emplace_back(dst);

    if (src.binding >= RG_MAX_BINDINGS || (seen_bindings & (uint32_t(1) << src.binding))) {
      handle.report("Invalid Vulkan program layout: a binding is out of range or declared twice", error_callback);
      return nullptr;
    }
    seen_bindings |= uint32_t(1) << src.binding;
    const uint32_t bit = uint32_t(1) << src.binding;
    switch (src.type) {
      case BindingType::CombinedImageSampler:
        program->texture_bindings |= bit;
        break;
      case BindingType::UniformBuffer:
        program->uniform_bindings |= bit;
        break;
      case BindingType::StorageBuffer:
        program->storage_bindings |= bit;
        break;
    }
  }

  err = createVKSetLayout(handle, descriptor_bindings, &program->descriptor_set_layout);
  if (!handle.check(err, "vkCreateDescriptorSetLayout", error_callback)) {
    return nullptr;
  }

  err = createVKPipelineLayout(handle, program->descriptor_set_layout, &program->layout);
  if (!handle.check(err, "vkCreatePipelineLayout", error_callback)) {
    return nullptr;
  }
  handle.setName(VK_OBJECT_TYPE_SHADER_MODULE, program->module, desc.label);
  return program;
}

/// The render pass a pipeline for these attachment formats is made with, on a device without
/// dynamic rendering. A pass is begun with one that differs only in what it loads, which
/// pipelines do not care about.
static auto toPipelineRenderPassKey(VkFormat color_format, VkFormat color1_format, VkFormat stencil_format) -> RenderPassKey {
  RenderPassKey key = {};
  key.color_format = color_format;
  key.color_load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  key.color_store_op = VK_ATTACHMENT_STORE_OP_STORE;
  key.color_initial_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  key.color_final_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  if (color1_format != VK_FORMAT_UNDEFINED) {
    key.color1_format = color1_format;
    key.color1_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  }
  if (stencil_format != VK_FORMAT_UNDEFINED) {
    key.stencil_format = stencil_format;
    key.stencil_load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    key.stencil_store_op = VK_ATTACHMENT_STORE_OP_STORE;
    key.stencil_initial_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    key.stencil_final_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
  }
  return key;
}

auto VKDevice::createRenderPipeline(RenderPipelineDesc desc) -> Arc<Pipeline> {
  if (pimpl->handle->lost) return nullptr;
  RG_TRACE_SCOPE("regfx::VKDevice::createRenderPipeline");
  if (desc.color_desc.pixel_format == PixelFormat::Unknown) {
    desc.color_desc.pixel_format = PixelFormat::R8G8B8A8UnormSrgb;
  }
  auto program = DynamicCast<VKRenderProgram>(desc.program);
  if (!program) return nullptr;

  auto pipeline = NewResource<VKRenderPipeline>();
  if (!pipeline) return nullptr;
  pipeline->handle = pimpl->handle;
  pipeline->program = program;

  VKHandle& handle = *pimpl->handle;

  const VkPipelineShaderStageCreateInfo shader_stages[] = {
    toVkShaderStage(VK_SHADER_STAGE_VERTEX_BIT, program->vertex_module, program->vertex_entrypoint.c_str()),
    toVkShaderStage(VK_SHADER_STAGE_FRAGMENT_BIT, program->fragment_module, program->fragment_entrypoint.c_str()),
  };

  VkPipelineVertexInputStateCreateInfo vertex_input = {};
  vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
  vertex_input.vertexBindingDescriptionCount = static_cast<uint32_t>(program->bindings.size());
  vertex_input.pVertexBindingDescriptions = program->bindings.data();
  vertex_input.vertexAttributeDescriptionCount = static_cast<uint32_t>(program->attributes.size());
  vertex_input.pVertexAttributeDescriptions = program->attributes.data();

  const VkPipelineInputAssemblyStateCreateInfo input_assembly = toVkInputAssemblyState(desc.primitive_mode);
  const VkPipelineViewportStateCreateInfo viewport = makeVkViewportState();
  const VkPipelineRasterizationStateCreateInfo rasterization = makeVkRasterizationState();
  const VkPipelineMultisampleStateCreateInfo multisample = makeVkMultisampleState();
  const VkPipelineDepthStencilStateCreateInfo depth_stencil = toVkDepthStencilState(desc.stencil_desc);

  const bool second_target = desc.color_desc1.pixel_format != PixelFormat::Unknown;
  const VkPipelineColorBlendAttachmentState color_blend_attachments[2] = {
    toVkColorBlendAttachment(desc.color_desc),
    toVkColorBlendAttachment(desc.color_desc1),
  };
  VkPipelineColorBlendStateCreateInfo color_blend = {};
  color_blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
  color_blend.logicOpEnable = VK_FALSE;
  color_blend.attachmentCount = second_target ? 2 : 1;
  color_blend.pAttachments = color_blend_attachments;

  const VkDynamicState dynamic_states[] = {
    VK_DYNAMIC_STATE_VIEWPORT,
    VK_DYNAMIC_STATE_SCISSOR,
    VK_DYNAMIC_STATE_STENCIL_REFERENCE};
  VkPipelineDynamicStateCreateInfo dynamic_state = {};
  dynamic_state.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
  dynamic_state.dynamicStateCount = static_cast<uint32_t>(std::size(dynamic_states));
  dynamic_state.pDynamicStates = dynamic_states;

  VkGraphicsPipelineCreateInfo create_info = {};
  create_info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
  create_info.stageCount = static_cast<uint32_t>(std::size(shader_stages));
  create_info.pStages = shader_stages;
  create_info.pVertexInputState = &vertex_input;
  create_info.pInputAssemblyState = &input_assembly;
  create_info.pViewportState = &viewport;
  create_info.pRasterizationState = &rasterization;
  create_info.pMultisampleState = &multisample;
  create_info.pDepthStencilState = &depth_stencil;
  create_info.pColorBlendState = &color_blend;
  create_info.pDynamicState = &dynamic_state;
  create_info.layout = program->layout;

  // What the pipeline draws into: told to it directly, or through a render pass.
  const VkFormat color_formats[2] = {
    toVkFormat(desc.color_desc.pixel_format),
    second_target ? toVkFormat(desc.color_desc1.pixel_format) : VK_FORMAT_UNDEFINED,
  };
  const VkFormat stencil_format =
      isVKStencilFormat(desc.stencil_desc.pixel_format) ? toVkFormat(desc.stencil_desc.pixel_format) : VK_FORMAT_UNDEFINED;
  VkPipelineRenderingCreateInfo rendering_create_info = {};
  if (handle.dynamic_rendering_supported) {
    rendering_create_info.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rendering_create_info.colorAttachmentCount = second_target ? 2 : 1;
    rendering_create_info.pColorAttachmentFormats = color_formats;
    rendering_create_info.stencilAttachmentFormat = stencil_format;
    create_info.pNext = &rendering_create_info;
  } else {
    create_info.renderPass = getVKRenderPass(handle, toPipelineRenderPassKey(color_formats[0], color_formats[1], stencil_format));
    if (create_info.renderPass == VK_NULL_HANDLE) return nullptr;
  }
  pipeline->stencil_enabled = depth_stencil.stencilTestEnable == VK_TRUE;

  VkResult err = handle.vk.vkCreateGraphicsPipelines(handle.device, pimpl->pipeline_cache, 1, &create_info, handle.vk_allocator, &pipeline->pipeline);
  if (!handle.check(err, "vkCreateGraphicsPipelines")) {
    return nullptr;
  }

  handle.setName(VK_OBJECT_TYPE_PIPELINE, pipeline->pipeline, program->label);
  return pipeline;
}

auto VKDevice::createComputePipeline(ComputePipelineDesc desc) -> Arc<Pipeline> {
  if (pimpl->handle->lost) return nullptr;
  auto program = DynamicCast<VKComputeProgram>(desc.program);
  if (!program) return nullptr;
  VKHandle& handle = *pimpl->handle;
  auto pipeline = NewResource<VKComputePipeline>();
  if (!pipeline) return nullptr;
  pipeline->handle = pimpl->handle;
  pipeline->program = program;

  VkComputePipelineCreateInfo create_info = {};
  create_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  create_info.layout = program->layout;
  create_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  create_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  create_info.stage.module = program->module;
  create_info.stage.pName = program->entrypoint.c_str();
  VkResult err = handle.vk.vkCreateComputePipelines(handle.device, pimpl->pipeline_cache, 1, &create_info, handle.vk_allocator, &pipeline->pipeline);
  if (!handle.check(err, "vkCreateComputePipelines")) {
    return nullptr;
  }
  return pipeline;
}

auto VKDevice::createTexture(TextureDesc desc) -> Arc<Texture> {
  if (pimpl->handle->lost) return nullptr;
  RG_TRACE_SCOPE("regfx::VKDevice::createTexture");
  VKHandle& handle = *pimpl->handle;

  uint32_t width = desc.size.width;
  uint32_t height = desc.size.height;
  VkFormat format = toVkFormat(desc.pixel_format);
  if (width == 0 || height == 0 || desc.mip_levels == 0 || format == VK_FORMAT_UNDEFINED || !handle.default_sampler) {
    return nullptr;
  }
  if ((desc.usage & RG_TEXTURE_USAGE_RENDER_TARGET) &&
      !(handle.format_caps[static_cast<size_t>(desc.pixel_format)] & VKHandle::FORMAT_RENDER_TARGET)) {
    handle.report("The Vulkan device cannot draw into a texture of this pixel format");
    return nullptr;
  }
  if ((desc.usage & RG_TEXTURE_USAGE_SHADER_READ) &&
      !(handle.format_caps[static_cast<size_t>(desc.pixel_format)] & VKHandle::FORMAT_SAMPLED)) {
    handle.report("The Vulkan device cannot sample a texture of this pixel format");
    return nullptr;
  }
  // (0: the limits were not read, as with a dispatch table that has no such call.)
  if (const uint32_t most = pimpl->device_properties.limits.maxImageDimension2D; most != 0 && (width > most || height > most)) {
    handle.report("The texture is larger than the Vulkan device takes");
    return nullptr;
  }
  // No more levels than the size has: the rest would be an invalid image.
  desc.mip_levels = std::min(desc.mip_levels, calculateMipLevels(width, height));
  // The memory of textures that went away while the GPU was still drawing with them.
  handle.retired.collect();
  const VkImageCreateInfo image_info = toVkImageCreateInfo(desc);

  // What is made below goes with the texture if a later step fails.
  auto texture = NewResource<VKTexture>();
  if (!texture) return nullptr;
  texture->handle = pimpl->handle;
  texture->desc = desc;

  if (!handle.check(handle.vk.vkCreateImage(handle.device, &image_info, handle.vk_allocator, &texture->image), "vkCreateImage")) {
    return nullptr;
  }

  VkMemoryRequirements mem_requirements;
  handle.vk.vkGetImageMemoryRequirements(handle.device, texture->image, &mem_requirements);

  const VkResult allocated = pimpl->allocateFromBestType(
      mem_requirements.memoryTypeBits,
      [&](uint32_t type_bits) { return pimpl->pickDeviceMemoryType(type_bits); },
      [&](uint32_t memory_type) {
        return handle.allocator->allocateImageMemory(texture->image, mem_requirements, memory_type, &texture->allocation);
      });
  if (!pimpl->checkAllocated(allocated, "VKAllocator::allocateImageMemory", "texture")) {
    return nullptr;
  }

  const VkImageViewCreateInfo view_info =
      toVkImageViewCreateInfo(texture->image, format, getVKImageAspectMask(desc.pixel_format), image_info.mipLevels);
  if (!handle.check(handle.vk.vkCreateImageView(handle.device, &view_info, handle.vk_allocator, &texture->view), "vkCreateImageView")) {
    return nullptr;
  }

  handle.setName(VK_OBJECT_TYPE_IMAGE, texture->image, desc.label);
  handle.setName(VK_OBJECT_TYPE_IMAGE_VIEW, texture->view, desc.label);
  return texture;
}

auto VKDevice::wrapFramebuffer(VkImage image, VkFormat format, Size size) -> Arc<Texture> {
  if (pimpl->handle->lost) return nullptr;
  if (image == VK_NULL_HANDLE || format == VK_FORMAT_UNDEFINED || size.width == 0 || size.height == 0) return nullptr;

  VKHandle& handle = *pimpl->handle;
  PixelFormat pixel_format = fromVkFormat(format);
  if (pixel_format == PixelFormat::Unknown) return nullptr;

  const VkImageViewCreateInfo view_info = toVkImageViewCreateInfo(image, format, getVKImageAspectMask(pixel_format), 1);

  VkImageView image_view = VK_NULL_HANDLE;
  if (!handle.check(handle.vk.vkCreateImageView(handle.device, &view_info, handle.vk_allocator, &image_view), "vkCreateImageView")) {
    return nullptr;
  }

  auto texture = NewResource<VKTexture>();
  if (!texture) {
    handle.destroy(&VKDispatch::vkDestroyImageView, image_view);
    return nullptr;
  }

  texture->handle = pimpl->handle;
  texture->desc.size = size;
  texture->desc.pixel_format = pixel_format;
  texture->desc.mip_levels = 1;
  texture->desc.usage = RG_TEXTURE_USAGE_RENDER_TARGET;
  texture->image = image;
  texture->view = image_view;
  texture->layout = VK_IMAGE_LAYOUT_UNDEFINED;
  texture->is_swapchain_image = true;

  return texture;
}

auto VKDevice::wrapExternalImage(VkImage image, VkFormat format, Size size, VkImageUsageFlags usage) -> Arc<Texture> {
  if ((usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) == 0) return nullptr;
  Arc<Texture> wrapped = wrapFramebuffer(image, format, size);
  auto* texture = DynamicCast<VKTexture>(wrapped.get());
  if (!texture) return nullptr;
  texture->is_swapchain_image = false;
  texture->is_external_image = true;
  return wrapped;
}

auto VKDevice::wrapSampledImage(VkImage image, VkFormat format, Size size, bool opaque) -> Arc<Texture> {
  if (pimpl->handle->lost) return nullptr;
  if (image == VK_NULL_HANDLE || size.width == 0 || size.height == 0) return nullptr;
  VKHandle& handle = *pimpl->handle;
  const PixelFormat pixel_format = fromVkFormat(format);
  if (pixel_format == PixelFormat::Unknown) return nullptr;

  VkImageViewCreateInfo view_info = toVkImageViewCreateInfo(image, format, getVKImageAspectMask(pixel_format), 1);
  if (opaque) view_info.components.a = VK_COMPONENT_SWIZZLE_ONE;
  auto texture = NewResource<VKTexture>();
  if (!texture) return nullptr;
  texture->handle = pimpl->handle;
  if (!handle.check(handle.vk.vkCreateImageView(handle.device, &view_info, handle.vk_allocator, &texture->view), "vkCreateImageView")) {
    return nullptr;
  }
  texture->desc.size = size;
  texture->desc.pixel_format = pixel_format;
  texture->desc.mip_levels = 1;
  texture->desc.usage = RG_TEXTURE_USAGE_SHADER_READ;
  texture->image = image;
  texture->layout = VK_IMAGE_LAYOUT_UNDEFINED;
  texture->is_external_image = true;

  Arc<CommandBuffer> command_buffer = createCommandBuffer();
  auto* cmd = DynamicCast<VKCommandBuffer>(command_buffer.get());
  if (!cmd) return nullptr;
  // A command buffer is made in the initial state: recorded into without a begin and submitted
  // without an end, it took RADV down inside vkQueueSubmit on the first image wrapped.
  cmd->begin();
  if (!cmd->begun) return nullptr;
  texture->transition(cmd->cmd_buffer, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  cmd->end();
  pimpl->graphics_queue.submit(command_buffer.get(), nullptr);
  return texture;
}

auto VKDevice::acquireExternalImage(CommandBuffer* command_buffer, Texture* texture_ptr, VkImageLayout layout) -> bool {
  auto* cmd = DynamicCast<VKCommandBuffer>(command_buffer);
  auto* texture = DynamicCast<VKTexture>(texture_ptr);
  if (!cmd || !texture || !texture->is_external_image) return false;
  if (cmd->handle != pimpl->handle || texture->handle != pimpl->handle) return false;

  // What the application did to the image is not known beyond its layout, so everything
  // before on the queue is waited for and every write it made is made visible: the cost of
  // one barrier, against a scope guessed from the layout that would miss a compute or
  // transfer write.
  const VkImageLayout attachment = texture->getAttachmentLayout();
  const VKSyncScope dst = getVKSyncScopeForLayout(attachment, texture->getAspectMask(), pimpl->handle->sampling_stages);
  const VkImageMemoryBarrier barrier = toVkImageBarrier(
      texture->image, texture->getAspectMask(), layout, attachment,
      layout == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : VK_ACCESS_MEMORY_WRITE_BIT, dst.access, 0, 1);
  pimpl->handle->vk.vkCmdPipelineBarrier(cmd->cmd_buffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, dst.stage,
                                         0, 0, nullptr, 0, nullptr, 1, &barrier);
  texture->layout = attachment;
  return true;
}

auto VKDevice::releaseExternalImage(CommandBuffer* command_buffer, Texture* texture_ptr, VkImageLayout layout) -> bool {
  auto* cmd = DynamicCast<VKCommandBuffer>(command_buffer);
  auto* texture = DynamicCast<VKTexture>(texture_ptr);
  if (!cmd || !texture || !texture->is_external_image) return false;
  if (cmd->handle != pimpl->handle || texture->handle != pimpl->handle) return false;
  if (layout == VK_IMAGE_LAYOUT_UNDEFINED || layout == VK_IMAGE_LAYOUT_PREINITIALIZED) return false;

  // Whatever regfx did last - drawn into it, sampled it - is finished before anything after
  // this command buffer touches the image, and its writes are visible to all of it.
  const VKSyncScope src = getVKSyncScopeForLayout(texture->layout, texture->getAspectMask(), pimpl->handle->sampling_stages);
  const VkImageMemoryBarrier barrier = toVkImageBarrier(
      texture->image, texture->getAspectMask(), texture->layout, layout, src.access,
      VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, 0, 1);
  pimpl->handle->vk.vkCmdPipelineBarrier(cmd->cmd_buffer, src.stage, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                         0, 0, nullptr, 0, nullptr, 1, &barrier);
  texture->layout = layout;
  return true;
}

namespace {

// Level 0 of `texture` over the part of `destination` both have. The destination is not regfx's to
// track: what it held is discarded, and it is handed back in `final_layout` with nothing waiting
// for it -- whoever reads it next is ordered by a semaphore or a later submission.
auto recordCopyToForeignImage(VKHandle& handle, VKCommandBuffer& cmd, VKTexture& texture, VkImage destination,
                              Size destination_size, VkImageLayout final_layout) -> bool {
  auto& vk = handle.vk;
  const VkImageLayout original = texture.layout;
  texture.transition(cmd.cmd_buffer, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

  VkImageMemoryBarrier barrier = toVkImageBarrier(
      destination, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      0, VK_ACCESS_TRANSFER_WRITE_BIT, 0, 1);
  vk.vkCmdPipelineBarrier(cmd.cmd_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          0, 0, nullptr, 0, nullptr, 1, &barrier);

  VkImageCopy copy {};
  copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  copy.dstSubresource = copy.srcSubresource;
  copy.extent = {std::min(texture.desc.size.width, destination_size.width),
                 std::min(texture.desc.size.height, destination_size.height), 1};
  vk.vkCmdCopyImage(cmd.cmd_buffer, texture.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    destination, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

  barrier = toVkImageBarrier(
      destination, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, final_layout,
      VK_ACCESS_TRANSFER_WRITE_BIT, 0, 0, 1);
  vk.vkCmdPipelineBarrier(cmd.cmd_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                          0, 0, nullptr, 0, nullptr, 1, &barrier);

  texture.transition(cmd.cmd_buffer, original);
  return true;
}

} // namespace

auto VKDevice::copyToExternalImage(CommandBuffer* command_buffer, Texture* source, VkImage destination) -> bool {
  auto* cmd = DynamicCast<VKCommandBuffer>(command_buffer);
  auto* texture = DynamicCast<VKTexture>(source);
  if (!cmd || !texture || destination == VK_NULL_HANDLE || texture->layout == VK_IMAGE_LAYOUT_UNDEFINED) return false;
  if (cmd->handle != pimpl->handle || texture->handle != pimpl->handle) return false;
  return recordCopyToForeignImage(*pimpl->handle, *cmd, *texture, destination, texture->desc.size,
                                  VK_IMAGE_LAYOUT_GENERAL);
}

auto VKDevice::copyToPresentImage(CommandBuffer* command_buffer, Texture* source, VkImage destination,
                                  Size destination_size) -> bool {
  auto* cmd = DynamicCast<VKCommandBuffer>(command_buffer);
  auto* texture = DynamicCast<VKTexture>(source);
  if (!cmd || !texture || destination == VK_NULL_HANDLE || texture->layout == VK_IMAGE_LAYOUT_UNDEFINED) return false;
  if (destination_size.width == 0 || destination_size.height == 0) return false;
  if (cmd->handle != pimpl->handle || texture->handle != pimpl->handle) return false;
  return recordCopyToForeignImage(*pimpl->handle, *cmd, *texture, destination, destination_size,
                                  VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
}

auto VKDevice::createSampler(SamplerDesc desc) -> Arc<Sampler> {
  if (pimpl->handle->lost) return nullptr;
  RG_TRACE_SCOPE("regfx::VKDevice::createSampler");
  VKHandle& handle = *pimpl->handle;
  auto sampler = NewResource<VKSampler>();
  if (!sampler) return nullptr;

  sampler->handle = pimpl->handle;
  sampler->desc = std::move(desc);

  const VkSamplerCreateInfo sampler_info = toVkSamplerCreateInfo(sampler->desc);

  VkResult err = handle.vk.vkCreateSampler(handle.device, &sampler_info, handle.vk_allocator, &sampler->sampler);
  if (!handle.check(err, "vkCreateSampler")) {
    return nullptr;
  }
  handle.setName(VK_OBJECT_TYPE_SAMPLER, sampler->sampler, sampler->desc.label);
  return sampler;
}

auto VKDevice::createBuffer(BufferDesc desc) -> Arc<Buffer> {
  if (pimpl->handle->lost) return nullptr;
  RG_TRACE_SCOPE("regfx::VKDevice::createBuffer");
  if (!desc.size) return nullptr;
  if (desc.usage == RG_BUFFER_USAGE_NONE) return nullptr;
  VKHandle& handle = *pimpl->handle;

  auto buffer = NewResource<VKBuffer>();
  if (!buffer) return nullptr;
  buffer->handle = pimpl->handle;
  buffer->size = desc.size;

  VkBufferCreateInfo buffer_info = {};
  buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  buffer_info.size = desc.size;
  buffer_info.usage = toVkBufferUsage(desc.usage);
  buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  if (!handle.check(handle.vk.vkCreateBuffer(handle.device, &buffer_info, handle.vk_allocator, &buffer->buffer), "vkCreateBuffer")) {
    return nullptr;
  }

  VkMemoryRequirements mem_requirements;
  handle.vk.vkGetBufferMemoryRequirements(handle.device, buffer->buffer, &mem_requirements);

  uint32_t chosen_type = 0;
  const VkResult allocated = pimpl->allocateFromBestType(
      mem_requirements.memoryTypeBits,
      [&](uint32_t type_bits) { return pimpl->pickBufferMemoryType(type_bits, desc.mode); },
      [&](uint32_t memory_type) {
        chosen_type = memory_type;
        return handle.allocator->allocateBufferMemory(buffer->buffer, mem_requirements, memory_type, &buffer->allocation);
      });
  if (!pimpl->checkAllocated(allocated, "VKAllocator::allocateBufferMemory", "buffer")) {
    return nullptr;
  }
  const VkMemoryPropertyFlags memory_flags = pimpl->memory_properties.memoryTypes[chosen_type].propertyFlags;
  buffer->host_visible = (memory_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
  buffer->host_coherent = (memory_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;

  // A buffer the host writes stays mapped for its whole life: writing it is a memcpy, and
  // what is coherent can be written from several threads (Buffer::getMappedData).
  if (buffer->host_visible) {
    void* mapped = nullptr;
    if (handle.allocator->mapMemory(buffer->allocation, &mapped) == VK_SUCCESS) {
      buffer->mapped_data = static_cast<uint8_t*>(mapped);
    }
  }

  handle.setName(VK_OBJECT_TYPE_BUFFER, buffer->buffer, desc.label);
  return buffer;
}

auto VKDevice::createFence() -> Arc<Fence> {
  if (pimpl->handle->lost) return nullptr;
  auto fence = NewResource<VKFence>();
  if (!fence) return nullptr;
  VKHandle& handle = *pimpl->handle;
  fence->handle = pimpl->handle;
  VkFenceCreateInfo create_info = {};
  create_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  VkResult err = handle.vk.vkCreateFence(handle.device, &create_info, handle.vk_allocator, &fence->fence);
  if (!handle.check(err, "vkCreateFence")) {
    return nullptr;
  }
  return fence;
}

auto VKDevice::createCommandBuffer() -> Arc<CommandBuffer> {
  if (pimpl->handle->lost) return nullptr;
  auto command_buffer = NewResource<VKCommandBuffer>();
  if (!command_buffer) return nullptr;
  VKHandle& handle = *pimpl->handle;

  command_buffer->handle = pimpl->handle;

  VkCommandPoolCreateInfo create_info = {};
  create_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  create_info.queueFamilyIndex = pimpl->graphics_queue_family_index;
  // (Transient: its one command buffer is recorded anew for every frame.)
  create_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
  VkResult err = handle.vk.vkCreateCommandPool(handle.device, &create_info, handle.vk_allocator, &command_buffer->command_pool);
  if (!handle.check(err, "vkCreateCommandPool")) {
    return nullptr;
  }

  VkCommandBufferAllocateInfo alloc_info = {};
  alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  alloc_info.commandPool = command_buffer->command_pool;
  alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  alloc_info.commandBufferCount = 1;

  err = handle.vk.vkAllocateCommandBuffers(handle.device, &alloc_info, &command_buffer->cmd_buffer);
  if (!handle.check(err, "vkAllocateCommandBuffers")) {
    return nullptr;
  }

#if defined(REGFX_ENABLE_GPU_TRACE)
  if (handle.gpu_trace.enabled) {
    VkQueryPoolCreateInfo query_info = {};
    query_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    query_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    query_info.queryCount = VKGpuTrace::MAX_MARKS;
    if (handle.vk.vkCreateQueryPool(handle.device, &query_info, handle.vk_allocator, &command_buffer->trace_pool) == VK_SUCCESS) {
      command_buffer->trace = &handle.gpu_trace;
    } else {
      command_buffer->trace_pool = VK_NULL_HANDLE;
    }
  }
#endif

  // (Its descriptor pool is made when it first needs a set, see allocateDescriptorSet.)
  return command_buffer;
}

void VKDevice::waitForAllFences(std::span<Fence*> fences, uint64_t timeout_ns) {
  if (fences.empty()) return;

  VKHandle& handle = *pimpl->handle;
  std::vector<VkFence> vk_fences;
  vk_fences.reserve(fences.size());
  for (Fence* fence_ptr : fences) {
    auto* fence = DynamicCast<VKFence>(fence_ptr);
    if (!fence || !fence->submitted) continue;
    vk_fences.push_back(fence->fence);
  }
  if (vk_fences.empty()) return;
  if (handle.lost) return;
  handle.noteResult(
      handle.vk.vkWaitForFences(handle.device, static_cast<uint32_t>(vk_fences.size()), vk_fences.data(), VK_TRUE, timeout_ns),
      "vkWaitForFences");
}

auto VKDevice::readTexture(const Arc<Texture>& texture_ptr, TextureReadback* out, std::string* error) -> bool {
  const auto fail = [error](const char* message) {
    if (error) *error = message;
    return false;
  };
  if (out == nullptr) return fail("no output given");
  auto* texture = DynamicCast<VKTexture>(texture_ptr.get());
  if (texture == nullptr || texture->image == VK_NULL_HANDLE || texture->handle != pimpl->handle) {
    return fail("not a texture of this Vulkan device");
  }
  if (pimpl->handle->lost) return fail("the device is lost");
  if (texture->desc.pixel_format == PixelFormat::Stencil8) return fail("a stencil texture cannot be read back");
  if (texture->layout == VK_IMAGE_LAYOUT_UNDEFINED) return fail("the texture holds nothing yet");
  const size_t pixel_size = bytesPerPixel(texture->desc.pixel_format);
  if (pixel_size == 0) return fail("the texture's pixel format cannot be read back");

  const uint32_t width = texture->desc.size.width;
  const uint32_t height = texture->desc.size.height;
  const size_t row_bytes = static_cast<size_t>(width) * pixel_size;
  BufferDesc buffer_desc;
  buffer_desc.size = row_bytes * height;
  buffer_desc.usage = RG_BUFFER_USAGE_TRANSFER_DST;
  buffer_desc.mode = StorageMode::HostVisible;
  buffer_desc.label = "regfx readback";
  Arc<Buffer> buffer_ptr = createBuffer(buffer_desc);
  auto* buffer = DynamicCast<VKBuffer>(buffer_ptr.get());
  if (buffer == nullptr || buffer->mapped_data == nullptr) return fail("the readback buffer could not be made");
  // There is no invalidate in VKAllocator: memory that is not coherent might be read stale.
  if (!buffer->host_coherent) return fail("this device has no host-coherent memory to read back into");

  Arc<CommandBuffer> command_buffer = createCommandBuffer();
  Arc<Fence> fence = createFence();
  auto* cmd = DynamicCast<VKCommandBuffer>(command_buffer.get());
  if (cmd == nullptr || !fence) return fail("the copy could not be recorded");
  auto& vk = pimpl->handle->vk;
  cmd->begin();
  const VkImageLayout original = texture->layout;
  texture->transition(cmd->cmd_buffer, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
  VkBufferImageCopy region {};
  region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.imageExtent = {width, height, 1};
  vk.vkCmdCopyImageToBuffer(cmd->cmd_buffer, texture->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer->buffer, 1,
                            &region);
  VkMemoryBarrier to_host {};
  to_host.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  to_host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  vk.vkCmdPipelineBarrier(cmd->cmd_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &to_host,
                          0, nullptr, 0, nullptr);
  texture->transition(cmd->cmd_buffer, original);
  cmd->end();
  pimpl->graphics_queue.submit(command_buffer.get(), fence.get());
  fence->wait(UINT64_MAX);
  if (pimpl->handle->lost) return fail("the device was lost during the copy");
  if (!fence->isSignaled()) return fail("the copy did not run");
  if (const auto* vk_fence = DynamicCast<VKFence>(fence.get()); vk_fence && vk_fence->dropped) {
    return fail("the copy could not be submitted");
  }

  out->size = Size {width, height};
  out->pixel_format = texture->desc.pixel_format;
  out->row_bytes = row_bytes;
  out->pixels.assign(buffer->mapped_data, buffer->mapped_data + row_bytes * height);
  return true;
}

} // namespace regfx

#endif
