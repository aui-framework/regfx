#if defined(REGFX_GPU_VULKAN)

#include "command_buffer.hpp"

#include <trace.hpp>
#include <util.hpp>

namespace regfx {

/// Calls `fn(binding)` for every bit of `bindings` that is set, lowest first.
template <typename FN>
static void forEachBinding(uint32_t bindings, FN&& fn) {
  for (; bindings != 0; bindings &= bindings - 1) {
    fn(static_cast<uint32_t>(std::countr_zero(bindings)));
  }
}

/// Whether `range` is a range of a buffer of `size` bytes that a descriptor can name.
template <typename Range>
static auto vkRangeFits(const Range& range, size_t size) -> bool {
  return range.length > 0 && range.offset <= size && range.length <= size - range.offset;
}

void VKComputePassEncoder::dispatch(uint32_t groups_x, uint32_t groups_y, uint32_t groups_z) {
  RG_CHECK(pipeline && "Compute pipeline is not set");
  if (!pipeline || !pipeline->program) return;
  auto& vk = command_encoder.handle->vk;
  auto cmd = command_encoder.cmd_buffer;
  auto device = command_encoder.handle->device;
  const VKComputeProgram& program = *pipeline->program;
  if (program.descriptor_set_layout != VK_NULL_HANDLE) {
    VkDescriptorSet descriptor_set = command_encoder.allocateDescriptorSet(program.descriptor_set_layout);
    if (descriptor_set == VK_NULL_HANDLE) return;

    // Fixed-size scratch on the stack, as for a draw. A binding of the program that nothing
    // is bound to is left unwritten.
    std::array<VkWriteDescriptorSet, RG_MAX_BINDINGS * 3> writes;
    std::array<VkDescriptorImageInfo, RG_MAX_BINDINGS> image_infos;
    std::array<VkDescriptorBufferInfo, RG_MAX_BINDINGS * 2> buffer_infos;
    uint32_t write_count = 0;
    uint32_t image_count = 0;
    uint32_t buffer_count = 0;
    auto add_write = [&](uint32_t binding, VkDescriptorType type) -> VkWriteDescriptorSet& {
      VkWriteDescriptorSet& write = writes[write_count++];
      write = {};
      write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      write.dstSet = descriptor_set;
      write.dstBinding = binding;
      write.descriptorType = type;
      write.descriptorCount = 1;
      return write;
    };
    auto add_buffer_write = [&](uint32_t binding, const BufferView& view, VkDescriptorType type) {
      if (!view.buffer) return;
      auto* buffer = DynamicCast<VKBuffer>(view.buffer.get());
      RG_CHECK(buffer && buffer->buffer != VK_NULL_HANDLE && "Descriptor buffer is invalid");
      // (An empty range, or one past the buffer, is not a descriptor Vulkan takes.)
      if (!buffer || buffer->buffer == VK_NULL_HANDLE || !vkRangeFits(view.range, buffer->size)) return;
      VkDescriptorBufferInfo& info = buffer_infos[buffer_count++];
      info = {};
      info.buffer = buffer->buffer;
      info.offset = view.range.offset;
      info.range = view.range.length;
      add_write(binding, type).pBufferInfo = &info;
    };

    forEachBinding(program.texture_bindings, [&](uint32_t binding) {
      if (!bindings.views[binding]) return;
      VkDescriptorImageInfo& info = image_infos[image_count++];
      info = {};
      info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      info.imageView = bindings.views[binding];
      info.sampler = bindings.samplerAt(binding, command_encoder.handle->default_sampler);
      add_write(binding, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).pImageInfo = &info;
    });
    forEachBinding(program.uniform_bindings, [&](uint32_t binding) {
      add_buffer_write(binding, bindings.uniforms[binding], VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    });
    forEachBinding(program.storage_bindings, [&](uint32_t binding) {
      add_buffer_write(binding, storage[binding], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    });

    if (write_count > 0) {
      vk.vkUpdateDescriptorSets(device, write_count, writes.data(), 0, nullptr);
    }
    vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, program.layout, 0, 1, &descriptor_set, 0, nullptr);
  }
  vk.vkCmdDispatch(cmd, groups_x, groups_y, groups_z);
  dispatched = true;
}

/// What a set for a draw of `program` with `bindings` holds. Where a dynamic uniform is in
/// its buffer is not the set's business (it goes with the bind), so that offset is 0.
static auto makeVKSetKey(const VKRenderProgram& program, const VKBindings& bindings, VkSampler default_sampler) -> VKSetKey {
  const bool dynamic_uniforms = program.uniform_type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
  VKSetKey key;
  key.push(vkHandleBits(program.descriptor_set_layout));
  forEachBinding(program.texture_bindings, [&](uint32_t binding) {
    if (!bindings.views[binding]) return;
    key.push(binding);
    key.push(vkHandleBits(bindings.views[binding]));
    key.push(vkHandleBits(bindings.samplerAt(binding, default_sampler)));
  });
  forEachBinding(program.uniform_bindings, [&](uint32_t binding) {
    const BufferView& view = bindings.uniforms[binding];
    if (!view.buffer) return;
    const auto* buffer = static_cast<const VKBuffer*>(view.buffer.get());
    if (buffer->buffer == VK_NULL_HANDLE || !vkRangeFits(view.range, buffer->size)) return;
    key.push(VKSetKey::UNIFORM | binding);
    key.push(vkHandleBits(buffer->buffer));
    key.push(view.range.length);
    key.push(dynamic_uniforms ? 0 : view.range.offset);
  });
  return key;
}

/// Writes into `set` what `key` says it holds.
static void writeVKSet(const VKHandle& handle, VkDescriptorSet set, std::span<const uint64_t> key, VkDescriptorType uniform_type) {
  // Fixed-size scratch on the stack: no allocator traffic per set.
  std::array<VkWriteDescriptorSet, RG_MAX_BINDINGS * 2> writes;
  std::array<VkDescriptorImageInfo, RG_MAX_BINDINGS> image_infos;
  std::array<VkDescriptorBufferInfo, RG_MAX_BINDINGS> buffer_infos;
  uint32_t write_count = 0;
  uint32_t image_count = 0;
  uint32_t buffer_count = 0;
  for (size_t i = 1; i < key.size();) {
    VkWriteDescriptorSet& write = writes[write_count++];
    write = {};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = set;
    write.dstBinding = static_cast<uint32_t>(key[i]);
    write.descriptorCount = 1;
    if (key[i] & VKSetKey::UNIFORM) {
      VkDescriptorBufferInfo& info = buffer_infos[buffer_count++];
      info = {};
      info.buffer = vkHandleFromBits<VkBuffer>(key[i + 1]);
      info.range = key[i + 2];
      info.offset = key[i + 3];
      write.descriptorType = uniform_type;
      write.pBufferInfo = &info;
      i += 4;
    } else {
      VkDescriptorImageInfo& info = image_infos[image_count++];
      info = {};
      info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      info.imageView = vkHandleFromBits<VkImageView>(key[i + 1]);
      info.sampler = vkHandleFromBits<VkSampler>(key[i + 2]);
      write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
      write.pImageInfo = &info;
      i += 3;
    }
  }
  if (write_count > 0) {
    handle.vk.vkUpdateDescriptorSets(handle.device, write_count, writes.data(), 0, nullptr);
  }
}

void VKRenderPassEncoder::draw() {
  RG_TRACE_SCOPE("regfx::VKRenderPassEncoder::draw");
  RG_CHECK(pipeline && "Render pipeline is not set");
  if (!pipeline) return;

  auto& vk = command_encoder.handle->vk;
  auto cmd = command_encoder.cmd_buffer;

  if (vertex_buffer.buffer) {
    auto* vb = DynamicCast<VKBuffer>(vertex_buffer.buffer.get());
    if (!vb) return; // (a buffer of another device)
    VkDeviceSize offset = vertex_buffer.range.offset;
    if (vb->buffer != applied_vertex_buffer || offset != applied_vertex_offset) {
      applied_vertex_buffer = vb->buffer;
      applied_vertex_offset = offset;
      vk.vkCmdBindVertexBuffers(cmd, 0, 1, &vb->buffer, &offset);
    }
  }

  const VKRenderProgram& program = *pipeline->program;
  // Instances are found by firstInstance from where the buffer is bound: the binding is the
  // offset's remainder by the stride, so instances written anywhere in a buffer at offsets
  // that differ by whole instances - most batches of a segment - do not bind it again.
  uint32_t first_instance = 0;
  if (instance_buffer.buffer) {
    auto* ib = DynamicCast<VKBuffer>(instance_buffer.buffer.get());
    if (!ib) return;
    VkDeviceSize offset = instance_buffer.range.offset;
    const uint32_t stride = program.bindings.size() > 1 ? program.bindings[1].stride : 0;
    if (stride != 0) {
      first_instance = static_cast<uint32_t>(offset / stride);
      offset %= stride;
    }
    if (ib->buffer != applied_instance_buffer || offset != applied_instance_offset) {
      applied_instance_buffer = ib->buffer;
      applied_instance_offset = offset;
      vk.vkCmdBindVertexBuffers(cmd, 1, 1, &ib->buffer, &offset);
    }
  }

  if (index_type != IndexType::None) {
    RG_CHECK(index_buffer.buffer && "Index buffer is not set");
    auto* ib = DynamicCast<VKBuffer>(index_buffer.buffer.get());
    RG_CHECK(ib && ib->buffer != VK_NULL_HANDLE && "Index buffer is invalid");
    VkIndexType vk_index_type = (index_type == IndexType::UInt16) ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
    if (ib->buffer != applied_index_buffer || index_buffer.range.offset != applied_index_offset || vk_index_type != applied_index_type) {
      applied_index_buffer = ib->buffer;
      applied_index_offset = index_buffer.range.offset;
      applied_index_type = vk_index_type;
      vk.vkCmdBindIndexBuffer(cmd, ib->buffer, index_buffer.range.offset, vk_index_type);
    }
  }

  if (program.descriptor_set_layout != VK_NULL_HANDLE) {
    const bool dynamic_uniforms = program.uniform_type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    // The bound set still holds if nothing it is made of was bound since and the program
    // (its layout and where its bindings go) is the same one.
    const bool need_set = set_dirty || descriptor_program != &program || (offsets_dirty && !dynamic_uniforms);
    if (need_set) {
      const VKSetKey key = makeVKSetKey(program, bindings, command_encoder.handle->default_sampler);
      const uint64_t hash = key.hash();
      VkDescriptorSet descriptor_set = command_encoder.findDescriptorSet(key.span(), hash);
      if (descriptor_set == VK_NULL_HANDLE) {
        descriptor_set = command_encoder.allocateDescriptorSet(program.descriptor_set_layout, true);
        if (descriptor_set == VK_NULL_HANDLE) return;
        writeVKSet(*command_encoder.handle, descriptor_set, key.span(), program.uniform_type);
        command_encoder.rememberDescriptorSet(key.span(), hash, descriptor_set);
      }
      applied_set = descriptor_set;
    }

    if (need_set || offsets_dirty) {
      // One offset per dynamic uniform of the layout, bound or not, in binding order.
      std::array<uint32_t, RG_MAX_BINDINGS> offsets;
      for (uint32_t i = 0; i < program.dynamic_uniform_count; ++i) {
        const BufferView& view = bindings.uniforms[program.dynamic_uniform_bindings[i]];
        offsets[i] = view.buffer ? static_cast<uint32_t>(view.range.offset) : 0;
      }
      vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, program.layout, 0, 1, &applied_set,
                                 program.dynamic_uniform_count, offsets.data());
      descriptor_program = &program;
      set_dirty = false;
      offsets_dirty = false;
    }
  }

#if defined(REGFX_ENABLE_GPU_TRACE)
  if (command_encoder.trace && command_encoder.trace->skips(program.label)) return;
#endif
  if (index_type == IndexType::None) {
    vk.vkCmdDraw(cmd, element_count, instance_count > 0 ? instance_count : 1, 0, first_instance);
  } else {
    vk.vkCmdDrawIndexed(cmd, element_count, instance_count > 0 ? instance_count : 1, 0, 0, first_instance);
  }
#if defined(REGFX_ENABLE_GPU_TRACE)
  command_encoder.traceDraw(program.label, instance_count > 0 ? instance_count : 1);
#endif

  // Bindings are render-pass state, just like the pipeline and vertex buffers.
  // In particular, chunked instance draws bind resources once and issue several
  // draws. Keep them for the next descriptor set; resetState() clears them when
  // this encoder is reused for a new pass.
}

void VKCommandBuffer::dropAllSets() {
  forgetKeptSets();
  for (SetList& list : kept_sets) {
    list.layout = VK_NULL_HANDLE;
  }
  for (SetList& list : transient_sets) {
    list.layout = VK_NULL_HANDLE;
  }
  sets_stale = true;
}

void VKCommandBuffer::dropSetsNaming(std::span<const uint64_t> destroyed) {
  const auto gone = [&](uint64_t bits) {
    return std::binary_search(destroyed.begin(), destroyed.end(), bits);
  };

  // A layout that is gone takes its lists along: their sets were made for it, and cannot be
  // told from sets of the layout that gets its handle. The pools are emptied at reset().
  for (std::vector<SetList>* lists : {&kept_sets, &transient_sets}) {
    for (SetList& list : *lists) {
      if (list.layout != VK_NULL_HANDLE && gone(vkHandleBits(list.layout))) {
        list.layout = VK_NULL_HANDLE;
        sets_stale = true;
      }
    }
  }

  // The kept sets that name none of the objects, moved up over the ones that do.
  size_t kept = 0;
  uint32_t key_end = 0;
  for (size_t i = 0; i < cached_sets.size(); ++i) {
    CachedSet cached = cached_sets[i];
    const uint64_t* key = set_keys.data() + cached.key_first;
    if (anyVKSetKeyHandle({key, cached.key_count}, gone)) {
      // The set goes back to the list of its layout, if that one is still there.
      const auto layout = vkHandleFromBits<VkDescriptorSetLayout>(key[0]);
      for (SetList& list : kept_sets) {
        if (list.layout == layout && layout != VK_NULL_HANDLE) {
          list.released.push_back(cached.set);
          break;
        }
      }
      continue;
    }
    if (cached.key_first != key_end) {
      std::memmove(set_keys.data() + key_end, key, cached.key_count * sizeof(uint64_t));
      cached.key_first = key_end;
    }
    key_end += cached.key_count;
    cached_sets[kept++] = cached;
  }
  if (kept == cached_sets.size()) return;
  cached_sets.resize(kept);
  set_keys.resize(key_end);
  rebuildSetTable(set_table.size());
}

void VKCommandBuffer::reset() {
  handle->retired.endRecording(record_serial); // (if it was never submitted)

  // Nothing recorded is in use any more. The sets stay as they are for the next frame, and
  // those whose objects went away may be written again. Only if a list of them was dropped
  // or there are too many are the pools emptied, and the frame starts from nothing.
  syncSetEpoch();
  if (sets_stale || cached_sets.size() > MAX_KEPT_SETS) {
    if (descriptor_pool) {
      handle->vk.vkResetDescriptorPool(handle->device, descriptor_pool, 0);
    }
    for (size_t i = 0; i < overflow_used; ++i) {
      handle->vk.vkResetDescriptorPool(handle->device, overflow_pools[i], 0);
    }
    overflow_used = 0;
    transient_sets.clear();
    kept_sets.clear();
    forgetKeptSets();
    sets_stale = false;
  } else {
    for (SetList& list : transient_sets) {
      list.used = 0;
    }
    for (SetList& list : kept_sets) {
      list.free.insert(list.free.end(), list.released.begin(), list.released.end());
      list.released.clear();
    }
  }
#if defined(REGFX_ENABLE_GPU_TRACE)
  traceCollect(); // (the caller resets a buffer the GPU has run)
#endif
  // The memory of the commands is kept: the next frame records about as many.
  handle->check(handle->vk.vkResetCommandBuffer(cmd_buffer, 0), "vkResetCommandBuffer");
  allocator.clear();
}

/// A descriptor pool of a command buffer for `sets` sets. Null if it could not be made.
///
/// A driver reserves the memory of a pool when it is made, for every descriptor it could
/// ever hold. So a command buffer has none until it draws (the ones textures are uploaded
/// through never do), its first is for a few hundred sets - a panel, a window frame, a
/// dialog draw with a dozen - and only a frame that fills it gets the large ones.
static auto createVKDescriptorPool(VKHandle& handle, uint32_t sets) -> VkDescriptorPool {
  // A set of a draw is up to three textures and two uniform blocks: a pool that holds fewer
  // per set is out of descriptors while it still has sets, and what is left of it is lost.
  const VkDescriptorPoolSize pool_sizes[] = {
    {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, sets * 3},
    {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, sets},
    {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, sets * 2},
    {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, sets},
  };
  VkDescriptorPoolCreateInfo pool_info = {};
  pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pool_info.poolSizeCount = static_cast<uint32_t>(std::size(pool_sizes));
  pool_info.pPoolSizes = pool_sizes;
  pool_info.maxSets = sets;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  if (!handle.check(handle.vk.vkCreateDescriptorPool(handle.device, &pool_info, handle.vk_allocator, &pool), "vkCreateDescriptorPool")) {
    return VK_NULL_HANDLE;
  }
  return pool;
}

auto VKCommandBuffer::allocateDescriptorSet(VkDescriptorSetLayout layout, bool keep) -> VkDescriptorSet {
  syncSetEpoch();
  std::vector<SetList>& lists = keep ? kept_sets : transient_sets;
  SetList* list = nullptr;
  for (SetList& candidate : lists) {
    if (candidate.layout == layout) {
      list = &candidate;
      break;
    }
  }
  if (!list) {
    list = &lists.emplace_back();
    list->layout = layout;
  }
  if (!list->free.empty()) {
    // A kept set whose objects went away: the caller writes it anew.
    const VkDescriptorSet set = list->free.back();
    list->free.pop_back();
    return set;
  }
  if (list->used < list->sets.size()) return list->sets[list->used++];

  // A new block. A pool that cannot hold it is followed by the next, larger one.
  constexpr uint32_t FIRST_POOL_SETS = 256;
  constexpr uint32_t LARGEST_POOL_SETS = 4096;
  if (descriptor_pool == VK_NULL_HANDLE) {
    descriptor_pool = createVKDescriptorPool(*handle, FIRST_POOL_SETS);
    if (descriptor_pool == VK_NULL_HANDLE) return VK_NULL_HANDLE;
  }
  const uint32_t block_sets = std::clamp(static_cast<uint32_t>(list->sets.size()), FIRST_BLOCK_SETS, SETS_PER_BLOCK);
  std::array<VkDescriptorSetLayout, SETS_PER_BLOCK> layouts;
  std::fill_n(layouts.begin(), block_sets, layout);
  std::array<VkDescriptorSet, SETS_PER_BLOCK> block;
  for (;;) {
    VkDescriptorSetAllocateInfo alloc_info = {};
    alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    alloc_info.descriptorPool = overflow_used == 0 ? descriptor_pool : overflow_pools[overflow_used - 1];
    alloc_info.descriptorSetCount = block_sets;
    alloc_info.pSetLayouts = layouts.data();
    const VkResult res = handle->vk.vkAllocateDescriptorSets(handle->device, &alloc_info, block.data());
    if (res == VK_SUCCESS) {
      list->sets.insert(list->sets.end(), block.begin(), block.begin() + block_sets);
      return list->sets[list->used++];
    }
    if (res != VK_ERROR_OUT_OF_POOL_MEMORY && res != VK_ERROR_FRAGMENTED_POOL) {
      handle->check(res, "vkAllocateDescriptorSets");
      return VK_NULL_HANDLE;
    }
    if (overflow_used == overflow_pools.size()) {
      const uint32_t sets = overflow_pools.empty() ? FIRST_POOL_SETS * 4 : LARGEST_POOL_SETS;
      const VkDescriptorPool pool = createVKDescriptorPool(*handle, sets);
      if (pool == VK_NULL_HANDLE) return VK_NULL_HANDLE;
      overflow_pools.push_back(pool);
    }
    ++overflow_used;
  }
}

/// RenderPassDesc::render_area for a target of `width` x `height`: empty means all of it.
/// The area is widened to whole RENDER_AREA_GRID cells: a tile the area covers in part has to
/// be loaded and stored whole anyway, and an area on tile boundaries spares the driver the
/// partial ones. The grid is a guess that suits the common tile sizes (16 and 32 pixels), not
/// the granularity of the device, which dynamic rendering has no query for before Vulkan 1.4;
/// a wrong guess only costs the tiles on the border of the area.
static auto toVkRenderArea(const Scissor& area, uint32_t width, uint32_t height) -> VkRect2D {
  constexpr uint32_t RENDER_AREA_GRID = 32;
  VkRect2D whole = {};
  whole.extent = {width, height};
  if (area.width == 0 || area.height == 0 || area.x >= width || area.y >= height) return whole;
  const uint32_t x0 = area.x & ~(RENDER_AREA_GRID - 1);
  const uint32_t y0 = area.y & ~(RENDER_AREA_GRID - 1);
  const uint32_t x1 = std::min(width, (static_cast<uint32_t>(area.x) + area.width + RENDER_AREA_GRID - 1) & ~(RENDER_AREA_GRID - 1));
  const uint32_t y1 = std::min(height, (static_cast<uint32_t>(area.y) + area.height + RENDER_AREA_GRID - 1) & ~(RENDER_AREA_GRID - 1));
  VkRect2D rect = {};
  rect.offset = {static_cast<int32_t>(x0), static_cast<int32_t>(y0)};
  rect.extent = {x1 - x0, y1 - y0};
  return rect;
}

/// An encoder of `owner` out of `pool`, or a new one if it is empty. Encoders are kept
/// between passes: releaseEncoder puts one back.
template <typename ENCODER>
static auto acquireEncoder(std::vector<UniquePtr<ENCODER>>& pool, VKCommandBuffer& owner) -> ENCODER* {
  if (pool.empty()) return New<ENCODER>(heapAlloc(), owner);
  ENCODER* encoder = pool.back().release();
  pool.pop_back();
  return encoder;
}

template <typename ENCODER>
static void releaseEncoder(std::vector<UniquePtr<ENCODER>>& pool, ENCODER* encoder) {
  pool.emplace_back(encoder, &heapAlloc());
}

auto VKCommandBuffer::beginRenderPass(RenderPassDesc desc) -> RenderPassEncoder* {
  auto color_texture = DynamicCast<VKTexture>(desc.color_attachment.texture);
  RG_CHECK(color_texture);
  if (!color_texture) return nullptr; // (no target, or a texture of another device)
  auto color_texture1 = DynamicCast<VKTexture>(desc.color_attachment1.texture);
  auto stencil_texture = DynamicCast<VKTexture>(desc.stencil_attachment.texture);

  VKRenderPassEncoder* render_pass = acquireEncoder(render_pass_pool, *this);
  if (!render_pass) return nullptr;
  const VkRect2D render_area = toVkRenderArea(desc.render_area, color_texture->desc.size.width, color_texture->desc.size.height);
#if defined(REGFX_ENABLE_GPU_TRACE)
  if (trace) {
    // Before the transitions: what getting the targets ready costs is the pass's.
    const TextureDesc& target = color_texture->desc;
    std::string key = regfx::format("{} {}x{} | {}", target.label.empty() ? (color_texture->is_swapchain_image ? "swapchain" : "?") : target.label,
                                  target.size.width, target.size.height,
                                  desc.color_attachment.load_op == LoadOp::Clear ? "clear" : desc.color_attachment.load_op == LoadOp::Load ? "load" : "dont-care");
    if (color_texture1) key += " +color1";
    if (stencil_texture) key += desc.stencil_attachment.load_op == LoadOp::Load ? " +stencil(load)" : " +stencil";
    trace_pass = key;
    if (trace->marks_in_passes) key += " | (begin)";
    traceMark(std::move(key), std::max<uint64_t>(uint64_t(render_area.extent.width) * render_area.extent.height, 1),
              uint64_t(target.size.width) * target.size.height);
  }
#endif

  const VkImageLayout color_layout = color_texture->getAttachmentLayout();
  color_texture->transition(cmd_buffer, color_layout);
  const VkImageLayout color1_layout = color_texture1 ? color_texture1->getAttachmentLayout() : VK_IMAGE_LAYOUT_UNDEFINED;
  if (color_texture1) {
    color_texture1->transition(cmd_buffer, color1_layout);
  }
  if (stencil_texture) {
    stencil_texture->transition(cmd_buffer, stencil_texture->getAttachmentLayout());
  }

  if (handle->dynamic_rendering_supported) {
    std::array<VkRenderingAttachmentInfo, 2> color_attachment_infos = {};
    const auto colorInfo = [](VkRenderingAttachmentInfo& info, const VKTexture& texture, VkImageLayout layout,
                              const RenderPassColorAttachment& attachment) {
      info.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
      info.imageView = texture.view;
      info.imageLayout = layout;
      info.loadOp = toVkLoadOp(attachment.load_op);
      info.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      info.clearValue.color = toVkClearColor(attachment.clear_color);
    };
    colorInfo(color_attachment_infos[0], *color_texture, color_layout, desc.color_attachment);
    if (color_texture1) {
      colorInfo(color_attachment_infos[1], *color_texture1, color1_layout, desc.color_attachment1);
    }

    VkRenderingAttachmentInfo stencil_attachment_info = {};
    if (stencil_texture) {
      stencil_attachment_info.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
      stencil_attachment_info.imageView = stencil_texture->view;
      stencil_attachment_info.imageLayout = stencil_texture->getAttachmentLayout();
      stencil_attachment_info.loadOp = toVkLoadOp(desc.stencil_attachment.load_op);
      stencil_attachment_info.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      stencil_attachment_info.clearValue.depthStencil.depth = 1.0f;
      stencil_attachment_info.clearValue.depthStencil.stencil = desc.stencil_attachment.clear_stencil;
    }

    VkRenderingInfo rendering_info = {};
    rendering_info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendering_info.renderArea = render_area;
    rendering_info.layerCount = 1;
    rendering_info.colorAttachmentCount = color_texture1 ? 2 : 1;
    rendering_info.pColorAttachments = color_attachment_infos.data();
    if (stencil_texture) {
      rendering_info.pStencilAttachment = &stencil_attachment_info;
    }

    handle->vk.vkCmdBeginRendering(cmd_buffer, &rendering_info);
  } else {
    // (Whether or not the framebuffer gets made: looking for none when a texture goes is cheap.)
    color_texture->has_framebuffers = true;
    if (color_texture1) {
      color_texture1->has_framebuffers = true;
    }
    if (stencil_texture) {
      stencil_texture->has_framebuffers = true;
    }

    RenderPassKey rp_key = {};
    rp_key.color_format = toVkFormat(color_texture->desc.pixel_format);
    rp_key.color_load_op = toVkLoadOp(desc.color_attachment.load_op);
    rp_key.color_store_op = VK_ATTACHMENT_STORE_OP_STORE;
    rp_key.color_initial_layout = color_layout;
    rp_key.color_final_layout = color_layout;
    if (color_texture1) {
      rp_key.color1_format = toVkFormat(color_texture1->desc.pixel_format);
      rp_key.color1_load_op = toVkLoadOp(desc.color_attachment1.load_op);
      rp_key.color1_layout = color1_layout;
    }
    if (stencil_texture) {
      rp_key.stencil_format = toVkFormat(stencil_texture->desc.pixel_format);
      rp_key.stencil_load_op = toVkLoadOp(desc.stencil_attachment.load_op);
      rp_key.stencil_store_op = VK_ATTACHMENT_STORE_OP_STORE;
      rp_key.stencil_initial_layout = stencil_texture->getAttachmentLayout();
      rp_key.stencil_final_layout = stencil_texture->getAttachmentLayout();
    }

    VkRenderPass vk_rp = getVKRenderPass(*handle, rp_key);
    if (vk_rp == VK_NULL_HANDLE) {
      releaseEncoder(render_pass_pool, render_pass);
      return nullptr;
    }

    FramebufferKey fb_key = {};
    fb_key.render_pass = vk_rp;
    fb_key.color_view = color_texture->view;
    fb_key.color1_view = color_texture1 ? color_texture1->view : VK_NULL_HANDLE;
    fb_key.stencil_view = stencil_texture ? stencil_texture->view : VK_NULL_HANDLE;
    fb_key.width = color_texture->desc.size.width;
    fb_key.height = color_texture->desc.size.height;

    VkFramebuffer vk_fb = getVKFramebuffer(*handle, fb_key);
    if (vk_fb == VK_NULL_HANDLE) {
      releaseEncoder(render_pass_pool, render_pass);
      return nullptr;
    }

    VkRenderPassBeginInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    info.renderPass = vk_rp;
    info.framebuffer = vk_fb;
    info.renderArea = render_area;

    // In the order of the attachments (createVKRenderPass).
    std::array<VkClearValue, 3> clear_values = {};
    uint32_t clear_count = 0;
    clear_values[clear_count++].color = toVkClearColor(desc.color_attachment.clear_color);
    if (color_texture1) {
      clear_values[clear_count++].color = toVkClearColor(desc.color_attachment1.clear_color);
    }
    if (stencil_texture) {
      clear_values[clear_count].depthStencil.depth = 1.0f;
      clear_values[clear_count].depthStencil.stencil = desc.stencil_attachment.clear_stencil;
      clear_count++;
    }
    info.clearValueCount = clear_count;
    info.pClearValues = clear_values.data();

    handle->vk.vkCmdBeginRenderPass(cmd_buffer, &info, VK_SUBPASS_CONTENTS_INLINE);
  }

  render_pass->setRenderTarget(std::move(color_texture), std::move(color_texture1), render_area);
  return render_pass;
}

void VKCommandBuffer::endRenderPass(RenderPassEncoder* render_pass_ptr) {
  auto* render_pass = DynamicCast<VKRenderPassEncoder>(render_pass_ptr);
  RG_CHECK(render_pass);
  if (!render_pass) return;

  if (handle->dynamic_rendering_supported) {
    handle->vk.vkCmdEndRendering(cmd_buffer);
  } else {
    handle->vk.vkCmdEndRenderPass(cmd_buffer);
  }

  // What was drawn is left as it will be used next: presented, or sampled. A target that is
  // neither stays an attachment.
  for (VKTexture* target : {render_pass->color_attachment.get(), render_pass->color_attachment1.get()}) {
    if (target && target->is_swapchain_image) {
      target->transition(cmd_buffer, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    } else if (target && (target->desc.usage & RG_TEXTURE_USAGE_SHADER_READ)) {
      target->transition(cmd_buffer, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
  }

  // An encoder waits in the pool as a new one: it keeps nothing of the pass alive, and the
  // next pass knows nothing of what this one left on the command buffer.
  render_pass->resetState();
  releaseEncoder(render_pass_pool, render_pass);
#if defined(REGFX_ENABLE_GPU_TRACE)
  traceMark("(between passes)");
#endif
}

auto VKCommandBuffer::beginBlitPass() -> BlitPassEncoder* {
#if defined(REGFX_ENABLE_GPU_TRACE)
  traceMark("(blit pass)");
#endif
  return acquireEncoder(blit_pass_pool, *this);
}

void VKCommandBuffer::endBlitPass(BlitPassEncoder* blit_pass_ptr) {
  auto* blit_pass = DynamicCast<VKBlitPassEncoder>(blit_pass_ptr);
  RG_CHECK(blit_pass);
  if (!blit_pass) return;
  blit_pass->finish();
  releaseEncoder(blit_pass_pool, blit_pass);
#if defined(REGFX_ENABLE_GPU_TRACE)
  traceMark("(between passes)");
#endif
}

auto VKCommandBuffer::beginComputePass() -> ComputePassEncoder* {
  if (!handle->compute_supported) return nullptr; // (Device::getComputeQueue is null, too)
#if defined(REGFX_ENABLE_GPU_TRACE)
  traceMark("(compute pass)");
#endif
  return acquireEncoder(compute_pass_pool, *this);
}

void VKCommandBuffer::endComputePass(ComputePassEncoder* compute_pass_ptr) {
  auto* pass = DynamicCast<VKComputePassEncoder>(compute_pass_ptr);
  RG_CHECK(pass);
  if (!pass) return;
  if (pass->dispatched) {
    // What the pass wrote into its storage buffers is read by whatever comes next (a
    // dispatch of another pass, a draw, a copy): nothing else orders the two.
    VkMemoryBarrier barrier = {};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    handle->vk.vkCmdPipelineBarrier(
        cmd_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
  }
  pass->resetState();
  releaseEncoder(compute_pass_pool, pass);
#if defined(REGFX_ENABLE_GPU_TRACE)
  traceMark("(between passes)");
#endif
}

} // namespace regfx

#endif
