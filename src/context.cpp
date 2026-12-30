#include "trace.hpp"
#include <lunasvg.h>
#include <shader_bundle.hpp>
#include <atlas.hpp>
#include <regfx/canvas.hpp>
#include <regfx/context.hpp>
#include "image_internal.hpp"
#include "clip_mask_cache.hpp"
#include "context_internal.hpp"
#include "effects_internal.hpp"
#include <ftmgr_internal.hpp>
#include "color_math.hpp"
#include "svg_paths.hpp"
#include <util.hpp>
#include <vec.hpp>
#include <bit>
#include <cstdlib>
#include <limits>

namespace regfx {

constexpr size_t ALLOCATOR_BLOCK_SIZE = 524288; // 512 Kb
/// The first page of a frame slot: what the frame of a small window needs, and all that a
/// buffer nothing is written to (no custom geometry, no new glyphs) would otherwise hold
/// eight times over.
constexpr size_t ALLOCATOR_FIRST_BLOCK_SIZE = 65536; // 64 Kb
/// Turns of its frame slot a page may go unused before it is let go.
constexpr uint32_t TRANSIENT_PAGE_IDLE_TURNS = 200;
constexpr size_t INVALID_TRANSIENT_PAGE_INDEX = std::numeric_limits<size_t>::max();

class TransientBufferPrivate {
public:
  struct Page {
    Arc<Buffer> buffer;
    size_t size = 0;
    size_t offset = 0;
    uint32_t idle_turns = 0;
    uint8_t frame_slot = 0;

    Page() = default;
    Page(Arc<Buffer>&& buf, size_t size_in, uint8_t slot) : buffer(std::move(buf)), size(size_in), frame_slot(slot) {}
  };

  Device* device;
  BufferUsageFlags usage;
  size_t alignment;
  std::vector<Page> pages;
  uint8_t frame_slot = 0;
  size_t current_page_index = INVALID_TRANSIENT_PAGE_INDEX;
  size_t next_page_search_index = 0;

  TransientBufferPrivate(Device* device, BufferUsageFlags usage, size_t alignment)
      : device(device), usage(usage), alignment(alignment) {}

  /// A page for the frame that has room for `needed` bytes at its start.
  auto allocateNewPage(size_t needed) -> Page* {
    bool first_of_slot = true;
    for (const Page& page : pages) {
      first_of_slot = first_of_slot && page.frame_slot != frame_slot;
    }
    BufferDesc desc;
    // The first page of a slot is as large as what asks for it (a batch of new glyphs is one
    // piece of up to 128 Kb), not a whole block: it is all a small window ever fills.
    desc.size = first_of_slot ? std::clamp(std::bit_ceil(needed), ALLOCATOR_FIRST_BLOCK_SIZE, ALLOCATOR_BLOCK_SIZE) : ALLOCATOR_BLOCK_SIZE;
    desc.usage = usage;
    desc.mode = StorageMode::HostVisible;
    desc.label = "TransientBuffer";
    const size_t size = desc.size;
    auto buffer = device->createBuffer(std::move(desc));
    if (!buffer) {
      return nullptr;
    }
    pages.emplace_back(std::move(buffer), size, frame_slot);
    current_page_index = pages.size() - 1;
    // Pages before this one are used up for the frame: the search must not hand this (soon
    // full) page out again.
    next_page_search_index = pages.size();
    return &pages.back();
  }

  /// The page being written if `needed` bytes (aligned) still fit in it, else the next page
  /// of the frame that has the room, else a new one.
  auto getPageFor(size_t needed, size_t align) -> Page* {
    if (current_page_index < pages.size() && fits(pages[current_page_index], needed, align)) {
      return &pages[current_page_index];
    }
    for (size_t i = next_page_search_index; i < pages.size(); ++i) {
      if (pages[i].frame_slot == frame_slot && fits(pages[i], needed, align)) {
        current_page_index = i;
        next_page_search_index = i + 1;
        return &pages[i];
      }
    }
    return allocateNewPage(needed);
  }

  static auto fits(const Page& page, size_t size, size_t alignment) -> bool {
    return alignUp(page.offset, alignment) + size <= page.size;
  }
};

TransientBuffer::TransientBuffer(Device* device, BufferUsageFlags usage, size_t alignment)
    : pimpl(New<TransientBufferPrivate>(heapAlloc(), device, usage, alignment)) {}
TransientBuffer::~TransientBuffer() {
  Delete(heapAlloc(), pimpl);
}

auto TransientBuffer::emplace(ByteView buffer, size_t alignment) -> BufferView {
  if (buffer.empty()) {
    return BufferView {};
  }
  alignment = std::max(alignment, getMinimumUniformAlignment());
  if (buffer.size() > ALLOCATOR_BLOCK_SIZE) {
    // Larger than a page: a buffer of its own, which lives as long as the view does.
    BufferDesc desc;
    desc.size = buffer.size();
    desc.usage = pimpl->usage;
    desc.mode = StorageMode::HostVisible;
    desc.label = "TransientBuffer";
    auto device_buffer = pimpl->device->createBuffer(std::move(desc));
    if (!device_buffer) {
      return BufferView {};
    }
    device_buffer->copyHostBuffer(0, buffer);
    return BufferView {device_buffer, {0, buffer.size()}};
  }
  auto* page = pimpl->getPageFor(buffer.size(), alignment);
  if (!page) {
    return BufferView {};
  }
  const size_t offset = alignUp(page->offset, alignment);
  page->buffer->copyHostBuffer(offset, buffer);
  page->offset = offset + buffer.size();
  return BufferView {page->buffer, {offset, buffer.size()}};
}

auto TransientBuffer::getMinimumUniformAlignment() const -> size_t {
  return pimpl->alignment;
}

void TransientBuffer::trim() {
  // A page of the frame slot that is being written holds what the frame has recorded.
  std::erase_if(pimpl->pages, [&](const TransientBufferPrivate::Page& page) {
    return page.frame_slot != pimpl->frame_slot || page.offset == 0;
  });
  pimpl->pages.shrink_to_fit();
  // What is left is being written: go on with the last of it.
  pimpl->current_page_index = pimpl->pages.empty() ? INVALID_TRANSIENT_PAGE_INDEX : pimpl->pages.size() - 1;
  pimpl->next_page_search_index = pimpl->pages.size();
}

void TransientBuffer::reset() {
  pimpl->frame_slot = (pimpl->frame_slot + 1) % TRANSIENT_FRAME_SLOTS;
  // The pages of the slot that comes round have been read by now. One that was not written
  // in its last turn is on its way out: a frame that needed many pages once (a large scene,
  // a burst of uploads) does not keep them for good.
  bool drop = false;
  for (auto& page : pimpl->pages) {
    if (page.frame_slot == pimpl->frame_slot) {
      page.idle_turns = page.offset == 0 ? page.idle_turns + 1 : 0;
      page.offset = 0;
      drop = drop || page.idle_turns > TRANSIENT_PAGE_IDLE_TURNS;
    }
  }
  if (drop) {
    std::erase_if(pimpl->pages, [&](const TransientBufferPrivate::Page& page) {
      return page.frame_slot == pimpl->frame_slot && page.idle_turns > TRANSIENT_PAGE_IDLE_TURNS;
    });
  }
  pimpl->current_page_index = INVALID_TRANSIENT_PAGE_INDEX;
  pimpl->next_page_search_index = 0;
}

struct PipelineKey {
  Arc<Program> program;
  ColorAttachmentDesc color_desc;
  ColorAttachmentDesc color_desc1;
  StencilAttachmentDesc stencil_desc;
  PrimitiveMode primitive_mode;

  auto operator==(const PipelineKey&) const -> bool = default;

  auto matches(const RenderPipelineDesc& desc) const -> bool {
    return program == desc.program && color_desc == desc.color_desc && color_desc1 == desc.color_desc1 &&
           stencil_desc == desc.stencil_desc && primitive_mode == desc.primitive_mode;
  }
};

} // namespace regfx

template<>
struct std::hash<regfx::PipelineKey> {
  auto operator()(const regfx::PipelineKey& key) const noexcept -> size_t {
    // Color state is part of the hash: without it every blend mode of a program lands in the
    // same bucket and lookups degrade to a linear scan of operator==.
    const auto& c = key.color_desc;
    uint64_t color_bits = static_cast<uint64_t>(c.pixel_format) |
                          (static_cast<uint64_t>(key.color_desc1.pixel_format) << 8) |
                          (static_cast<uint64_t>(c.blending_enabled) << 16) |
                          (static_cast<uint64_t>(c.src_color_blend_factor) << 20) |
                          (static_cast<uint64_t>(c.color_blend_op) << 26) |
                          (static_cast<uint64_t>(c.dst_color_blend_factor) << 32) |
                          (static_cast<uint64_t>(c.src_alpha_blend_factor) << 38) |
                          (static_cast<uint64_t>(c.alpha_blend_op) << 44) |
                          (static_cast<uint64_t>(c.dst_alpha_blend_factor) << 50);
    size_t seed = hash<uint64_t> {}(color_bits * 0x9E3779B97F4A7C15ull);
    regfx::hashCombine(seed, hash<const void*> {}(key.program.get()));
    regfx::hashCombine(seed, static_cast<size_t>(key.primitive_mode));
    const auto& s = key.stencil_desc;
    regfx::hashCombine(seed, (static_cast<size_t>(s.pixel_format) << 1) | (s.enabled ? 1u : 0u));
    for (const auto* face : {&s.front, &s.back}) {
      const uint64_t face_bits = static_cast<uint64_t>(face->compare_func) |
                                 (static_cast<uint64_t>(face->stencil_fail_op) << 8) |
                                 (static_cast<uint64_t>(face->depth_fail_op) << 16) |
                                 (static_cast<uint64_t>(face->pass_op) << 24) |
                                 (static_cast<uint64_t>(face->read_mask) << 32) |
                                 (static_cast<uint64_t>(face->write_mask) << 48);
      regfx::hashCombine(seed, hash<uint64_t> {}(face_bits));
    }
    return seed;
  }
};

namespace regfx {

class PipelineCachePrivate {
public:
  Device* device;
  std::unordered_map<PipelineKey, Arc<Pipeline>> cache;
  // Consecutive batches almost always request the same pipeline: skip hashing for repeats.
  const PipelineKey* last_key = nullptr;
  Arc<Pipeline> last_pipeline;

  explicit PipelineCachePrivate(Device* device) : device(device) {}
};

PipelineCache::PipelineCache(Device* device)
    : pimpl(New<PipelineCachePrivate>(heapAlloc(), device)) {}
PipelineCache::~PipelineCache() {
  Delete(heapAlloc(), pimpl);
}

auto PipelineCache::getPipeline(const RenderPipelineDesc& desc) -> const Arc<Pipeline>& {
  if (pimpl->last_key && pimpl->last_key->matches(desc)) return pimpl->last_pipeline;
  PipelineKey key {desc.program, desc.color_desc, desc.color_desc1, desc.stencil_desc, desc.primitive_mode};
  auto it = pimpl->cache.find(key);
  if (it == pimpl->cache.end()) {
    auto pipeline = pimpl->device->createRenderPipeline(desc);
    it = pimpl->cache.emplace(std::move(key), std::move(pipeline)).first;
  }
  // unordered_map nodes are stable, so pointing at the stored key is safe.
  pimpl->last_key = &it->first;
  pimpl->last_pipeline = it->second;
  return it->second;
}

class DrawableSVG : public Drawable {
public:
  ContextPrivate* context = nullptr;
  std::weak_ptr<DrawableCache::Registry> registry;
  std::unique_ptr<lunasvg::Document> document;
  Point size;

  /// The document rasterized for one colour at one size in pixels, in the drawable atlas.
  /// The atlas may have given its room to something else since: `slot` / `generation` tell.
  struct Raster {
    Arc<Picture> picture; // null: could not be made, and is not tried again
    uint64_t item_id = 0;
    uint32_t slot = 0;
    uint32_t generation = 0;
  };
  /// Key: rgb << 32 | width << 16 | height. An icon is drawn at a size or two in a colour
  /// or two; one that is animated leaves a trail of them, which is cut off at MOST_RASTERS.
  std::unordered_map<uint64_t, Raster> rasters;
  static constexpr size_t MOST_RASTERS = 64;

  /// SvgRendering::Paths: the document recorded as paths, one recording per colour (a
  /// document that uses currentColor is laid out anew for each). `paths_failed`: it draws
  /// what has no path form, and is rasterized as with SvgRendering::Raster.
  SvgRendering rendering = SvgRendering::Raster;
  bool paths_failed = false;
  struct Recording {
    uint32_t rgb = 0;
    SvgPaths paths;
  };
  std::vector<Recording> recordings;
  static constexpr size_t MOST_RECORDINGS = 8;

  auto recording(uint32_t current_rgb) -> const SvgPaths* {
    for (const Recording& r : recordings) {
      if (r.rgb == current_rgb) return &r.paths;
    }
    Recording r;
    r.rgb = current_rgb;
    document->forceLayout(current_rgb);
    if (!r.paths.record(*document)) {
      paths_failed = true;
      recordings.clear();
      return nullptr;
    }
    if (recordings.size() >= MOST_RECORDINGS) {
      recordings.erase(recordings.begin());
    }
    recordings.push_back(std::move(r));
    return &recordings.back().paths;
  }

  ~DrawableSVG() override {
    if (auto r = registry.lock()) {
      std::erase(r->live, this);
    }
  }

  auto getSize() const -> Point final {
    return size;
  }

  /// The colour without its alpha as 0xRRGGBBFF.
  static auto opaqueRgba(Color color) -> uint32_t {
    const auto channel = [](float value) { return static_cast<uint32_t>(std::clamp(value, 0.0f, 1.0f) * 255.0f); };
    return (channel(color.r) << 24) | (channel(color.g) << 16) | (channel(color.b) << 8) | 0xFFu;
  }

  auto render(Size scaled_size, uint32_t current_rgb) -> Raster {
    // Apply draw opacity once to the composed SVG, so overlapping elements stay uniform.
    document->forceLayout(current_rgb);
    auto bitmap = document->renderToBitmap(scaled_size.width, scaled_size.height, 0x00000000);
    if (bitmap.isNull()) {
      return {};
    }
    // LunaSVG returns premultiplied ARGB32; TextureFill expects straight RGBA
    // and premultiplies it in the shader.
    bitmap.convertToRGBA();
    const AtlasBitmap pixels {bitmap.data(), static_cast<uint32_t>(bitmap.width()),
                              static_cast<uint32_t>(bitmap.height()), static_cast<uint32_t>(bitmap.stride())};
    DrawableCache& cache = context->drawable_cache;
    Raster raster;
    raster.item_id = cache.next_item_id++;
    const auto entry = cache.color_atlas.addEntry(pixels, raster.item_id, context->getFrameIndex());
    if (!entry) return {};
    raster.slot = entry->slot;
    raster.generation = entry->generation;
    raster.picture = NewResource<Picture>(cache.color_atlas.getPage(entry->page), entry->uv);
    return raster;
  }

  void draw(Canvas& canvas, Point pos, Color current_color) final {
    if (rendering == SvgRendering::Paths && !paths_failed) {
      if (current_color.a <= 0.0f) return;
      if (const SvgPaths* paths = recording(opaqueRgba(current_color))) {
        const Rect bounds = Rect::MakeXYWH(0.0f, 0.0f, size.x, size.y);
        const uint32_t saved = canvas.save();
        canvas.translate(pos.x, pos.y);
        // As the raster is: nothing outside the document's own box.
        canvas.clipRect(bounds);
        // Draw opacity once over the composed document, so overlapping elements stay uniform:
        // in the shapes themselves where none of them overlaps another (most icons), which spares
        // the GPU a pass of its own for every faded icon, in a layer otherwise.
        if (current_color.a >= 1.0f) {
          paths->draw(canvas);
        } else if (!paths->drawFaded(canvas, current_color.a)) {
          canvas.saveLayerAlpha(bounds, current_color.a);
          paths->draw(canvas);
        }
        canvas.restore(saved);
        return;
      }
    }
    // The raster lives in the atlas of the context this drawable was made by, and is of no use to
    // a canvas of another context (another device). A drawable whose context is gone, or whose
    // device was lost, belongs to the context it is drawn with next: it is rasterized again there.
    const Context* canvas_context = canvas.getContext();
    if (!canvas_context) return;
    // The registry tells whether the context is gone, not the pointer: the next context may have
    // been made at the address of the one that was destroyed.
    if (registry.expired() || canvas_context->getPrivate() != context) {
      const std::shared_ptr<DrawableCache::Registry> old_registry = registry.lock();
      if (old_registry && context->getDevice() && !context->getDevice()->isLost()) return;
      if (old_registry) std::erase(old_registry->live, this);
      rasters.clear();
      context = canvas_context->getPrivate();
      registry = context->drawable_cache.registry;
      context->drawable_cache.registry->live.push_back(this);
    }
    Matrix2D transform = canvas.getTransform();
    vec2 scale;
    scale.x = length(vec2(transform.a, transform.b));
    scale.y = length(vec2(transform.c, transform.d));
    Size scaled_size;
    scaled_size.width = static_cast<uint32_t>(ceilf(size.x * scale.x));
    scaled_size.height = static_cast<uint32_t>(ceilf(size.y * scale.y));
    // Larger than an atlas page takes: not drawn (as before, when the atlas turned it down).
    if (scaled_size.width + 2 > Atlas::ATLAS_WIDTH || scaled_size.height + 2 > UINT16_MAX) return;
    const uint32_t current_rgb = opaqueRgba(current_color);
    const uint64_t key = (static_cast<uint64_t>(current_rgb) << 32) | (static_cast<uint64_t>(scaled_size.width) << 16) | scaled_size.height;
    Atlas& atlas = context->drawable_cache.color_atlas;
    auto it = rasters.find(key);
    if (it != rasters.end() && it->second.picture && !atlas.isEntryValid(it->second.slot, it->second.generation, it->second.item_id)) {
      rasters.erase(it);
      it = rasters.end();
    }
    if (it == rasters.end()) {
      if (rasters.size() >= MOST_RASTERS) {
        // Forget those that were drawn neither this frame nor the last: that many variants
        // are the trail of an animation, not a set in use (one that is, stays, however large).
        // The atlas gives their room away when it needs it.
        const uint64_t frame = context->getFrameIndex();
        std::erase_if(rasters, [&](const auto& entry) {
          const Raster& r = entry.second;
          return !r.picture || !atlas.isEntryValid(r.slot, r.generation, r.item_id) || !atlas.usedLately(r.slot, frame);
        });
      }
      it = rasters.emplace(key, render(scaled_size, current_rgb)).first;
    } else if (it->second.picture) {
      atlas.touchEntry(it->second.slot, context->getFrameIndex());
    }
    if (!it->second.picture) return;
    Paint paint;
    paint.color = ColorF(1.0f, 1.0f, 1.0f, current_color.a);
    paint.color_source.fill = TextureFill {it->second.picture};
    canvas.drawRect(paint, Rect::MakeXYWH(pos.x, pos.y, size.x, size.y));
  }
};

ContextPrivate::ContextPrivate(Device* device_in)
    : device(device_in)
    , drawable_cache(device_in)
    , pipeline_cache(device_in)
    , uniform_buffer(device_in, RG_BUFFER_USAGE_UNIFORM, device_in->getMemoryInfo().min_uniform_alignment)
    , vertex_buffer(device_in, RG_BUFFER_USAGE_VERTEX, 16)
    , index_buffer(device_in, RG_BUFFER_USAGE_INDEX, 16)
    , upload_buffer(device_in, RG_BUFFER_USAGE_TRANSFER_SRC, 512) {}

auto Context::Create(Device* device) -> Context* {
  auto* pimpl = New<ContextPrivate>(heapAlloc(), device);
  if (!pimpl) return nullptr;
  auto* context = new Context(pimpl);
  pimpl->owner = context;
  return context;
}

Context::Context(ContextPrivate* pimpl_in) : pimpl(pimpl_in) {}

Context::~Context() {
  // What goes with the context (staging memory, transient pages, textures let go of this
  // frame) may still be read by commands that were submitted: the GPU finishes them first.
  if (pimpl && pimpl->device) {
    if (Queue* queue = pimpl->device->getGraphicsQueue()) {
      queue->waitIdle();
    }
  }
  if (pimpl) {
    // A drawable may outlive its context; its rasters are pages of this context's atlas, on this
    // context's device, which may be about to go too (a device made anew after it was lost).
    for (DrawableSVG* drawable : pimpl->drawable_cache.registry->live) {
      drawable->rasters.clear();
    }
    pimpl->drawable_cache.registry->live.clear();
    // A canvas that is destroyed (or reset) after its context must not hand its path frame
    // back to it, nor encode what it recorded with it.
    std::vector<ContextClient*> clients = std::move(pimpl->clients);
    pimpl->clients.clear();
    for (ContextClient* client : clients) {
      client->contextGone();
    }
  }
  Delete(heapAlloc(), pimpl);
}

static auto getResource(Resources resources, std::string_view res_name) -> std::vector<uint8_t> {
  if (!resources.proc) return {};
  std::vector<uint8_t> data(resources.proc(resources.context, res_name, nullptr));
  if (!data.empty()) {
    resources.proc(resources.context, res_name, data.data());
  }
  return data;
}

/// The directory of prebuilt/ that holds the shaders of the backend, the name rgshader's
/// --target gives it.
static auto getBackendShaderDir(BackendType backend_type) -> std::string_view {
  switch (backend_type) {
    case BackendType::OpenGL: return "gl";
    case BackendType::OpenGLES: return "gles";
    case BackendType::DirectX12: return "d3d12";
    case BackendType::Metal: return "metal";
    case BackendType::Vulkan: return "vulkan";
    case BackendType::WebGPU: return "webgpu";
    default: return {};
  }
}

/// "<backend>/NAME.rgsh", the file of the backend alone, and else NAME.rgsh, a bundle of every
/// backend as the resources of an application made before the split may still have.
static auto getShaderResource(Resources resources, BackendType backend_type, std::string_view res_name) -> std::vector<uint8_t> {
  if (const std::string_view dir = getBackendShaderDir(backend_type); !dir.empty()) {
    std::string name;
    name.reserve(dir.size() + 1 + res_name.size());
    name += dir;
    name += '/';
    name += res_name;
    if (std::vector<uint8_t> data = getResource(resources, name); !data.empty()) return data;
  }
  return getResource(resources, res_name);
}

static auto getBundleTarget(BackendType backend_type) -> std::optional<shader::Target> {
  switch (backend_type) {
    case BackendType::OpenGL: return shader::Target::OpenGL;
    case BackendType::OpenGLES: return shader::Target::OpenGLES3;
    case BackendType::DirectX12: return shader::Target::D3D12;
    case BackendType::Metal: return shader::Target::MetalMac;
    case BackendType::Vulkan: return shader::Target::Vulkan;
    case BackendType::WebGPU: return shader::Target::WebGPU;
    default: return std::nullopt;
  }
}

/// A shader resource and the stage in it that is for the backend of the device.
struct LoadedStage {
  std::vector<uint8_t> data; // what `stage` views
  std::optional<shader::Stage> stage;

  explicit operator bool() const { return stage.has_value(); }
  auto operator->() const -> const shader::Stage* { return &*stage; }

  auto code() const -> ByteView { return {stage->code.data(), stage->code.size()}; }
  auto entrypoint() const -> std::string_view { return stage->entrypoint; }
};

/// Empty when the resource is missing or malformed, or has nothing for the backend.
/// A resource that is there and cannot be used is reported; one that is missing is not (some
/// programs are optional).
/// loadStage from the bytes of the resource.
static auto parseStage(std::vector<uint8_t> data, const ErrorCallback& error_callback, BackendType backend_type, std::string_view res_name,
                       shader::ShaderStage expected) -> LoadedStage {
  const auto fail = [&](std::string_view why) {
    if (error_callback.proc) {
      std::string message = "regfx: shader resource '";
      message += res_name;
      message += "' ";
      message += why;
      error_callback.proc(error_callback.context, message);
    }
  };
  LoadedStage loaded;
  loaded.data = std::move(data);
  if (loaded.data.empty()) return loaded;
  std::optional<shader::Bundle> bundle = shader::readBundle(loaded.data);
  if (!bundle) {
    fail("is not a shader bundle (truncated, corrupt or of an older rgshader)");
    return loaded;
  }
  const std::optional<shader::Target> target = getBundleTarget(backend_type);
  std::optional<shader::Stage>* stage = target ? &shader::stageOf(*bundle, *target) : nullptr;
  if (!stage || !*stage || (*stage)->code.empty() || (*stage)->entrypoint.empty()) {
    fail("has no shader for the backend of the device");
    return loaded;
  }
  if ((*stage)->stage != expected) {
    fail("holds a shader of another stage");
    return loaded;
  }
  loaded.stage = std::move(*stage);
  return loaded;
}

static auto loadStage(Resources resources, const ErrorCallback& error_callback, BackendType backend_type, std::string_view res_name,
                      shader::ShaderStage expected) -> LoadedStage {
  return parseStage(getShaderResource(resources, backend_type, res_name), error_callback, backend_type, res_name, expected);
}

using StageBindings = StaticVector<Binding, 16>;

/// False when the stages have more bindings between them than a layout takes.
static auto appendStageBindings(StageBindings& bindings, const shader::Stage& stage, ShaderVisibility visibility) -> bool {
  const auto append = [&](const std::vector<shader::Resource>& items, BindingType type) {
    for (const shader::Resource& item : items) {
      if (bindings.size() == bindings.capacity()) return false;
      // (The number indexes the binding tables of the backends, which have 32 slots.)
      if (item.binding >= 32) return false;
      Binding binding;
      binding.binding = static_cast<uint8_t>(item.binding);
      binding.type = type;
      binding.visibility = visibility;
      binding.size = item.size;
      binding.name = item.name;
      bindings.emplace_back(binding);
    }
    return true;
  };
  return append(stage.textures, BindingType::CombinedImageSampler) &&
         append(stage.uniforms, BindingType::UniformBuffer) &&
         append(stage.storage_buffers, BindingType::StorageBuffer);
}

static auto buildRenderProgram(Device* device, const ErrorCallback& error_callback, const LoadedStage& vertex, const LoadedStage& fragment,
                               std::string_view label) -> Arc<Program> {
  if (!vertex || !fragment) return nullptr;

  // In the order of shader::InputFormat.
  static constexpr VertexFormat VERTEX_FORMATS[] = {
    VertexFormat::Float, VertexFormat::Float2, VertexFormat::Float3, VertexFormat::Float4,
    VertexFormat::Int,   VertexFormat::Int2,   VertexFormat::Int3,   VertexFormat::Int4,
    VertexFormat::UInt,  VertexFormat::UInt2,  VertexFormat::UInt3,  VertexFormat::UInt4,
  };
  static_assert(std::size(VERTEX_FORMATS) == shader::INPUT_FORMAT_COUNT);

  StaticVector<VertexAttribute, 16> attributes;
  if (vertex->attributes.size() > attributes.capacity()) return nullptr;
  for (const shader::VertexAttribute& attr : vertex->attributes) {
    // (A location is an attribute index of the backends: Metal has 31 of them.)
    if (attr.location >= 31) return nullptr;
    const VertexBinding binding = attr.binding == shader::VertexBinding::Instance ? VertexBinding::Instance : VertexBinding::Geometry;
    attributes.emplace_back(attr.location, VERTEX_FORMATS[static_cast<size_t>(attr.format)], attr.offset, attr.normalized, binding);
  }

  StageBindings bindings;
  if (!appendStageBindings(bindings, *vertex.stage, ShaderVisibility::VERTEX) ||
      !appendStageBindings(bindings, *fragment.stage, ShaderVisibility::FRAGMENT)) {
    return nullptr;
  }

  RenderProgramDesc desc;
  desc.vertex_code = vertex.code();
  desc.fragment_code = fragment.code();
  desc.vertex_entrypoint = vertex.entrypoint();
  desc.fragment_entrypoint = fragment.entrypoint();
  desc.label = label;
  desc.layout.geometry_stride = vertex->geometry_stride;
  desc.layout.instance_stride = vertex->instance_stride;
  desc.layout.attributes = attributes;
  desc.layout.bindings = bindings;
  return device->createRenderProgram(desc, error_callback);
}

auto ContextPrivate::createRenderProgram(Resources resources, ErrorCallback error_callback, std::string_view vert_name, std::string_view frag_name, std::string_view label) -> Arc<Program> {
  const LoadedStage vertex = loadStage(resources, error_callback, device->getBackendType(), vert_name, shader::ShaderStage::Vertex);
  const LoadedStage fragment = loadStage(resources, error_callback, device->getBackendType(), frag_name, shader::ShaderStage::Fragment);
  return buildRenderProgram(device, error_callback, vertex, fragment, label);
}

auto ContextPrivate::createFilterProgram(Resources resources, ErrorCallback error_callback, std::string_view frag_name) -> Arc<FilterProgram> {
  if (fx_runtime_vert.empty()) return nullptr;
  const BackendType backend = device->getBackendType();
  const LoadedStage fragment = loadStage(resources, error_callback, backend, frag_name, shader::ShaderStage::Fragment);
  if (!fragment) return nullptr;
  const auto fail = [&](std::string_view why) -> Arc<FilterProgram> {
    if (error_callback.proc) {
      std::string message = "regfx: filter shader '";
      message += frag_name;
      message += "' ";
      message += why;
      error_callback.proc(error_callback.context, message);
    }
    return nullptr;
  };

  // What include/regfx/shaders/filter.hlsl declares, and nothing else.
  uint32_t uniform_size = 0;
  for (const shader::Resource& u : fragment->uniforms) {
    if (u.binding != fx::Fragment_UBO || u.size < sizeof(fx::RuntimeUBO)) {
      return fail("has a constant buffer that is not the FragmentUBO of regfx/shaders/filter.hlsl");
    }
    uniform_size = u.size - static_cast<uint32_t>(sizeof(fx::RuntimeUBO));
  }
  if (fragment->uniforms.size() > 1) return fail("has more than one constant buffer");
  uint32_t input_mask = 0;
  for (const shader::Resource& t : fragment->textures) {
    if (t.binding < fx::s_input0 || t.binding >= fx::s_input0 + fx::RUNTIME_INPUTS) {
      return fail("has a texture that is not one of the inputs of regfx/shaders/filter.hlsl");
    }
    input_mask |= 1u << (t.binding - fx::s_input0);
  }
  if (!fragment->storage_buffers.empty()) return fail("has storage buffers");

  const LoadedStage vertex = parseStage(fx_runtime_vert, error_callback, backend, "fx_runtime.vert.rgsh", shader::ShaderStage::Vertex);
  Arc<Program> program = buildRenderProgram(device, error_callback, vertex, fragment, frag_name);
  if (!program) return nullptr;
  auto* p = new FilterProgramPrivate();
  p->program = std::move(program);
  p->uniform_size = uniform_size;
  p->input_mask = input_mask;
  return std::make_shared<FilterProgram>(p);
}

auto ContextPrivate::createComputeProgram(Resources resources, ErrorCallback error_callback, std::string_view compute_name, std::string_view label) -> Arc<Program> {
  const LoadedStage compute = loadStage(resources, error_callback, device->getBackendType(), compute_name, shader::ShaderStage::Compute);
  if (!compute) return nullptr;

  StageBindings bindings;
  if (!appendStageBindings(bindings, *compute.stage, ShaderVisibility::COMPUTE)) return nullptr;

  ComputeProgramDesc desc;
  desc.compute_code = compute.code();
  desc.compute_entrypoint = compute.entrypoint();
  desc.label = label;
  desc.layout.bindings = bindings;
  desc.local_size[0] = compute->local_size[0];
  desc.local_size[1] = compute->local_size[1];
  desc.local_size[2] = compute->local_size[2];
  return device->createComputeProgram(desc, error_callback);
}

auto ContextPrivate::createObjects(Resources resources, ErrorCallback error_callback) -> bool {
  font_alpha = createRenderProgram(resources, error_callback, "font_alpha.vert.rgsh", "font_alpha.frag.rgsh", "font_alpha");
  sdf_color = createRenderProgram(resources, error_callback, "sdf_color.vert.rgsh", "sdf_color.frag.rgsh", "sdf_color");
  if (device->getFeatures().dual_source_blending) {
    // Optional: without it the coverage-sensitive blend modes go through two layers instead.
    sdf_color_ds = createRenderProgram(resources, error_callback, "sdf_color.vert.rgsh", "sdf_color_ds.frag.rgsh", "sdf_color_ds");
  }
  // Optional so that resource bundles made before it keep working: a fill and the border drawn
  // over it are then two shapes.
  sdf_border = createRenderProgram(resources, error_callback, "sdf_border.vert.rgsh", "sdf_border.frag.rgsh", "sdf_border");
  sdf_texture = createRenderProgram(resources, error_callback, "sdf_texture.vert.rgsh", "sdf_texture.frag.rgsh", "sdf_texture");
  image = createRenderProgram(resources, error_callback, "image.vert.rgsh", "image.frag.rgsh", "image");
  image_plain = createRenderProgram(resources, error_callback, "image.vert.rgsh", "image_plain.frag.rgsh", "image_plain");
  shadow = createRenderProgram(resources, error_callback, "shadow.vert.rgsh", "shadow.frag.rgsh", "shadow");
  fx_blur = createRenderProgram(resources, error_callback, "fx.vert.rgsh", "fx_blur.frag.rgsh", "fx_blur");
  fx_morph = createRenderProgram(resources, error_callback, "fx.vert.rgsh", "fx_morph.frag.rgsh", "fx_morph");
  fx_effect = createRenderProgram(resources, error_callback, "fx.vert.rgsh", "fx_effect.frag.rgsh", "fx_effect");
  // Only for createFilterProgram; optional so that resource bundles made before it keep working.
  fx_runtime_vert = getShaderResource(resources, device->getBackendType(), "fx_runtime.vert.rgsh");
  // Optional so that resource bundles made before the path rasterizer keep working.
  path = createRenderProgram(resources, error_callback, "path.vert.rgsh", "path.frag.rgsh", "path");
  if (path && device->getFeatures().dual_source_blending) {
    path_ds = createRenderProgram(resources, error_callback, "path.vert.rgsh", "path_ds.frag.rgsh", "path_ds");
  }

  static constexpr std::array POSITIVE_QUAD_VERTS = {
    vec2 {0.0f, 0.0f},
    vec2 {0.0f, 1.0f},
    vec2 {1.0f, 0.0f},
    vec2 {1.0f, 1.0f},
  };
  static constexpr std::array<uint16_t, 6> POSITIVE_QUAD_INDS = {0, 1, 2, 2, 1, 3};
  const ByteView quad_verts = bytesOf(POSITIVE_QUAD_VERTS);
  const ByteView quad_inds = bytesOf(POSITIVE_QUAD_INDS);

  // two buffers: WebGL does not let a buffer hold both vertices and indices
  BufferDesc desc;
  desc.size = quad_verts.size();
  desc.usage = RG_BUFFER_USAGE_VERTEX;
  if (auto buffer = device->createBuffer(std::move(desc))) {
    buffer->copyHostBuffer(0, quad_verts);
    positive_quad_verts = BufferView {buffer, Range {0, quad_verts.size()}};
  }
  BufferDesc index_desc;
  index_desc.size = quad_inds.size();
  index_desc.usage = RG_BUFFER_USAGE_INDEX;
  if (auto buffer = device->createBuffer(std::move(index_desc))) {
    buffer->copyHostBuffer(0, quad_inds);
    positive_quad_inds = BufferView {buffer, Range {0, quad_inds.size()}};
  }

  TextureDesc dummy_desc;
  dummy_desc.size = {1, 1};
  dummy_desc.pixel_format = PixelFormat::R8G8B8A8Unorm;
  dummy_desc.usage = RG_TEXTURE_USAGE_SHADER_READ;
  dummy_desc.label = "DummyWhite";
  static constexpr uint8_t WHITE[4] = {255, 255, 255, 255};
  dummy_texture = createTexture(dummy_desc, WHITE);

  TextureDesc edge_desc;
  edge_desc.size = {3, 1};
  edge_desc.pixel_format = PixelFormat::R8Unorm;
  edge_desc.usage = RG_TEXTURE_USAGE_SHADER_READ;
  edge_desc.label = "SimpleEdgeMask";
  static constexpr uint8_t EDGE[3] = {255, 255, 0};
  simple_edge_mask = createTexture(edge_desc, EDGE);

  return font_alpha && sdf_color &&
         sdf_texture && image && shadow && fx_blur && fx_morph &&
         fx_effect && positive_quad_verts.buffer && positive_quad_inds.buffer && dummy_texture &&
         simple_edge_mask;
}

auto ContextPrivate::createTexture(TextureDesc desc, ByteView pixels) -> Arc<Texture> {
  Arc<Texture> tex = device->createTexture(desc);
  if (!tex) return nullptr;
  uploadTexture(tex.get(), pixels);
  return tex;
}

void ContextPrivate::uploadTexture(Texture* texture, ByteView pixels) {
  if (!texture) return;
  uploadTextureRegion(texture, 0, 0, texture->getDesc().size, pixels);
}

/// The last of a pool of objects to use again, null when it is empty.
template<class T>
static auto takeLast(std::vector<Arc<T>>& pool) -> Arc<T> {
  if (pool.empty()) return nullptr;
  Arc<T> last = std::move(pool.back());
  pool.pop_back();
  return last;
}

void ContextPrivate::uploadTextureRegion(Texture* texture, uint32_t x, uint32_t y, Size size, ByteView pixels, uint32_t src_pitch, CommandBuffer* cmd, Fence* fence) {
  if (!texture || pixels.empty()) return;
  RG_TRACE_SCOPE("regfx::Context::uploadTextureRegion");

  const size_t pixel_size = bytesPerPixel(texture->getDesc().pixel_format);
  if (pixel_size == 0 || size.width == 0 || size.height == 0) return;
  const size_t row_size = static_cast<size_t>(size.width) * pixel_size;
  const size_t src_row_size = src_pitch > 0 ? src_pitch : row_size;
  // The last row need not be padded to the pitch.
  if (src_row_size < row_size || pixels.size() < (static_cast<size_t>(size.height) - 1) * src_row_size + row_size) return;

  // D3D12 and WebGPU read rows at their own pitch, the other backends tightly packed ones.
  const size_t upload_row_size = alignUp(row_size, uploadRowAlignment(*device));
  const size_t upload_size = upload_row_size * size.height;

  BufferDesc buffer_desc;
  buffer_desc.size = upload_size;
  buffer_desc.usage = RG_BUFFER_USAGE_TRANSFER_SRC;
  buffer_desc.mode = StorageMode::HostVisible;
  buffer_desc.label = "TextureUpload";
  Arc<Buffer> buffer = device->createBuffer(buffer_desc);
  if (!buffer) return;
  if (upload_row_size == src_row_size) {
    buffer->copyHostBuffer(0, pixels.first(std::min(pixels.size(), upload_size)));
  } else {
    std::vector<uint8_t> repacked(upload_size, 0);
    for (uint32_t row = 0; row < size.height; ++row) {
      std::memcpy(repacked.data() + row * upload_row_size, pixels.data() + row * src_row_size, row_size);
    }
    buffer->copyHostBuffer(0, repacked);
  }

  const auto record = [&](CommandBuffer* commands) {
    auto* blit_pass = commands->beginBlitPass();
    blit_pass->copyBufferToTexture(BufferView {buffer, Range {0, upload_size}},
                                   DynamicCast<Texture>(texture->shared_from_this()), x, y, size);
    commands->endBlitPass(blit_pass);
  };

  if (cmd) {
    // The caller submits. The staging buffer is kept until its fence is signaled; without
    // one nothing tells when the copy has run, and the buffer goes with the frame.
    record(cmd);
    if (fence) {
      uploads.push_back({std::move(buffer), nullptr, DynamicCast<Fence>(fence->shared_from_this())});
    } else {
      deferRelease(std::move(buffer));
    }
    return;
  }

  Arc<Fence> own_fence = takeLast(unused_fences);
  if (!own_fence) {
    own_fence = device->createFence();
  }
  Arc<CommandBuffer> own_commands = takeLast(unused_buffers);
  if (!own_commands) {
    own_commands = device->createCommandBuffer();
  }
  if (!own_fence || !own_commands) return;
  own_commands->begin();
  record(own_commands.get());
  own_commands->end();
  device->getGraphicsQueue()->submit(own_commands.get(), own_fence.get());
  uploads.push_back({std::move(buffer), std::move(own_commands), std::move(own_fence)});
}

auto Context::createPicture(Arc<Texture> texture, UV uv) -> Arc<Picture> {
  if (!texture) return nullptr;
  return NewResource<Picture>(std::move(texture), uv);
}

auto Context::prepareImage(const Arc<Image>& image) -> bool {
  if (!image) return false;
  return image->getPrivate()->prepare(pimpl, image) != nullptr;
}

auto Context::prepareImageTexture(const Arc<Image>& image) -> Arc<Texture> {
  if (!image) return nullptr;
  return image->getPrivate()->prepare(pimpl, image);
}

auto ContextPrivate::createSvg(std::string_view svg_document) -> Arc<Drawable> {
  return createSvg(svg_document, svg_rendering);
}

auto ContextPrivate::createSvg(std::string_view svg_document, SvgRendering rendering) -> Arc<Drawable> {
  auto document = lunasvg::Document::loadFromData(svg_document.data(), svg_document.size());
  if (!document) return {};
  auto drawable = NewResource<DrawableSVG>();
  drawable->context = this;
  drawable->registry = drawable_cache.registry;
  drawable_cache.registry->live.push_back(drawable.get());
  drawable->document = std::move(document);
  drawable->rendering = rendering;
  drawable->size.x = drawable->document->width();
  drawable->size.y = drawable->document->height();
  return drawable;
}

auto ContextPrivate::getSampler(FilterMode mode) -> Arc<Sampler> {
  const size_t index = static_cast<size_t>(mode);
  if (index < std::size(filter_samplers) && filter_samplers[index]) return filter_samplers[index];
  Arc<Sampler> sampler = getSampler(SamplerDesc {
    .min_filter = mode,
    .mag_filter = mode,
  });
  if (index < std::size(filter_samplers)) {
    filter_samplers[index] = sampler;
  }
  return sampler;
}

auto ContextPrivate::getSampler(const SamplerDesc& desc) -> Arc<Sampler> {
  const uint32_t bits = static_cast<uint32_t>(desc.min_filter) | (static_cast<uint32_t>(desc.mag_filter) << 2) |
                        (static_cast<uint32_t>(desc.mipmap_mode) << 4) | (static_cast<uint32_t>(desc.wrap_s) << 6) |
                        (static_cast<uint32_t>(desc.wrap_t) << 8) | (static_cast<uint32_t>(desc.wrap_r) << 10);
  auto it = samplers.find(bits);
  if (it != samplers.end()) return it->second;
  SamplerDesc d = desc;
  d.label = "CachedSampler";
  auto sampler = device->createSampler(d);
  samplers.emplace(bits, sampler);
  return sampler;
}

static auto bucketDimension(uint32_t v) -> uint32_t {
  if (v <= 64) {
    uint32_t p = 16;
    while (p < v) {
      p <<= 1;
    }
    return p;
  }
  return (v + 63) / 64 * 64;
}

static auto textureBytes(const TextureDesc& desc) -> size_t {
  return static_cast<size_t>(desc.size.width) * desc.size.height * bytesPerPixel(desc.pixel_format);
}

auto TexturePool::acquire(Device* device, const Request& request, uint64_t frame) -> Arc<Texture> {
  if (request.size.width == 0 || request.size.height == 0) return nullptr;
  const Size bucket = request.exact
      ? request.size
      : Size {bucketDimension(request.size.width), bucketDimension(request.size.height)};

  // Best fit among the idle textures: same format and usage, large enough, smallest area.
  size_t best = SIZE_MAX;
  uint64_t best_area = UINT64_MAX;
  for (size_t i = 0; i < idle.size(); i++) {
    // A texture released this frame may still be referenced by commands already recorded.
    if (idle[i].last_used >= frame) continue;
    const TextureDesc& d = idle[i].texture->getDesc();
    if (d.pixel_format != request.format || d.usage != request.usage) continue;
    if (request.exact) {
      if (d.size.width != request.size.width || d.size.height != request.size.height) continue;
    } else {
      if (d.size.width < request.size.width || d.size.height < request.size.height) continue;
      // Do not hand out wildly oversized textures (memory + clear cost).
      if (d.size.width > bucket.width * 2 || d.size.height > bucket.height * 2) continue;
    }
    const uint64_t area = static_cast<uint64_t>(d.size.width) * d.size.height;
    if (area < best_area) {
      best_area = area;
      best = i;
    }
  }
  if (best != SIZE_MAX) {
    Arc<Texture> tex = std::move(idle[best].texture);
    idle_bytes -= std::min(idle_bytes, idle[best].bytes);
    idle.erase(idle.begin() + static_cast<ptrdiff_t>(best));
    return tex;
  }

  TextureDesc desc;
  desc.size = bucket;
  desc.pixel_format = request.format;
  desc.usage = request.usage;
  desc.optimized_clear_color = request.optimized_clear_color;
  desc.label = request.label;
  Arc<Texture> tex = device->createTexture(desc);
  if (!tex && !idle.empty()) {
    // Out of memory: drop the idle textures (all of them belong to an earlier frame, whose GPU
    // work was ordered before ours) and retry once.
    clear();
    tex = device->createTexture(desc);
  }
  return tex;
}

void TexturePool::release(Arc<Texture> texture, uint64_t frame) {
  if (!texture) return;
  const size_t bytes = textureBytes(texture->getDesc());
  idle_bytes += bytes;
  idle.push_back({std::move(texture), frame, bytes});
}

void TexturePool::trim(uint64_t frame) {
  // Idle textures are freed after a short while (frames in flight are long done by then), and
  // the pool is bounded by memory: an animated layer (e.g. a card sliding off-screen) asks for
  // a new size every frame, so without a budget the pool would grow all frame long.
  constexpr uint64_t MAX_IDLE_FRAMES = 30;
  constexpr size_t IDLE_BUDGET = 96u << 20; // 96 MiB

  std::erase_if(idle, [&](const Idle& entry) {
    if (frame - entry.last_used <= MAX_IDLE_FRAMES) return false;
    idle_bytes -= std::min(idle_bytes, entry.bytes);
    return true;
  });
  if (idle_bytes <= IDLE_BUDGET) return;
  // Over budget: drop the least recently used first.
  std::stable_sort(idle.begin(), idle.end(), [](const Idle& a, const Idle& b) {
    return a.last_used < b.last_used;
  });
  auto it = idle.begin();
  while (it != idle.end() && idle_bytes > IDLE_BUDGET) {
    idle_bytes -= std::min(idle_bytes, it->bytes);
    ++it;
  }
  idle.erase(idle.begin(), it);
}

auto ContextPrivate::acquireTransientTarget(Size size, PixelFormat format) -> Arc<Texture> {
  TexturePool::Request request;
  request.size = size;
  request.format = format;
  request.usage = RG_TEXTURE_USAGE_RENDER_TARGET | RG_TEXTURE_USAGE_SHADER_READ;
  request.optimized_clear_color = Color {0, 0, 0, 0};
  request.label = "CanvasLayer";
  Arc<Texture> tex = texture_pool.acquire(device, request, pool_frame);
  if (!tex) return nullptr;
  used_targets.push_back(tex);
  return tex;
}

auto ContextPrivate::acquireRetainedTexture(const TexturePool::Request& request) -> Arc<Texture> {
  return texture_pool.acquire(device, request, pool_frame);
}

void ContextPrivate::releaseTexture(Arc<Texture> texture) {
  texture_pool.release(std::move(texture), pool_frame);
}

void ContextPrivate::deferRelease(Arc<Resource> resource) {
  if (resource) {
    garbage[garbage_slot].push_back(std::move(resource));
  }
}

auto ContextPrivate::acquireStaging(size_t size) -> BufferView {
  if (size == 0) return {};
  constexpr size_t ALIGNMENT = 512;
  // A buffer is made for more than what asked for it, so that the uploads of a burst share a
  // few: the first of a frame is small (one icon does not cost megabytes for the two seconds
  // an idle buffer is kept), each further one twice the one before.
  constexpr size_t FIRST_CHUNK = 256u << 10;
  constexpr size_t LARGEST_CHUNK = 8u << 20;
  std::vector<Staging>& busy = staging_busy[garbage_slot];
  // The buffer the last upload of this frame was cut from, while there is room in it.
  if (!busy.empty()) {
    Staging& last = busy.back();
    const size_t offset = alignUp(last.used, ALIGNMENT);
    if (offset + size <= last.size) {
      last.used = offset + size;
      return BufferView {last.buffer, Range {offset, size}};
    }
  }
  // Else the tightest idle one that holds it, else a new one.
  size_t best = staging_idle.size();
  for (size_t i = 0; i < staging_idle.size(); i++) {
    if (staging_idle[i].size < size) continue;
    if (best == staging_idle.size() || staging_idle[i].size < staging_idle[best].size) {
      best = i;
    }
  }
  Staging staging;
  if (best < staging_idle.size()) {
    staging = std::move(staging_idle[best]);
    staging_idle.erase(staging_idle.begin() + static_cast<ptrdiff_t>(best));
  } else {
    const size_t chunk = busy.empty() ? FIRST_CHUNK : std::clamp(busy.back().size * 2, FIRST_CHUNK, LARGEST_CHUNK);
    BufferDesc desc;
    desc.size = std::max(chunk, alignUp(size, ALIGNMENT));
    desc.usage = RG_BUFFER_USAGE_TRANSFER_SRC;
    desc.mode = StorageMode::HostVisible;
    desc.label = "UploadStaging";
    staging.size = desc.size;
    staging.buffer = device->createBuffer(std::move(desc));
    if (!staging.buffer) return {};
  }
  staging.used = size;
  staging.last_used = pool_frame;
  busy.push_back(std::move(staging));
  return BufferView {busy.back().buffer, Range {0, size}};
}

auto ContextPrivate::stageUpload(std::span<const uint8_t> bytes) -> BufferView {
  constexpr size_t ALIGNMENT = 512; // what D3D12 places a texture copy at
  constexpr size_t LARGEST = 256u << 10;
  if (bytes.size() <= LARGEST) return upload_buffer.emplace(bytes, ALIGNMENT);
  BufferView view = acquireStaging(bytes.size());
  if (view.buffer) {
    view.buffer->copyHostBuffer(view.range.offset, bytes);
  }
  return view;
}

void ContextPrivate::scheduleImageUpload(Arc<Image> image) {
  if (image) {
    pending_images.push_back(std::move(image));
  }
}

void ContextPrivate::processEvents() {
  std::erase_if(uploads, [this](const AsyncUpload& upload) {
    if (!upload.fence->isSignaled()) return false;
    // Our own command buffer and fence are used again; a caller's are the caller's.
    if (upload.cmd_buffer) {
      upload.cmd_buffer->reset();
      upload.fence->reset();
      unused_buffers.push_back(upload.cmd_buffer);
      unused_fences.push_back(upload.fence);
    }
    return true;
  });
}

void ContextPrivate::uploadDirty(CommandBuffer* command_encoder) {
  auto* blit_pass = command_encoder->beginBlitPass();
  // New atlas entries are copied from transient memory of this frame.
  const Atlas::Stage stage = [this](std::span<const uint8_t> bytes) { return stageUpload(bytes); };
  if (font_manager) {
    FontManagerInternal::uploadDirty(*font_manager, blit_pass, stage, [this](Arc<Texture> page) { deferRelease(std::move(page)); });
  }
  drawable_cache.color_atlas.uploadDirty(blit_pass, stage);
  gradient_cache.upload(this, blit_pass);
  // Between recordings (see Atlas::trim). The drawables hold pictures of the pages: if the
  // atlas started over, they let go of them, or the old pages would stay for as long as a
  // drawable that is not drawn any more does.
  if (drawable_cache.color_atlas.trim(pool_frame)) {
    for (DrawableSVG* drawable : drawable_cache.registry->live) {
      drawable->rasters.clear();
    }
    for (Arc<Texture>& page : drawable_cache.color_atlas.takeRetired()) {
      deferRelease(std::move(page));
    }
  }
  // Images whose level 0 alone was uploaded: their mips are rendered, which is not something
  // a blit pass does.
  std::vector<Arc<Image>> need_mips;
  if (!pending_images.empty()) {
    std::vector<Arc<Image>> images;
    images.swap(pending_images);
    for (auto& image : images) {
      // Let go of before its frame came: this list holds the last reference to the image and
      // to its pixels, and nothing holds its texture either, so nothing will draw it. A draw
      // recorded before the image was let go of holds the texture, not the image, and has to
      // find the pixels in it; so does another orientation of the same pixels, which shares
      // the texture and counts on this upload, having seen it scheduled.
      ImagePrivate* ip = image->getPrivate();
      if (image.use_count() == 1 && ip->shared.use_count() == 1 && (!ip->shared->texture || ip->shared->texture.use_count() == 1)) continue;
      if (image->getPrivate()->upload(this, blit_pass)) {
        need_mips.push_back(std::move(image));
      }
    }
  }
  command_encoder->endBlitPass(blit_pass);
  if (!need_mips.empty()) {
    ImageMipTargets targets;
    for (const auto& image : need_mips) {
      image->getPrivate()->buildMipsOnGpu(this, command_encoder, targets);
    }
  }
}

void ContextPrivate::resetTransientsBuffers() {
  uniform_buffer.reset();
  vertex_buffer.reset();
  index_buffer.reset();
  upload_buffer.reset();

  garbage_slot = static_cast<uint8_t>((garbage_slot + 1) % TRANSIENT_FRAME_SLOTS);
  garbage[garbage_slot].clear();

  // Staging buffers of the frame that slot held are read by now. They wait for the next
  // burst of images, but not for long and not without bound: a window that has shown its
  // pictures does not keep the memory they were uploaded through.
  for (Staging& staging : staging_busy[garbage_slot]) {
    staging_idle.push_back(std::move(staging));
  }
  staging_busy[garbage_slot].clear();
  if (!staging_idle.empty()) {
    constexpr uint64_t MAX_IDLE_FRAMES = 120;
    constexpr size_t IDLE_BUDGET = 64u << 20;
    std::erase_if(staging_idle, [&](const Staging& staging) { return pool_frame - staging.last_used > MAX_IDLE_FRAMES; });
    size_t idle_bytes = 0;
    for (const Staging& staging : staging_idle) {
      idle_bytes += staging.size;
    }
    // Over budget: the oldest go first (they are at the front, buffers return in order).
    size_t drop = 0;
    while (drop < staging_idle.size() && idle_bytes > IDLE_BUDGET) {
      idle_bytes -= staging_idle[drop++].size;
    }
    staging_idle.erase(staging_idle.begin(), staging_idle.begin() + static_cast<ptrdiff_t>(drop));
  }

  for (auto& tex : used_targets) {
    texture_pool.release(std::move(tex), pool_frame);
  }
  used_targets.clear();
  purgeReducedImages(false);
  pool_frame++;
  texture_pool.trim(pool_frame);
  path_store.maintain(this, path_frame, pool_frame);
}

// ---------------------------------------------------------------------------------------------
// Gradient ramps
// ---------------------------------------------------------------------------------------------

auto GradientCache::rampOf(uint32_t row) const -> GradientRamp {
  GradientRamp ramp;
  ramp.texture = texture;
  // Texel i holds t = i / (RAMP_WIDTH - 1): t = 0 and t = 1 are the centres of the end texels.
  const float w = static_cast<float>(RAMP_WIDTH);
  ramp.uv = {(w - 1.0f) / w, 0.5f / w, (static_cast<float>(row) + 0.5f) / static_cast<float>(rows), 0.0f};
  return ramp;
}

auto GradientCache::get(ContextPrivate* context, std::span<const Color> colors, const float* offsets) -> GradientRamp {
  const size_t n = colors.size();
  if (n == 0) return {};
  const uint64_t frame = context->getFrameIndex();

  key.clear();
  key.push_back(offsets ? static_cast<float>(n) : -static_cast<float>(n));
  if (offsets) {
    key.insert(key.end(), offsets, offsets + n);
  }
  for (const Color& c : colors) {
    key.insert(key.end(), {c.r, c.g, c.b, c.a});
  }
  const auto same = [&](const Entry& e) {
    return e.key.size() == key.size() && std::memcmp(e.key.data(), key.data(), key.size() * sizeof(float)) == 0;
  };
  if (last_row < entries.size() && same(entries[last_row])) {
    entries[last_row].last_used = frame;
    return rampOf(last_row);
  }
  uint64_t hash = 0xCBF29CE484222325ull;
  for (const float f : key) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    hash = (hash ^ bits) * 0x100000001B3ull;
  }
  const auto range = by_hash.equal_range(hash);
  for (auto it = range.first; it != range.second; ++it) {
    if (same(entries[it->second])) {
      last_row = it->second;
      entries[last_row].last_used = frame;
      return rampOf(last_row);
    }
  }

  // A row for it: a new one, the one that was not drawn from the longest, or a larger texture.
  uint32_t row = UINT32_MAX;
  if (entries.size() < rows) {
    row = static_cast<uint32_t>(entries.size());
    entries.emplace_back();
  } else {
    uint64_t oldest = frame; // rows of this frame are being drawn from
    for (uint32_t i = 0; i < entries.size(); i++) {
      if (entries[i].last_used < oldest) {
        oldest = entries[i].last_used;
        row = i;
      }
    }
    if (row != UINT32_MAX) {
      uint64_t old_hash = 0xCBF29CE484222325ull;
      for (const float f : entries[row].key) {
        uint32_t bits;
        std::memcpy(&bits, &f, sizeof(bits));
        old_hash = (old_hash ^ bits) * 0x100000001B3ull;
      }
      const auto old_range = by_hash.equal_range(old_hash);
      for (auto it = old_range.first; it != old_range.second; ++it) {
        if (it->second == row) {
          by_hash.erase(it);
          break;
        }
      }
    }
  }
  if (row == UINT32_MAX) {
    if (rows >= MAX_ROWS) return {};
    TextureDesc desc;
    desc.size = {RAMP_WIDTH, rows == 0 ? FIRST_ROWS : rows * 2};
    desc.pixel_format = PixelFormat::R16G16B16A16Float;
    desc.usage = RG_TEXTURE_USAGE_SHADER_READ;
    desc.label = "GradientRamps";
    Arc<Texture> larger = context->getDevice()->createTexture(desc);
    if (!larger) return {};
    // What was recorded draws from the old texture (and its rows that still wait for their
    // upload go there); the gradients of the next frames find their way into the new one.
    if (texture) {
      context->deferRelease(std::move(texture));
    }
    texture = std::move(larger);
    rows = desc.size.height;
    entries.clear();
    by_hash.clear();
    row = 0;
    entries.emplace_back();
  }

  Entry& entry = entries[row];
  entry.key = key;
  entry.last_used = frame;
  by_hash.emplace(hash, row);
  last_row = row;

  // The ramp: unpremultiplied colors, interpolated between the stops around each texel.
  Pending& p = pending.emplace_back();
  p.texture = texture;
  p.row = row;
  p.texels.resize(RAMP_WIDTH * 4);
  size_t stop = 0; // the last stop at or before t
  const auto offsetOf = [&](size_t i) {
    return offsets ? offsets[i] : (n > 1 ? static_cast<float>(i) / static_cast<float>(n - 1) : 0.0f);
  };
  for (uint32_t i = 0; i < RAMP_WIDTH; i++) {
    const float t = static_cast<float>(i) / static_cast<float>(RAMP_WIDTH - 1);
    while (stop + 1 < n && offsetOf(stop + 1) <= t) {
      stop++;
    }
    Color c = colors[stop];
    if (stop + 1 < n && t > offsetOf(stop)) {
      const float o0 = offsetOf(stop);
      const float span = offsetOf(stop + 1) - o0;
      const float w = span > 1e-6f ? (t - o0) / span : 1.0f;
      const Color& d = colors[stop + 1];
      c = {c.r + (d.r - c.r) * w, c.g + (d.g - c.g) * w, c.b + (d.b - c.b) * w, c.a + (d.a - c.a) * w};
    } else if (t < offsetOf(0)) {
      c = colors[0];
    }
    uint16_t* out = p.texels.data() + static_cast<size_t>(i) * 4;
    out[0] = detail::floatToHalf(c.r);
    out[1] = detail::floatToHalf(c.g);
    out[2] = detail::floatToHalf(c.b);
    out[3] = detail::floatToHalf(c.a);
  }
  return rampOf(row);
}

void GradientCache::upload(ContextPrivate* context, BlitPassEncoder* blit_pass) {
  for (Pending& p : pending) {
    const std::span<const uint8_t> bytes(reinterpret_cast<const uint8_t*>(p.texels.data()), p.texels.size() * sizeof(uint16_t));
    const BufferView staged = context->stageUpload(bytes);
    if (staged.buffer) {
      blit_pass->copyBufferToTexture(staged, p.texture, 0, p.row, Size {RAMP_WIDTH, 1});
    }
  }
  pending.clear();
}

void GradientCache::purge() {
  if (!pending.empty()) return;
  texture = nullptr;
  rows = 0;
  std::vector<Entry>().swap(entries);
  by_hash.clear();
  last_row = UINT32_MAX;
  std::vector<float>().swap(key);
}

void ContextPrivate::purgeReducedImages(bool all) {
  // Kept while drawn now and then: a list scrolled back to shows its pictures without reducing
  // them again. Two seconds or so at 60 Hz.
  constexpr uint64_t MAX_IDLE_FRAMES = 120;
  std::erase_if(reduced_images, [&](const auto& item) {
    const ReducedImage& entry = *item.second;
    if (!all && !entry.owner.expired() && pool_frame - entry.last_used <= MAX_IDLE_FRAMES) return false;
    if (entry.texture) {
      const TextureDesc& desc = entry.texture->getDesc();
      reduced_image_pixels -= static_cast<size_t>(desc.size.width) * desc.size.height;
      deferRelease(entry.texture);
    }
    return true;
  });
}

void ContextPrivate::trimMemory() {
  // Everything submitted so far has run after this: what the frames in flight were reading
  // (and what was kept for them) can go now instead of a few frames from now, which matters
  // to an application that is about to stop drawing.
  if (Queue* queue = device->getGraphicsQueue()) {
    queue->waitIdle();
  }
  processEvents();

  // Nothing below is kept for the frames in flight (deferRelease): there are none.
  const auto retire = [](Arc<Texture>) {};
  if (font_manager) {
    FontManagerInternal::purgeAtlases(*font_manager, retire);
  }
  if (drawable_cache.color_atlas.purge()) {
    // As in uploadDirty(): the drawables let go of their pictures of the old pages.
    for (DrawableSVG* drawable : drawable_cache.registry->live) {
      drawable->rasters.clear();
    }
    drawable_cache.color_atlas.takeRetired();
  }
  mask_cache.purge();
  purgeReducedImages(true);
  gradient_cache.purge();
  path_store.purge(path_frame, path_frame_lent);
  texture_pool.clear();

  // What was kept until the GPU is done. The slot of the frame being recorded stays: between
  // frames it is empty, and in the middle of one its command buffer is not submitted yet.
  for (uint8_t slot = 0; slot < TRANSIENT_FRAME_SLOTS; slot++) {
    if (slot == garbage_slot) continue;
    std::vector<Arc<Resource>>().swap(garbage[slot]);
    std::vector<Staging>().swap(staging_busy[slot]);
  }
  std::vector<Staging>().swap(staging_idle);

  uniform_buffer.trim();
  vertex_buffer.trim();
  index_buffer.trim();
  upload_buffer.trim();
  std::vector<Arc<Fence>>().swap(unused_fences);
  std::vector<Arc<CommandBuffer>>().swap(unused_buffers);
}

// ---------------------------------------------------------------------------------------------
// Context: the public facade over ContextPrivate (see src/context_internal.hpp).
// ---------------------------------------------------------------------------------------------

auto Context::getPrivate() const -> ContextPrivate* {
  return pimpl;
}

auto Context::createRenderProgram(Resources resources, ErrorCallback error_callback, std::string_view vert_name, std::string_view frag_name, std::string_view label) -> Arc<Program> {
  return pimpl->createRenderProgram(resources, error_callback, vert_name, frag_name, label);
}

auto Context::createFilterProgram(Resources resources, ErrorCallback error_callback, std::string_view frag_name) -> Arc<FilterProgram> {
  return pimpl->createFilterProgram(resources, error_callback, frag_name);
}

auto Context::createComputeProgram(Resources resources, ErrorCallback error_callback, std::string_view compute_name, std::string_view label) -> Arc<Program> {
  return pimpl->createComputeProgram(resources, error_callback, compute_name, label);
}

auto Context::createObjects(Resources resources, ErrorCallback error_callback) -> bool {
  return pimpl->createObjects(resources, error_callback);
}

auto Context::createTexture(TextureDesc desc, ByteView pixels) -> Arc<Texture> {
  return pimpl->createTexture(std::move(desc), pixels);
}

void Context::uploadTexture(Texture* texture, ByteView pixels) {
  pimpl->uploadTexture(texture, pixels);
}

void Context::uploadTextureRegion(Texture* texture, uint32_t x, uint32_t y, Size size, ByteView pixels, uint32_t src_pitch, CommandBuffer* cmd, Fence* fence) {
  pimpl->uploadTextureRegion(texture, x, y, size, pixels, src_pitch, cmd, fence);
}

auto Context::getDevice() const -> Device* {
  return pimpl->device;
}

void Context::setFontManager(FontManager* ftmgr) {
  pimpl->font_manager = ftmgr;
}

auto Context::getFontManager() const -> FontManager* {
  return pimpl->font_manager;
}

auto Context::createSvg(std::string_view svg_document) -> Arc<Drawable> {
  return pimpl->createSvg(svg_document);
}

auto Context::createSvg(std::string_view svg_document, SvgRendering rendering) -> Arc<Drawable> {
  return pimpl->createSvg(svg_document, rendering);
}

void Context::setSvgRendering(SvgRendering rendering) {
  pimpl->svg_rendering = rendering;
}

auto Context::getSvgRendering() const -> SvgRendering {
  return pimpl->svg_rendering;
}

auto Context::getSampler(FilterMode mode) -> Arc<Sampler> {
  return pimpl->getSampler(mode);
}

auto Context::getSampler(const SamplerDesc& desc) -> Arc<Sampler> {
  return pimpl->getSampler(desc);
}

auto Context::getPipelineCache() const -> PipelineCache& {
  return pimpl->pipeline_cache;
}

auto Context::getTransientUniformBuffer() -> TransientBuffer& {
  return pimpl->uniform_buffer;
}

auto Context::getTransientVertexBuffer() -> TransientBuffer& {
  return pimpl->vertex_buffer;
}

auto Context::getTransientIndexBuffer() -> TransientBuffer& {
  return pimpl->index_buffer;
}

void Context::processEvents() {
  pimpl->processEvents();
}

void Context::resetTransientsBuffers() {
  pimpl->resetTransientsBuffers();
}

void Context::trimMemory() {
  pimpl->trimMemory();
}

} // namespace regfx
