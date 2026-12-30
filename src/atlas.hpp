#pragma once

#include <regfx/backend.hpp>
#include <util.hpp>
#include <stb_rect_pack.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace regfx {

/// Pixels handed to an atlas, in its pixel format: `height` rows of `width` texels, `pitch`
/// bytes from the start of one row to the start of the next.
struct AtlasBitmap {
  const uint8_t* pixels = nullptr;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t pitch = 0;
};

/// Where an entry went. (slot, generation) names it for good: see Atlas::isEntryValid.
struct AtlasEntry {
  UV uv;
  uint32_t slot = 0;
  uint32_t generation = 0;
  uint8_t page = 0;
};

/// Packs small bitmaps into a few large textures.
///
/// An entry can be made again by whoever added it (a glyph, a rasterized icon), so its room
/// may be given to another one, and the whole atlas may start over; the owner asks whether
/// its entry is still there (isEntryValid) and adds it again if not.
///
/// The pixels only exist on the GPU. A new entry waits until the next uploadDirty(), which
/// sends it as a rect of its own through memory the caller stages (a few kilobytes per glyph),
/// and is then gone from the CPU: there is no copy of the pages and no upload buffer of their
/// size. Every entry is uploaded with a transparent border one texel wide, so a page needs no
/// clearing, and nothing of a larger entry whose place it takes is within reach of a read of it.
class Atlas {
public:
  static constexpr uint32_t ATLAS_WIDTH = 4096;
  /// A full page is this many bytes whatever the format (4096 x 1024 of R8, 4096 x 256 of
  /// RGBA8); every page after it is twice the one before, up to MAX_ATLAS_HEIGHT rows.
  static constexpr uint32_t FIRST_PAGE_BYTES = 4u << 20;
  static constexpr uint32_t MAX_ATLAS_HEIGHT = 4096;
  /// An atlas does not start with a full page: the text of a panel or of a window title is a
  /// few dozen glyphs, and a process that draws nothing else should not hold megabytes for
  /// them. The first page is a square of SMALL_PAGE_BYTES[0] bytes; one that fills up is
  /// followed by a page of the next level, and at the next trim() the atlas starts over with
  /// that page alone (what is drawn is rasterized again once), so that an atlas which has
  /// grown is one texture again and text is not cut into a draw per page. From FULL_LEVEL on
  /// pages are FIRST_PAGE_BYTES and more, and entries give their room to each other first.
  static constexpr uint32_t SMALL_PAGE_BYTES[] = {256u << 10, 1u << 20};
  static constexpr uint8_t FULL_LEVEL = 2;
  /// An entry not asked for in this many frames counts as dead when the atlas decides
  /// whether to start over (see trim).
  static constexpr uint32_t STALE_FRAMES = 600;
  /// Pages are numbered by a byte (AtlasEntry::page).
  static constexpr size_t MAX_PAGES = UINT8_MAX;

  /// Returns a view of host-visible TRANSFER_SRC memory holding a copy of the bytes, at an
  /// offset that is a multiple of 512, which stays as it is until the GPU has run what the
  /// blit pass of uploadDirty() records. A view without a buffer drops the upload.
  using Stage = std::function<BufferView(std::span<const uint8_t>)>;

  /// `label` names the page textures; it is not copied (a string literal).
  Atlas(Device* device, PixelFormat pixel_format, std::string_view label)
      : device_(device)
      , pixel_format_(pixel_format)
      , pixel_size_(static_cast<uint8_t>(std::max<size_t>(bytesPerPixel(pixel_format), 1)))
      , label_(label) {
    // Room for every page there can be: a page is never moved, so pageRef() stays valid.
    pages_.reserve(MAX_PAGES);
  }

  Atlas(const Atlas&) = delete;
  auto operator=(const Atlas&) -> Atlas& = delete;

  /// Adds an entry, used in `frame`. Null when the bitmap is empty or too large for a page,
  /// or when a page could not be made.
  auto addEntry(const AtlasBitmap& bitmap, uint64_t item_id, uint64_t frame) -> std::optional<AtlasEntry> {
    if (!bitmap.pixels || bitmap.width == 0 || bitmap.height == 0 || bitmap.pitch == 0) return std::nullopt;
    // With its border the entry has to fit a page and the 16 bits of a slot.
    if (bitmap.width + 2 > ATLAS_WIDTH || bitmap.height + 2 > UINT16_MAX) return std::nullopt;
    const Size padded {bitmap.width + 2, bitmap.height + 2};
    if (pages_.empty() && !addPage(padded)) return std::nullopt;

    uint32_t slot_index = packSlot(bitmap.width, bitmap.height);
    // A small atlas grows instead: giving the room of entries to each other is for an atlas
    // that has reached its full size, or the glyphs of a second view would keep replacing
    // those of the first.
    if (slot_index == NO_SLOT && level_ >= FULL_LEVEL) {
      slot_index = evictSlot(bitmap.width, bitmap.height, static_cast<uint32_t>(frame));
    }
    if (slot_index == NO_SLOT) {
      if (!addPage(padded)) return std::nullopt;
      slot_index = packSlot(bitmap.width, bitmap.height);
      if (slot_index == NO_SLOT) return std::nullopt;
    }

    Slot& slot = slots_[slot_index];
    queueUpload(slot, bitmap);
    slot.item_id = item_id;
    slot.last_used_frame = static_cast<uint32_t>(frame);
    slot.access_frequency = 1;
    slot.occupied = true;
    slot.generation = next_generation_++;
    if (next_generation_ == 0) {
      next_generation_ = 1;
    }

    const Size page_size = pages_[slot.page].size;
    const auto page_width = static_cast<float>(page_size.width);
    const auto page_height = static_cast<float>(page_size.height);
    AtlasEntry entry;
    entry.uv.min = {static_cast<float>(slot.x) / page_width, static_cast<float>(slot.y) / page_height};
    entry.uv.max = {static_cast<float>(slot.x + bitmap.width) / page_width,
                    static_cast<float>(slot.y + bitmap.height) / page_height};
    entry.slot = slot_index;
    entry.generation = slot.generation;
    entry.page = slot.page;
    return entry;
  }

  /// Whether the entry is still what was added as `item_id`: its room was not given to
  /// another one and the atlas did not start over.
  auto isEntryValid(uint32_t slot_index, uint32_t generation, uint64_t item_id) const -> bool {
    if (slot_index >= slots_.size()) return false;
    const Slot& slot = slots_[slot_index];
    return slot.occupied && slot.generation == generation && slot.item_id == item_id;
  }

  /// Whether the entry was added or touched in `frame` or the one before it.
  auto usedLately(uint32_t slot_index, uint64_t frame) const -> bool {
    return slot_index < slots_.size() && slots_[slot_index].occupied &&
           static_cast<uint32_t>(frame) - slots_[slot_index].last_used_frame <= 1;
  }

  /// Marks the entry as used in `frame`: it keeps its room for as long as the frame lasts.
  void touchEntry(uint32_t slot_index, uint64_t frame) {
    if (slot_index >= slots_.size()) return;
    Slot& slot = slots_[slot_index];
    if (!slot.occupied) return;
    slot.last_used_frame = static_cast<uint32_t>(frame);
    if (slot.access_frequency != UINT16_MAX) {
      slot.access_frequency++;
    }
  }

  auto getPage(uint8_t page_index) const -> Arc<Texture> {
    return page_index < pages_.size() ? pages_[page_index].texture : nullptr;
  }

  /// getPage without the copy and its atomic increment. Good until the atlas starts over (see
  /// trim and purge, which run between recordings): pages are added, never moved.
  auto pageRef(uint8_t page_index) const -> const Arc<Texture>& {
    static const Arc<Texture> NONE;
    return page_index < pages_.size() ? pages_[page_index].texture : NONE;
  }

  auto getPageCount() const -> size_t { return pages_.size(); }

  /// Bytes of the page textures.
  auto textureBytes() const -> size_t {
    size_t bytes = 0;
    for (const Page& page : pages_) {
      bytes += static_cast<size_t>(texelCount(page.size)) * pixel_size_;
    }
    return bytes;
  }

  /// Bytes of a texel.
  auto pixelSize() const -> uint8_t { return pixel_size_; }
  /// Of the page being packed: an index of SMALL_PAGE_BYTES, or FULL_LEVEL.
  auto level() const -> uint8_t { return level_; }
  /// Counts the times the atlas started over.
  auto epoch() const -> uint32_t { return epoch_; }
  /// Diagnostics: the slots handed out since the atlas last started over, and the room of
  /// the packer.
  auto slotCount() const -> size_t { return slots_.size(); }
  auto packNodeCount() const -> size_t { return pack_nodes_.size(); }

  auto hasPending() const -> bool { return !pending_.empty(); }

  /// Records the upload of the entries added since the last call.
  void uploadDirty(BlitPassEncoder* blit_pass, const Stage& stage) {
    if (pending_.empty()) return;
    // Every rect starts at a multiple of what D3D12 places a texture copy at, and its rows
    // are pitched to the row alignment of that backend (and WebGPU), as image uploads are.
    constexpr size_t PLACEMENT = 512;
    constexpr size_t CHUNK_BYTES = 128u << 10;
    const size_t row_alignment = uploadRowAlignment(*device_);
    const auto rowBytes = [&](const Pending& p) { return static_cast<size_t>(p.width) * pixel_size_; };
    const auto pitchOf = [&](const Pending& p) { return alignUp(rowBytes(p), row_alignment); };

    for (size_t first = 0; first < pending_.size();) {
      // As many rects as make a chunk (a large one is a chunk of its own).
      chunk_offsets_.clear();
      size_t total = 0;
      size_t last = first;
      for (; last < pending_.size(); last++) {
        const size_t at = alignUp(total, PLACEMENT);
        const size_t bytes = pitchOf(pending_[last]) * pending_[last].height;
        if (last != first && at + bytes > CHUNK_BYTES) break;
        chunk_offsets_.push_back(at);
        total = at + bytes;
      }

      chunk_.assign(total, 0);
      for (size_t i = first; i < last; i++) {
        const Pending& p = pending_[i];
        const size_t row = rowBytes(p);
        const size_t pitch = pitchOf(p);
        const uint8_t* src = pending_pixels_.data() + p.offset;
        uint8_t* dst = chunk_.data() + chunk_offsets_[i - first];
        if (pitch == row) {
          std::memcpy(dst, src, row * p.height);
          continue;
        }
        for (uint32_t y = 0; y < p.height; y++) {
          std::memcpy(dst + y * pitch, src + y * row, row);
        }
      }

      const BufferView staged = stage(chunk_);
      if (staged.buffer) {
        for (size_t i = first; i < last; i++) {
          const Pending& p = pending_[i];
          const Range range {staged.range.offset + chunk_offsets_[i - first], pitchOf(p) * p.height};
          blit_pass->copyBufferToTexture(BufferView {staged.buffer, range}, p.texture, p.x, p.y, Size {p.width, p.height});
        }
      }
      first = last;
    }

    pending_.clear();
    pending_pixels_.clear();
    // A burst (a page of text shown for the first time) does not keep its room.
    constexpr size_t MOST_KEPT = 256u << 10;
    if (pending_pixels_.capacity() > MOST_KEPT) {
      std::vector<uint8_t>().swap(pending_pixels_);
    }
    if (chunk_.capacity() > MOST_KEPT) {
      std::vector<uint8_t>().swap(chunk_);
    }
  }

  /// Once in a while (it is cheap to call every frame): starts over with no pages when most
  /// of what they hold has not been asked for in a long time (text that changed size, a view
  /// that was closed) - when nothing has, or when there is more than the first page to gain -
  /// and when the atlas has outgrown a small first page (see SMALL_PAGE_BYTES).
  /// What is still drawn is rasterized again when it is next asked for.
  ///
  /// Call it between recordings, not during one: draws already recorded hold the old textures
  /// and go on reading them, but page numbers handed out before mean other textures after.
  ///
  /// True when the atlas started over: whoever keeps a page texture of its own lets go of it,
  /// and the old pages are to be taken with takeRetired().
  auto trim(uint64_t frame) -> bool {
    constexpr uint32_t INTERVAL = 128;
    const auto frame32 = static_cast<uint32_t>(frame);
    if (frame32 - last_trim_frame_ < INTERVAL) return false;
    last_trim_frame_ = frame32;
    if (pages_.empty() || !pending_.empty()) return false;

    const uint64_t live = liveTexels(frame32);
    if (live == 0) {
      reset(0);
      return true;
    }
    if (pages_.size() < 2) return false;

    // The smallest page that holds what is alive with room to spare (packing wastes some, and
    // a page that is too small would only be outgrown again).
    uint8_t fit = 0;
    while (fit < FULL_LEVEL && texelCount(levelPageSize(fit, pixel_size_)) < live * 2) {
      fit++;
    }
    uint64_t capacity = 0;
    for (const Page& page : pages_) {
      capacity += texelCount(page.size);
    }
    if (live * 4 <= capacity) {
      reset(fit);
      return true;
    }
    if (texelCount(pages_.front().size) < texelCount(levelPageSize(FULL_LEVEL, pixel_size_))) {
      // Outgrown: one page of the level it has reached, or of the one what is alive needs.
      reset(std::max(level_, fit));
      return true;
    }
    return false;
  }

  /// Starts over with no pages whatever their age (Context::trimMemory); the rules of trim()
  /// apply. False when there was nothing to let go, or entries still wait for their upload.
  auto purge() -> bool {
    if (pages_.empty() || !pending_.empty()) return false;
    reset(0);
    return true;
  }

  /// Starts over on another device, the one this atlas was on having been lost: every page and
  /// every entry goes at once, uploads that were waiting included, and nothing is retired - the
  /// old device runs nothing any more. Between recordings only.
  void resetDevice(Device* device) {
    pending_.clear();
    pending_pixels_.clear();
    reset(0);
    retired_.clear();
    device_ = device;
  }

  /// The pages of an atlas that started over. The frame that was recorded from them may still
  /// be on its way through the GPU, so they are not let go by the atlas: whoever calls trim()
  /// takes them and keeps them until that frame is done.
  auto takeRetired() -> std::vector<Arc<Texture>> { return std::exchange(retired_, {}); }

private:
  static constexpr uint32_t NO_SLOT = UINT32_MAX;

  /// The room of one entry. It is never moved or resized: an entry that takes the room of
  /// another one is at most as large.
  struct alignas(8) Slot {
    uint64_t item_id = 0;
    /// Unique among every assignment of every slot of the atlas. 0: never assigned.
    uint32_t generation = 0;
    uint32_t last_used_frame = 0;
    uint16_t x = 0; // of the entry, inside the border
    uint16_t y = 0;
    uint16_t width = 0;
    uint16_t height = 0;
    uint16_t access_frequency = 0;
    uint8_t page = 0;
    bool occupied = false;
  };
  static_assert(sizeof(Slot) == 32);

  struct Page {
    Size size;
    Arc<Texture> texture;
  };

  /// A rect of a page texture that is still to be uploaded; its pixels are in pending_pixels_
  /// from `offset` on, tightly packed.
  struct Pending {
    Arc<Texture> texture;
    size_t offset = 0;
    uint16_t x = 0;
    uint16_t y = 0;
    uint16_t width = 0;
    uint16_t height = 0;
  };

  static auto texelCount(Size size) -> uint64_t { return static_cast<uint64_t>(size.width) * size.height; }

  /// Size of a page of `level` before it is made taller for an entry that needs it.
  static auto levelPageSize(uint8_t level, uint32_t pixel_size) -> Size {
    if (level >= FULL_LEVEL) return {ATLAS_WIDTH, FIRST_PAGE_BYTES / (ATLAS_WIDTH * pixel_size)};
    uint32_t side = 64;
    while (side * side * pixel_size < SMALL_PAGE_BYTES[level]) {
      side *= 2;
    }
    return {side, side};
  }

  /// Size of the page that follows the ones there are, for an entry that takes `padded`
  /// texels with its border. Moves on to the level of that page.
  auto nextPageSize(Size padded) -> Size {
    const bool was_full = level_ >= FULL_LEVEL;
    if (!pages_.empty() && !was_full) {
      level_++;
    }
    // The lowest small level from here up that takes the entry.
    for (; level_ < FULL_LEVEL; level_++) {
      const Size size = levelPageSize(level_, pixel_size_);
      if (size.width >= padded.width && size.height >= padded.height) return size;
    }
    Size size = levelPageSize(FULL_LEVEL, pixel_size_);
    if (was_full && !pages_.empty()) {
      // Twice the one before, which may already be taller than the limit for an entry of its own.
      const uint32_t previous = pages_.back().size.height;
      size.height = std::max(std::min(previous * 2, MAX_ATLAS_HEIGHT), previous);
    }
    while (size.height < padded.height) {
      size.height *= 2;
    }
    return size;
  }

  /// Makes the next page and points the packer at it.
  auto addPage(Size padded) -> bool {
    if (pages_.size() >= MAX_PAGES) return false;
    TextureDesc desc;
    desc.size = nextPageSize(padded);
    desc.pixel_format = pixel_format_;
    desc.label = label_;
    Arc<Texture> texture = device_->createTexture(desc);
    if (!texture) return false;
    pages_.push_back({desc.size, std::move(texture)});
    if (pack_nodes_.size() < desc.size.width) {
      pack_nodes_.resize(desc.size.width);
    }
    stbrp_init_target(&pack_context_, static_cast<int>(desc.size.width), static_cast<int>(desc.size.height),
                      pack_nodes_.data(), static_cast<int>(pack_nodes_.size()));
    return true;
  }

  /// A new slot in the page being packed, NO_SLOT when it has no room left.
  auto packSlot(uint32_t width, uint32_t height) -> uint32_t {
    stbrp_rect rect = {};
    rect.w = static_cast<stbrp_coord>(width + 2);
    rect.h = static_cast<stbrp_coord>(height + 2);
    if (!stbrp_pack_rects(&pack_context_, &rect, 1) || !rect.was_packed) return NO_SLOT;

    Slot slot;
    slot.page = static_cast<uint8_t>(pages_.size() - 1);
    slot.x = static_cast<uint16_t>(rect.x + 1);
    slot.y = static_cast<uint16_t>(rect.y + 1);
    slot.width = static_cast<uint16_t>(width);
    slot.height = static_cast<uint16_t>(height);
    slots_.push_back(slot);
    return static_cast<uint32_t>(slots_.size() - 1);
  }

  /// The slot that is large enough and was used longest ago (then: least often), but not in
  /// `frame`: what is drawn in it keeps its room. NO_SLOT when there is none.
  auto evictSlot(uint32_t width, uint32_t height, uint32_t frame) -> uint32_t {
    uint32_t best = NO_SLOT;
    for (uint32_t i = 0; i < slots_.size(); ++i) {
      const Slot& slot = slots_[i];
      if (!slot.occupied || slot.last_used_frame == frame) continue;
      if (slot.width < width || slot.height < height) continue;
      if (best == NO_SLOT || slot.last_used_frame < slots_[best].last_used_frame ||
          (slot.last_used_frame == slots_[best].last_used_frame &&
           slot.access_frequency < slots_[best].access_frequency)) {
        best = i;
      }
    }
    if (best != NO_SLOT) {
      slots_[best].occupied = false;
    }
    return best;
  }

  /// Queues the upload of the bitmap into the slot with a transparent border of one texel
  /// around it (the slot has the room: it was packed with a border, and holds an entry at
  /// least as large). The border is all that a filtered read of the entry reaches beyond it.
  void queueUpload(const Slot& slot, const AtlasBitmap& bitmap) {
    Pending p;
    p.texture = pages_[slot.page].texture;
    p.offset = pending_pixels_.size();
    p.x = static_cast<uint16_t>(slot.x - 1);
    p.y = static_cast<uint16_t>(slot.y - 1);
    p.width = static_cast<uint16_t>(bitmap.width + 2);
    p.height = static_cast<uint16_t>(bitmap.height + 2);
    const size_t row = static_cast<size_t>(p.width) * pixel_size_;
    pending_pixels_.resize(p.offset + row * p.height, 0);
    uint8_t* dst = pending_pixels_.data() + p.offset + row + pixel_size_;
    const size_t copy_bytes = static_cast<size_t>(bitmap.width) * pixel_size_;
    for (uint32_t y = 0; y < bitmap.height; y++) {
      std::memcpy(dst + y * row, bitmap.pixels + static_cast<size_t>(y) * bitmap.pitch, copy_bytes);
    }
    pending_.push_back(std::move(p));
  }

  /// Texels of the entries asked for in the last STALE_FRAMES frames, borders included.
  auto liveTexels(uint32_t frame) const -> uint64_t {
    uint64_t texels = 0;
    for (const Slot& slot : slots_) {
      if (!slot.occupied || frame - slot.last_used_frame > STALE_FRAMES) continue;
      texels += static_cast<uint64_t>(slot.width + 2) * (slot.height + 2);
    }
    return texels;
  }

  /// Forgets every page and every slot; the next page is of `first_level` at least.
  void reset(uint8_t first_level) {
    for (Page& page : pages_) {
      retired_.push_back(std::move(page.texture));
    }
    pages_.clear();
    std::vector<Slot>().swap(slots_);
    level_ = std::min(first_level, FULL_LEVEL);
    // The packing nodes of a full page are 64 KB: not kept by an atlas that is small again.
    if (pack_nodes_.size() > levelPageSize(level_, pixel_size_).width) {
      std::vector<stbrp_node>().swap(pack_nodes_);
    }
    epoch_++;
  }

  Device* device_;
  PixelFormat pixel_format_;
  uint8_t pixel_size_;
  uint8_t level_ = 0;
  std::string_view label_;
  std::vector<Page> pages_; // the last one is being packed
  std::vector<Slot> slots_;
  std::vector<stbrp_node> pack_nodes_;
  stbrp_context pack_context_ = {};
  uint32_t next_generation_ = 1;
  uint32_t last_trim_frame_ = 0;
  uint32_t epoch_ = 0;
  std::vector<Arc<Texture>> retired_;
  std::vector<Pending> pending_;
  std::vector<uint8_t> pending_pixels_;
  /// Scratch of uploadDirty(): the bytes of a chunk and where each of its rects starts.
  std::vector<uint8_t> chunk_;
  std::vector<size_t> chunk_offsets_;
};

} // namespace regfx
