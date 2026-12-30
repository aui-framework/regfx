#pragma once

#include <atomic>
#include <regfx/image.hpp>
#include <mutex>
#include <vector>

namespace regfx {

class Context;
class ContextPrivate;
class CommandBuffer;
class BlitPassEncoder;

/// Render targets the mips of images are made in on the GPU; one set serves every image
/// uploaded in a frame (each grows to the largest image that needed it).
struct ImageMipTargets {
  Arc<Texture> strip;  // a band of level 0, decoded (half float)
  Arc<Texture> even;   // an odd-sized level brought to twice the size of the next one
  Arc<Texture> lin[2]; // the odd and the even levels, decoded
  Arc<Texture> out[2]; // the same, in the image's own format
};

/// One mip level in GPU format, tightly packed.
struct ImageLevel {
  Size size;
  std::vector<uint8_t> pixels;
};

class ImagePrivate {
public:
  ImageInfo info;            // as stored (before orientation)
  ImageOptions options;
  Orientation orientation = Orientation::TopLeft;
  uint32_t unique_id = 0;

  // GPU representation
  PixelFormat gpu_format = PixelFormat::Unknown;
  bool alpha_only = false;   // R8 coverage
  bool gray = false;         // R8 luminance
  bool opaque = false;       // ignore alpha channel
  uint32_t mip_levels = 1;

  // Shared between images that differ only by orientation.
  struct Shared {
    std::mutex mutex;
    std::vector<uint8_t> source;      // CPU pixels as given (tightly packed)
    Arc<Texture> texture;
    bool uploaded = false;
    bool upload_scheduled = false;
    /// Set once the texture holds the pixels. From then on `texture` never changes, and
    /// prepare() - called for every draw of the picture - hands it out without the lock.
    std::atomic<bool> ready {false};
    /// The texture went with its device and the pixels were not on the CPU any more
    /// (Image::releaseTexture): nothing is made or drawn for the image again.
    bool lost = false;
  };
  std::shared_ptr<Shared> shared;

  /// Returns the texture (creating it on first use) and schedules the upload into the next
  /// Context::uploadDirty. Returns null if the image cannot be represented on this device.
  auto prepare(ContextPrivate* context, const Arc<Image>& self) -> Arc<Texture>;

  /// Converts the source pixels to the GPU format and builds the first `max_levels` levels of
  /// the mip chain (all of it by default).
  auto buildLevels(uint32_t max_levels = UINT32_MAX) const -> std::vector<ImageLevel>;

  /// True if this image's mips are made on the GPU (buildMipsOnGpu) rather than by buildLevels.
  auto mipsOnGpu(ContextPrivate* context) const -> bool;

  /// Records the upload; called by the context. Returns true if only level 0 was uploaded and
  /// the context has to call buildMipsOnGpu once the blit pass has ended.
  auto upload(ContextPrivate* context, BlitPassEncoder* blit) -> bool;

  /// Records the passes that fill levels 1.. from level 0: the same filter buildLevels
  /// applies (a box in linear, premultiplied light), run by the GPU.
  void buildMipsOnGpu(ContextPrivate* context, CommandBuffer* cmd, ImageMipTargets& targets) const;

  auto storedWidth() const -> uint32_t { return info.width; }
  auto storedHeight() const -> uint32_t { return info.height; }
  auto swapsAxes() const -> bool { return static_cast<uint8_t>(orientation) >= 5; }
};

/// Maps display-space image pixels (after orientation) to stored texture uv:
/// uv = (m0 . (x, y, 1), m1 . (x, y, 1)).
void orientationToUv(Orientation o, float stored_w, float stored_h, float m0[3], float m1[3]);

} // namespace regfx
