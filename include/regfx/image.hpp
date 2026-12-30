#pragma once

#include <regfx/backend.hpp>
#include <regfx/color_space.hpp>
#include <vector>

namespace regfx {

class Context;

/// CPU pixel layouts accepted by Image::MakeRaster.
enum class ColorType : uint8_t {
  RGBA8888,
  BGRA8888,
  RGBX8888,    // alpha ignored (treated as opaque)
  RGB888,      // 3 bytes per pixel, expanded on upload
  Gray8,       // luminance, opaque
  Alpha8,      // coverage only; drawn tinted with the paint color
  RGBA1010102,
  RGBA16,      // 16-bit unorm per channel
  RGBA_F16,
  RGBA_F32,
};

enum class AlphaType : uint8_t {
  Opaque,
  Premul,
  Unpremul,
};

REGFX_API auto bytesPerPixel(ColorType ct) -> uint32_t;

struct REGFX_API ImageInfo {
  uint32_t width = 0;
  uint32_t height = 0;
  ColorType color_type = ColorType::RGBA8888;
  AlphaType alpha_type = AlphaType::Unpremul;
  ColorSpace color_space = ColorSpace::SRGB();
  /// The brightest the pixels go, as a multiple of SDR white: an HDR picture's mastering peak
  /// over SDR white, or what it was already fitted to. 0: what the color space and type allow --
  /// SDR white for an SDR unorm image, the curve's own peak for PQ and HLG, and no known peak
  /// for a float one. A canvas with a headroom to fit pictures into (SurfaceProps::hdr_headroom,
  /// Canvas::limitHeadroom) leaves a picture alone that is known to fit.
  float headroom = 0.0f;

  // NOLINTNEXTLINE(readability-identifier-naming)
  static auto Make(uint32_t w, uint32_t h, ColorType ct, AlphaType at = AlphaType::Unpremul,
                   ColorSpace cs = ColorSpace::SRGB()) -> ImageInfo {
    return {w, h, ct, at, cs, 0.0f};
  }

  auto minRowBytes() const -> size_t { return static_cast<size_t>(width) * bytesPerPixel(color_type); }
};

/// EXIF orientation (TIFF tag 274). Images that came from cameras are often stored rotated;
/// drawImage* applies the orientation so callers always work in display space.
enum class Orientation : uint8_t {
  TopLeft = 1,     // identity
  TopRight = 2,    // mirror horizontally
  BottomRight = 3, // rotate 180
  BottomLeft = 4,  // mirror vertically
  LeftTop = 5,     // mirror along the main diagonal
  RightTop = 6,    // rotate 90 cw
  RightBottom = 7, // mirror along the anti-diagonal
  LeftBottom = 8,  // rotate 90 ccw
};

struct REGFX_API ImageOptions {
  /// Build a full mip chain on upload. Mips are filtered in linear light with premultiplied
  /// alpha (no darkening of bright detail, no halos around transparent edges).
  bool mipmaps = false;
  /// Keep the CPU pixels after the GPU upload (needed for readPixels()).
  bool retain_pixels = false;
  Orientation orientation = Orientation::TopLeft;
  std::string label;
};

class ImagePrivate;

/// Immutable image. Raster images keep their pixels on the CPU until first drawn and are
/// uploaded lazily inside Canvas::encodeCommands (no extra submits, no stalls).
class REGFX_API Image final : public Resource {
private:
  friend class ImagePrivate;
  ImagePrivate* pimpl;

public:
  explicit Image(ImagePrivate* pimpl);
  ~Image() override;

  // NOLINTBEGIN(readability-identifier-naming)
  /// Copies `pixels` (rows `row_bytes` apart, 0 = tightly packed).
  static auto MakeRaster(const ImageInfo& info, const void* pixels, size_t row_bytes = 0,
                         const ImageOptions& options = {}) -> Arc<Image>;
  /// Takes ownership of tightly packed pixels without copying.
  static auto MakeRaster(const ImageInfo& info, std::vector<uint8_t>&& pixels,
                         const ImageOptions& options = {}) -> Arc<Image>;
  /// Wraps a GPU texture. The texture must hold premultiplied (or opaque) pixels, row 0 at the
  /// top. `subset` selects a part of it in pixels (empty = whole texture).
  static auto MakeFromTexture(Arc<Texture> texture, AlphaType alpha_type = AlphaType::Premul,
                              ColorSpace color_space = ColorSpace::SRGB(),
                              Orientation orientation = Orientation::TopLeft) -> Arc<Image>;
  // NOLINTEND(readability-identifier-naming)

  /// Display size (after orientation).
  auto width() const -> uint32_t;
  auto height() const -> uint32_t;
  auto info() const -> const ImageInfo&;
  auto orientation() const -> Orientation;
  auto hasMipmaps() const -> bool;
  auto isOpaque() const -> bool;
  auto isAlphaOnly() const -> bool;
  auto uniqueId() const -> uint32_t;

  /// GPU texture if already uploaded (or wrapped), otherwise null.
  auto peekTexture() const -> Arc<Texture>;

  /// Lets go of the GPU texture: for a device that was lost (Device::isLost) and is about to be
  /// made anew, since a texture belongs to the one device it was made on. Call it before that
  /// device is destroyed, and not while a frame that draws the image is being recorded.
  ///
  /// True when the image can still be drawn: it has its CPU pixels (ImageOptions::retain_pixels,
  /// or it was never uploaded) and uploads them again on the device it is drawn on next. False
  /// when the pixels lived only on the GPU (dropped after the upload, or a wrapped texture): the
  /// image draws nothing from then on, and whoever made it has to make it again.
  auto releaseTexture() -> bool;

  /// Returns a copy with a different orientation tag (pixels shared).
  auto withOrientation(Orientation orientation) const -> Arc<Image>;
  /// Returns a copy that says its pixels reach `headroom` multiples of SDR white (ImageInfo::
  /// headroom; pixels shared).
  auto withHeadroom(float headroom) const -> Arc<Image>;

  auto getPrivate() const -> ImagePrivate* { return pimpl; }
};

/// Parses the orientation tag out of a raw EXIF block (TIFF header, as found in a JPEG APP1
/// segment after "Exif\0\0", a PNG eXIf chunk or a WebP EXIF chunk).
REGFX_API auto ParseExifOrientation(std::span<const uint8_t> block) -> Orientation;

} // namespace regfx
