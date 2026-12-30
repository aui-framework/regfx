#pragma once

#include <regfx/core.hpp>
#include <optional>
#include <span>

namespace regfx {

/// Row-major 3x3 matrix used for gamut conversions.
struct REGFX_API ColorMatrix3 {
  float m[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};

  auto operator*(const ColorMatrix3& o) const -> ColorMatrix3;
  auto inverted() const -> ColorMatrix3;
  auto isIdentity(float eps = 1e-5f) const -> bool;
  void apply(const float in[3], float out[3]) const;
};

/// Transfer (EOTF) of a color space.
///  - Parametric is the 7-parameter ICC / skcms curve, applied sign-symmetrically so extended
///    values (scRGB, out-of-gamut colors) survive the round trip:
///      linear = |x| < d ? c*|x| + f : (a*|x| + b)^g + e
///  - PQ (SMPTE ST 2084) and HLG (ARIB STD-B67) are HDR curves. Linear 1.0 is SDR reference
///    white (`SurfaceProps::sdr_white_nits`).
struct REGFX_API TransferFunction {
  enum class Kind : uint8_t {
    Parametric,
    PQ,
    HLG,
  };

  Kind kind = Kind::Parametric;
  float g = 1, a = 1, b = 0, c = 0, d = 0, e = 0, f = 0;

  // NOLINTBEGIN(readability-identifier-naming)
  static auto SRGB() -> TransferFunction;
  static auto Linear() -> TransferFunction;
  static auto Gamma(float gamma) -> TransferFunction;
  static auto Rec709() -> TransferFunction; // BT.1886-style camera curve
  static auto PQ() -> TransferFunction;
  static auto HLG() -> TransferFunction;
  // NOLINTEND(readability-identifier-naming)

  auto isLinear() const -> bool;
  auto isHdr() const -> bool { return kind != Kind::Parametric; }

  /// Encoded -> linear.
  auto toLinear(float x) const -> float;
  /// Linear -> encoded.
  auto fromLinear(float x) const -> float;

  auto operator==(const TransferFunction& o) const -> bool;
};

/// RGB color space = transfer function + gamut (linear RGB -> CIE XYZ with D50 white, the ICC
/// profile connection space). Small value type, cheap to copy and compare.
class REGFX_API ColorSpace {
public:
  TransferFunction transfer = TransferFunction::SRGB();
  ColorMatrix3 to_xyz_d50;

  ColorSpace();

  // NOLINTBEGIN(readability-identifier-naming)
  static auto SRGB() -> ColorSpace;
  static auto SRGBLinear() -> ColorSpace;    // scRGB when used with F16 surfaces
  static auto DisplayP3() -> ColorSpace;
  static auto DisplayP3Linear() -> ColorSpace;
  static auto AdobeRGB() -> ColorSpace;
  static auto Rec2020() -> ColorSpace;
  static auto Rec2020Linear() -> ColorSpace;
  static auto Rec2020PQ() -> ColorSpace;     // HDR10
  static auto Rec2020HLG() -> ColorSpace;

  /// Gamut from CIE xy chromaticities of the primaries and white point (Bradford-adapted to D50).
  static auto MakeRGB(const TransferFunction& transfer, float rx, float ry, float gx, float gy,
                      float bx, float by, float wx, float wy) -> ColorSpace;
  static auto MakeRGB(const TransferFunction& transfer, const ColorMatrix3& to_xyz_d50) -> ColorSpace;

  /// Parses a matrix/TRC ICC profile (the kind every camera, phone and OS writes for RGB
  /// images: sRGB, Display P3, Adobe RGB, ProPhoto, ...). Null for LUT-based, non-RGB and
  /// malformed profiles.
  static auto MakeFromICC(std::span<const uint8_t> profile) -> std::optional<ColorSpace>;
  // NOLINTEND(readability-identifier-naming)

  auto withTransfer(const TransferFunction& tf) const -> ColorSpace;
  auto makeLinear() const -> ColorSpace { return withTransfer(TransferFunction::Linear()); }

  auto gamutEquals(const ColorSpace& o) const -> bool;
  auto operator==(const ColorSpace& o) const -> bool;
  auto operator!=(const ColorSpace& o) const -> bool { return !(*this == o); }

  auto isSRGB() const -> bool;
};

/// Fits linear light into the headroom an output has, both as multiples of SDR white (linear
/// 1.0). Below a knee at 80% of `target_headroom` nothing changes; above it the brightest
/// channel is compressed by a curve that meets the identity there with the same slope and
/// reaches `target_headroom` exactly at `content_headroom` -- or approaches it, when the content
/// has no known peak (`content_headroom` 0). The three channels are scaled alike, so hue and
/// saturation survive. `target_headroom` 0 is no limit, and content that already fits is left
/// as it is. This is what the image program does on the GPU (toneMapHeadroom, color.hlsl).
REGFX_API void ToneMapHeadroom(float rgb[3], float content_headroom, float target_headroom);

/// Whether content reaching `content_headroom` (0: not known) has to be fitted into
/// `target_headroom` (0: no limit).
REGFX_API auto NeedsHeadroomToneMap(float content_headroom, float target_headroom) -> bool;

/// Converts colors between two color spaces: decode -> gamut matrix -> encode.
/// Unpremultiplied input; alpha is passed through. `scale` multiplies linear light (used for
/// SDR white level on HDR outputs). Between the gamut and the scale, light above
/// `target_headroom` is tone mapped into it (ToneMapHeadroom); by default nothing is.
class REGFX_API ColorSpaceXform {
public:
  ColorSpace src;
  ColorSpace dst;
  ColorMatrix3 gamut; // linear src RGB -> linear dst RGB
  float scale = 1.0f;
  float content_headroom = 0.0f;
  float target_headroom = 0.0f;
  bool identity = true;
  bool gamut_identity = true;

  ColorSpaceXform() = default;
  ColorSpaceXform(const ColorSpace& src, const ColorSpace& dst, float linear_scale = 1.0f);

  /// Fits what this converts into `target` (see ToneMapHeadroom); `identity` is cleared when
  /// that has anything to do.
  void limitHeadroom(float content, float target);

  auto apply(const Color& c) const -> Color;
};

/// How the canvas interprets its surface.
struct REGFX_API SurfaceProps {
  /// Color space of the surface pixels (what the display expects).
  ColorSpace color_space = ColorSpace::SRGB();
  /// Luminance of SDR reference white for HDR outputs (PQ, HLG, scRGB). 203 nits per ITU-R BT.2408.
  float sdr_white_nits = 203.0f;
  /// Linear float surfaces: nits of 1.0. 80 is scRGB, what a display is sent; a texture that is
  /// read back with 1.0 at SDR white (an intermediate, not an output) sets `sdr_white_nits`.
  float linear_white_nits = 80.0f;
  /// HLG nominal peak luminance (system gamma is derived from it).
  float hlg_peak_nits = 1000.0f;
  /// Ordered dithering of gradients and of the output transform; amplitude follows the
  /// surface bit depth (off for float surfaces).
  bool dither = true;
  /// How far above SDR white the display shows, as a multiple of it: 1 for an SDR output, the
  /// display's peak over `sdr_white_nits` for an HDR one. Pictures brighter than that -- an HDR
  /// image, a float one above 1.0 -- are tone mapped into it as they are drawn, rather than
  /// clipped by the display or the surface format (see ToneMapHeadroom, Canvas::limitHeadroom).
  /// 0: no limit, every picture reaches the surface as it is.
  float hdr_headroom = 0.0f;
};

} // namespace regfx
