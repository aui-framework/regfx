#pragma once

#include <regfx/color_space.hpp>
#include <regfx/image.hpp>
#include <regfx/core.hpp>
#include <array>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <vector>

namespace regfx {

// ---------------------------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------------------------

/// How a texture is extended outside its bounds.
enum class TileMode : uint8_t {
  Clamp,  // repeat edge pixels
  Repeat,
  Mirror,
  Decal,  // transparent outside
};

/// Mitchell-Netravali family of cubic filters.
struct REGFX_API CubicResampler {
  float B = 1.0f / 3.0f;
  float C = 1.0f / 3.0f;

  // NOLINTBEGIN(readability-identifier-naming)
  static constexpr auto Mitchell() -> CubicResampler { return {1.0f / 3.0f, 1.0f / 3.0f}; }
  static constexpr auto CatmullRom() -> CubicResampler { return {0.0f, 0.5f}; }
  static constexpr auto BSpline() -> CubicResampler { return {1.0f, 0.0f}; }
  // NOLINTEND(readability-identifier-naming)
};

enum class FilterQuality : uint8_t {
  Nearest,
  Linear,
  Mipmap,  // trilinear when the image has mips
  Cubic,   // bicubic for upscaling, trilinear when minifying (best of both)
};

struct REGFX_API SamplingOptions {
  FilterQuality quality = FilterQuality::Linear;
  CubicResampler cubic = CubicResampler::Mitchell();

  // NOLINTBEGIN(readability-identifier-naming)
  static constexpr auto Nearest() -> SamplingOptions { return {FilterQuality::Nearest, {}}; }
  static constexpr auto Linear() -> SamplingOptions { return {FilterQuality::Linear, {}}; }
  static constexpr auto Mipmap() -> SamplingOptions { return {FilterQuality::Mipmap, {}}; }
  static constexpr auto Cubic(CubicResampler c = CubicResampler::Mitchell()) -> SamplingOptions {
    return {FilterQuality::Cubic, c};
  }
  // NOLINTEND(readability-identifier-naming)

  auto operator==(const SamplingOptions& o) const -> bool {
    return quality == o.quality && cubic.B == o.cubic.B && cubic.C == o.cubic.C;
  }
};

// ---------------------------------------------------------------------------------------------
// Color filters
// ---------------------------------------------------------------------------------------------

/// 4x5 row-major color matrix acting on unpremultiplied RGBA in [0, 1]:
///   R' = m[0]*R + m[1]*G + m[2]*B + m[3]*A + m[4]   (and so on for G', B', A')
/// Translation column is in normalized units (unlike Android's 0..255).
struct REGFX_API ColorMatrix {
  float m[20] = {
      1, 0, 0, 0, 0,
      0, 1, 0, 0, 0,
      0, 0, 1, 0, 0,
      0, 0, 0, 1, 0,
  };

  // NOLINTBEGIN(readability-identifier-naming)
  static auto Identity() -> ColorMatrix { return {}; }
  static auto Scale(float r, float g, float b, float a = 1.0f) -> ColorMatrix;
  static auto Translate(float r, float g, float b, float a = 0.0f) -> ColorMatrix;
  /// 0 = grayscale, 1 = identity, >1 oversaturates (Rec.709 luma weights).
  static auto Saturation(float s) -> ColorMatrix;
  /// Hue rotation in radians (CSS filter: hue-rotate semantics).
  static auto HueRotate(float radians) -> ColorMatrix;
  /// CSS filter functions (amount as in CSS, 1 = 100%).
  static auto Brightness(float amount) -> ColorMatrix;
  static auto Contrast(float amount) -> ColorMatrix;
  static auto Grayscale(float amount) -> ColorMatrix;
  static auto Sepia(float amount) -> ColorMatrix;
  static auto Invert(float amount) -> ColorMatrix;
  static auto Opacity(float amount) -> ColorMatrix;
  /// Luminance to alpha (SVG luminanceToAlpha / mask-type: luminance).
  static auto LumaToAlpha() -> ColorMatrix;
  /// RGB = color * mul + add, alpha untouched.
  static auto Lighting(Color mul, Color add) -> ColorMatrix;
  // NOLINTEND(readability-identifier-naming)

  /// (this * other)(c) == this(other(c))
  auto operator*(const ColorMatrix& other) const -> ColorMatrix;
  auto isIdentity() const -> bool;
  auto apply(const Color& c) const -> Color;
};

class ColorFilterPrivate;

/// Per-pixel color transform. Filters are fused into a short stage list evaluated in one
/// shader pass; on solid colors and gradient stops they are evaluated on the CPU for free.
class REGFX_API ColorFilter final : public Resource {
private:
  ColorFilterPrivate* pimpl;

public:
  explicit ColorFilter(ColorFilterPrivate* pimpl);
  ~ColorFilter() override;

  // NOLINTBEGIN(readability-identifier-naming)
  static auto Matrix(const ColorMatrix& matrix) -> Arc<ColorFilter>;
  /// Blends `color` (src) over each pixel (dst) with `mode`. Any BlendMode works, including
  /// the advanced ones (Multiply, Screen, Hue, ...).
  static auto Blend(Color color, BlendMode mode) -> Arc<ColorFilter>;
  /// outer(inner(c)). Adjacent matrices are fused.
  static auto Compose(Arc<ColorFilter> outer, Arc<ColorFilter> inner) -> Arc<ColorFilter>;
  static auto LinearToSRGBGamma() -> Arc<ColorFilter>;
  static auto SRGBToLinearGamma() -> Arc<ColorFilter>;
  /// Lerp between two filters (null = identity), t in [0, 1].
  static auto Lerp(float t, Arc<ColorFilter> dst, Arc<ColorFilter> src) -> Arc<ColorFilter>;
  // NOLINTEND(readability-identifier-naming)

  auto makeComposed(Arc<ColorFilter> inner) const -> Arc<ColorFilter>;

  /// Evaluates the filter on an unpremultiplied color.
  auto filterColor(const Color& color) const -> Color;
  /// True if transparent black maps to something visible (filter output then has no bounds).
  auto affectsTransparentBlack() const -> bool;

  auto getPrivate() const -> ColorFilterPrivate* { return pimpl; }
};

// ---------------------------------------------------------------------------------------------
// Mask filters and shadows
// ---------------------------------------------------------------------------------------------

enum class BlurStyle : uint8_t {
  Normal, // fuzzy inside and outside
  Solid,  // solid inside, fuzzy outside
  Outer,  // nothing inside, fuzzy outside
  Inner,  // fuzzy inside, nothing outside
};

/// Blurs the coverage of the shape being drawn (SkMaskFilter::MakeBlur). Rects, rounded rects
/// and circles use a closed-form Gaussian (no offscreen); other geometry goes through a layer.
struct REGFX_API MaskFilter {
  BlurStyle style = BlurStyle::Normal;
  float sigma = 0.0f;
  /// Sigma is in local coordinates (scaled by the CTM) when true, device pixels otherwise.
  bool respect_ctm = true;

  // NOLINTNEXTLINE(readability-identifier-naming)
  static constexpr auto Blur(BlurStyle style, float sigma, bool respect_ctm = true) -> MaskFilter {
    return {style, sigma, respect_ctm};
  }

  constexpr explicit operator bool() const { return sigma > 0.0f; }
};

/// CSS box-shadow for a rounded rectangle, rendered analytically (exact Gaussian along one axis,
/// high-order quadrature along the other) in a single draw.
struct REGFX_API BoxShadow {
  Point offset = {0, 0};
  /// CSS blur radius; sigma = blur_radius / 2.
  float blur_radius = 0.0f;
  /// Grows (or with `inset`, shrinks the hole of) the shadow shape.
  float spread = 0.0f;
  Color color = ColorF(0, 0, 0, 0.5f);
  /// Inner shadow drawn inside the box.
  bool inset = false;
  /// Outer shadows: cut out the box itself so translucent boxes don't show their own shadow
  /// (CSS semantics). Skia's drawShadow cannot do this without a clip.
  bool clip_to_box = true;
};

// ---------------------------------------------------------------------------------------------
// Image filters
// ---------------------------------------------------------------------------------------------

class FilterProgramPrivate;

/// The fragment stage of an application filter, ready to draw with: made by
/// Context::createFilterProgram from a shader written with include/regfx/shaders/filter.hlsl.
/// Make it once and keep it: the pipelines made for it live as long as the Context does.
class REGFX_API FilterProgram final : public Resource {
private:
  FilterProgramPrivate* pimpl;

public:
  explicit FilterProgram(FilterProgramPrivate* pimpl);
  ~FilterProgram() override;

  /// Bytes of the shader's parameters (REGFX_FILTER_PARAMS), 0 if it has none.
  auto getUniformSize() const -> size_t;
  /// Inputs the shader samples: bit i for sampleInput<i>.
  auto getInputMask() const -> uint32_t;

  auto getPrivate() const -> FilterProgramPrivate* { return pimpl; }
};

/// An application filter for ImageFilter::Runtime: one pass of its fragment stage over what the
/// filter puts out. What it reads and writes is told here, in local units, for the canvas to
/// size layers and targets by; a shader that reads or draws past it is cut off.
struct REGFX_API RuntimeFilter {
  Arc<FilterProgram> program;
  /// The shader's REGFX_FILTER_PARAMS, as laid out in its constant buffer; zeros past the end.
  std::vector<uint8_t> uniforms;

  /// How far from its own position a pixel reads its inputs. 0: only where it is.
  Point read_radius;
  /// False: the shader may draw where every input is transparent (a generator, or a colour
  /// matrix that adds); it then runs everywhere it may, within the layer's limit or `region`.
  bool transparent_stays_transparent = true;

  struct Region {
    Point min;
    Point max;
  };
  /// Where the shader runs, in local coordinates; a rotated rectangle on the device is drawn as
  /// such. None: everywhere around its inputs.
  std::optional<Region> region;
  /// With a region: what the filter puts out outside it.
  enum class Outside : uint8_t {
    Input,       // the first input, as it is
    Transparent, // nothing
  };
  Outside outside = Outside::Input;

  /// Data the shader reads by texel, by input slot: an image at slot i (1 to 3) takes the place
  /// of input i, and the shader reads it with loadInput<i>(texel) and inputSize(i) -- the values
  /// the image holds, unfiltered and not colour managed (a LUT, a table, a noise tile: an
  /// RGBA_F16/RGBA_F32 image whose colour space has a linear transfer keeps its numbers as they
  /// are). Slot 0 is the source and takes none.
  std::array<Arc<Image>, 4> textures;

  template<class T>
  void setUniforms(const T& value) {
    uniforms.resize(sizeof(T));
    std::memcpy(uniforms.data(), &value, sizeof(T));
  }
};

class ImageFilterPrivate;

/// GPU image-processing graph applied to a layer on restore (or to the backdrop behind it).
/// A null input means "the layer content". Parameters are in local (CTM) units; the canvas
/// maps them to device space when the layer is created.
class REGFX_API ImageFilter final : public Resource {
private:
  ImageFilterPrivate* pimpl;

public:
  explicit ImageFilter(ImageFilterPrivate* pimpl);
  ~ImageFilter() override;

  // NOLINTBEGIN(readability-identifier-naming)
  /// Separable Gaussian. Large sigmas run on a downsampled pyramid (cost stays flat).
  static auto Blur(float sigma_x, float sigma_y, TileMode tile = TileMode::Decal,
                   Arc<ImageFilter> input = nullptr) -> Arc<ImageFilter>;
  static auto DropShadow(float dx, float dy, float sigma_x, float sigma_y, Color color,
                         Arc<ImageFilter> input = nullptr) -> Arc<ImageFilter>;
  static auto DropShadowOnly(float dx, float dy, float sigma_x, float sigma_y, Color color,
                             Arc<ImageFilter> input = nullptr) -> Arc<ImageFilter>;
  static auto ColorFilter(Arc<regfx::ColorFilter> cf, Arc<ImageFilter> input = nullptr) -> Arc<ImageFilter>;
  static auto Offset(float dx, float dy, Arc<ImageFilter> input = nullptr) -> Arc<ImageFilter>;
  static auto Dilate(float radius_x, float radius_y, Arc<ImageFilter> input = nullptr) -> Arc<ImageFilter>;
  static auto Erode(float radius_x, float radius_y, Arc<ImageFilter> input = nullptr) -> Arc<ImageFilter>;
  /// outer(inner(src))
  static auto Compose(Arc<ImageFilter> outer, Arc<ImageFilter> inner) -> Arc<ImageFilter>;
  /// Draws inputs bottom to top with SrcOver. Null entries are the source.
  static auto Merge(std::vector<Arc<ImageFilter>> inputs) -> Arc<ImageFilter>;
  /// background (dst) blended with foreground (src) using `mode`.
  static auto Blend(BlendMode mode, Arc<ImageFilter> background, Arc<ImageFilter> foreground = nullptr) -> Arc<ImageFilter>;
  /// A pass of an application shader over `inputs` (at most four; none: the source, a null
  /// entry: the source). Without a program, or with more parameters than the shader takes,
  /// the first input as it is.
  static auto Runtime(RuntimeFilter filter, std::vector<Arc<ImageFilter>> inputs = {}) -> Arc<ImageFilter>;
  // NOLINTEND(readability-identifier-naming)

  auto getPrivate() const -> ImageFilterPrivate* { return pimpl; }
};

} // namespace regfx
