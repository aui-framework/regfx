#pragma once

// GPU video renderer: decode -> [HDR peak detection] -> scale -> tone/gamut map -> output.
// Linear light is normalized so that 1.0 == SDR reference white (203 nits).

#include <array>
#include <memory>
#include <optional>
#include <regfx/backend.hpp>
#include <regfx/context.hpp>
#include <utility>

namespace regfx::video {

enum class Primaries : uint8_t {
  Unknown = 0,
  BT601_525,
  BT601_625,
  BT709,
  BT470M,
  EBU3213,
  BT2020,
  Apple,
  Adobe,
  ProPhoto,
  CIE1931,
  DCI_P3,
  DisplayP3,
  VGamut,
  SGamut,
  Film_C,
  ACES_AP0,
  ACES_AP1,
};

enum class Transfer : uint8_t {
  Unknown = 0,
  BT1886, // Pure 2.4 power
  SRGB,
  Linear,
  Gamma18,
  Gamma20,
  Gamma22,
  Gamma24,
  Gamma26,
  Gamma28,
  ProPhoto,
  ST428,
  PQ,
  HLG,
  VLog,
  SLog1,
  SLog2,
};

enum class Matrix : uint8_t {
  Unknown = 0,
  RGB,
  BT601,
  BT709,
  SMPTE240M,
  BT2020_NCL,
  BT2020_CL,
  YCgCo,
  ICtCp,
};

enum class Range : uint8_t {
  Unknown = 0, // Limited for YCbCr, full for RGB
  Limited,
  Full,
};

enum class ChromaLocation : uint8_t {
  Unknown = 0, // Treated as Left
  Left,
  Center,
  TopLeft,
  Top,
  BottomLeft,
  Bottom,
};

struct REGFX_API Chromaticity {
  float x = 0.0f;
  float y = 0.0f;
};

struct REGFX_API RawPrimaries {
  Chromaticity red;
  Chromaticity green;
  Chromaticity blue;
  Chromaticity white;
};

// Luminance values are in nits, 0 means unknown.
struct REGFX_API HdrMetadata {
  RawPrimaries mastering_primaries = {};
  float min_luma = 0.0f;
  float max_luma = 0.0f;
  float max_cll = 0.0f;
  float max_fall = 0.0f;
  // Dynamic metadata: the peak and the average of this very frame. The tone curve is fitted to them
  // and peak detection has nothing left to do.
  float scene_max = 0.0f;
  float scene_avg = 0.0f;
};

struct REGFX_API ColorSpace {
  Primaries primaries = Primaries::Unknown;
  Transfer transfer = Transfer::Unknown;
  HdrMetadata hdr = {};

  static auto SRGB() -> ColorSpace { return {Primaries::BT709, Transfer::SRGB}; }
  static auto BT709() -> ColorSpace { return {Primaries::BT709, Transfer::BT1886}; }
  static auto HDR10() -> ColorSpace { return {Primaries::BT2020, Transfer::PQ}; }
  static auto HLG() -> ColorSpace { return {Primaries::BT2020, Transfer::HLG}; }
  static auto DisplayP3() -> ColorSpace { return {Primaries::DisplayP3, Transfer::SRGB}; }
  static auto LinearSRGB() -> ColorSpace { return {Primaries::BT709, Transfer::Linear}; }
};

struct REGFX_API ColorRepr {
  Matrix matrix = Matrix::Unknown;
  Range range = Range::Unknown;
  uint8_t bit_depth = 0; // Significant bits per sample, 0 = container size
  bool premultiplied_alpha = false;
};

enum Component : int8_t {
  COMP_NONE = -1,
  COMP_Y = 0,
  COMP_CB = 1,
  COMP_CR = 2,
  COMP_A = 3,
  COMP_R = 0,
  COMP_G = 1,
  COMP_B = 2,
};

struct REGFX_API Plane {
  Arc<Texture> texture;
  // Component of each texture channel
  std::array<int8_t, 4> components = {COMP_NONE, COMP_NONE, COMP_NONE, COMP_NONE};
  // log2 subsampling, 4:2:0 chroma is {1, 1}
  uint8_t shift_x = 0;
  uint8_t shift_y = 0;
  uint8_t container_bits = 0; // 0 = derived from the texture format
  bool msb_aligned = false;   // P010 style (true) or yuv420p10le style (false)
};

struct REGFX_API Rect {
  float x0 = 0.0f;
  float y0 = 0.0f;
  float x1 = 0.0f;
  float y1 = 0.0f;

  constexpr auto width() const -> float { return x1 - x0; }
  constexpr auto height() const -> float { return y1 - y0; }
  constexpr auto empty() const -> bool { return x1 <= x0 || y1 <= y0; }
};

// How a Dolby Vision base layer becomes light. The sample, 0..1 over all the code values, goes through
// the curve of its component, then nonlinear * (sample - nonlinear_offset), the PQ EOTF, and linear,
// which gives BT.2020 LMS without crosstalk.
struct REGFX_API DolbyVision {
  struct Piece {
    float polynomial[3] = {}; // x^0, x^1, x^2
    uint8_t mmr_order = 0;    // 1..3: the regression over all three components instead of the polynomial
    float mmr_constant = 0.0f;
    float mmr[3][7] = {}; // Per order: x, y, z, xy, xz, yz, xyz, each to that power
  };
  struct Curve {
    uint8_t num_pivots = 0; // 2..9, ascending
    float pivots[9] = {};
    Piece pieces[8] = {};
  };
  Curve curves[3];
  float nonlinear[3][3] = {};
  float nonlinear_offset[3] = {};
  float linear[3][3] = {};
};

struct REGFX_API Frame {
  std::array<Plane, 4> planes = {};
  uint8_t num_planes = 0;
  ColorSpace color = {};
  ColorRepr repr = {};
  ChromaLocation chroma_location = ChromaLocation::Unknown;
  Rect crop = {}; // Luma pixels, empty = whole frame
  // Overrides `repr` but for the bit depth, and the primaries and transfer of `color`. Ignored, with
  // an error, where the video_decode_dovi.frag.rgsh bundle is missing: see Renderer::canReshape
  std::shared_ptr<const DolbyVision> dolby_vision;

  auto size() const -> Size; // Luma plane size
};

namespace layout {
// NV12/NV21/P010/P016: luma R8Unorm or R16Unorm, chroma R8G8Unorm or R16G16Unorm.
REGFX_API void semiPlanar420(Frame& frame, Arc<Texture> luma, Arc<Texture> chroma, bool swap_uv = false);
// Three single-channel planes. For LSB-aligned high bit depth set Frame::repr.bit_depth.
REGFX_API void planar(Frame& frame, Arc<Texture> y, Arc<Texture> cb, Arc<Texture> cr, uint8_t shift_x, uint8_t shift_y);
REGFX_API void packedRGBA(Frame& frame, Arc<Texture> rgba, bool use_alpha = true);
} // namespace layout

struct REGFX_API Target {
  Arc<Texture> texture; // Needs RG_TEXTURE_USAGE_RENDER_TARGET
  ColorSpace color = ColorSpace::SRGB();
  Rect rect = {}; // Top-left origin, empty = whole texture
  // Display luminance in nits for HDR and linear targets, 0 = 1000 (PQ/HLG) or 203 (linear).
  // SDR targets always map SDR white to 1.0.
  float peak_luma = 0.0f;
  float min_luma = 0.0f; // 0 = black for HDR targets, a thousandth of white for SDR ones (Spline)
  bool clear = true; // Clear the whole target to `background` first
  Color background = RG_BLACK;
  float linear_white_nits = 0.0f; // Linear targets: nits of 1.0 (80 for scRGB), 0 = 203
  bool premultiply_alpha = true;
  bool flip_y = false; // For GL offscreen targets sampled with a top-left origin
};

enum class FilterKernel : uint8_t {
  Box,
  Triangle,
  Cosine,
  Hann,
  Hamming,
  Welch,
  Kaiser,
  Blackman,
  Bohman,
  Gaussian,
  Quadric,
  Sinc,
  Jinc,
  Sphinx,
  BCSpline,
  Spline16,
  Spline36,
  Spline64,
};

struct REGFX_API FilterFunction {
  FilterKernel kernel = FilterKernel::Box;
  // BCSpline: {B, C}. Kaiser: {beta = 6.33}. Blackman: {alpha = 0.16}. Gaussian: {sigma = 1}.
  // 0 selects the default.
  float params[2] = {0.0f, 0.0f};
};

struct REGFX_API FilterConfig {
  FilterFunction kernel = {};
  std::optional<FilterFunction> window = {};
  float radius = 0.0f; // 0 = natural kernel radius
  float blur = 1.0f;
  float taper = 0.0f;
  float clamp = 0.0f;    // Negative lobe suppression [0, 1]
  float antiring = 0.0f; // [0, 1]
  bool polar = false;    // EWA instead of separable

  auto isNearest() const -> bool;
};

namespace filters {
REGFX_API auto nearest() -> FilterConfig;
REGFX_API auto bilinear() -> FilterConfig;
REGFX_API auto bicubic() -> FilterConfig;
REGFX_API auto hermite() -> FilterConfig;
REGFX_API auto catmullRom() -> FilterConfig;
REGFX_API auto mitchell() -> FilterConfig;
REGFX_API auto robidoux() -> FilterConfig;
REGFX_API auto robidouxSharp() -> FilterConfig;
REGFX_API auto spline16() -> FilterConfig;
REGFX_API auto spline36() -> FilterConfig;
REGFX_API auto spline64() -> FilterConfig;
REGFX_API auto lanczos(float radius = 3.0f) -> FilterConfig;
REGFX_API auto gaussian() -> FilterConfig;
REGFX_API auto ewaLanczos() -> FilterConfig;
REGFX_API auto ewaLanczosSharp() -> FilterConfig;
REGFX_API auto ewaLanczos4Sharpest() -> FilterConfig;
REGFX_API auto ewaRobidoux() -> FilterConfig;
REGFX_API auto ewaRobidouxSharp() -> FilterConfig;
REGFX_API auto ewaHann() -> FilterConfig;
REGFX_API auto haasnSoft() -> FilterConfig;
} // namespace filters

enum class ScalingLight : uint8_t {
  Auto, // Upscale: sigmoid for SDR, nonlinear for HDR. Downscale: linear.
  Nonlinear,
  Linear,
  Sigmoid, // SDR only, falls back to Linear for HDR
};

struct REGFX_API SigmoidParams {
  float center = 0.75f;
  float slope = 6.5f;
};

enum class ToneMapping : uint8_t {
  Auto, // Spline for HDR to SDR, BT2390 for HDR to HDR
  Clip,
  Linear, // param: gain, default 1
  Spline, // param: contrast, default 0.5
  BT2390, // param: knee offset, default 1
  BT2446A,
  Reinhard, // param: contrast, default 0.5
  Mobius,   // param: knee, default 0.3
  Hable,
};

enum class GamutMapping : uint8_t {
  Clip,
  Desaturate,
  Perceptual,
  Relative,
  Highlight, // Marks out-of-gamut pixels in magenta
};

struct REGFX_API PeakDetectParams {
  bool enabled = true;
  float smoothing_period = 20.0f;    // Frames
  float scene_threshold_low = 1.0f;  // dB
  float scene_threshold_high = 3.0f; // dB
  float minimum_peak = 1.0f;         // Relative to SDR white
};

struct REGFX_API ColorMapParams {
  ToneMapping tone_mapping = ToneMapping::Auto;
  float tone_mapping_param = 0.0f; // 0 = function default
  bool inverse_tone_mapping = false;
  GamutMapping gamut_mapping = GamutMapping::Perceptual;
  float perceptual_knee = 0.70f;
  float saturation = 1.0f;
  // What drives the tone curve, [0, 1]. 1: the brightest channel. Saturation is kept and nothing
  // is left above the target peak, but saturated colours come out darker than neutral ones of
  // the same intensity. 0: the ICtCp intensity. Brightness is kept, and bright saturated colours
  // fade towards white in the gamut mapping (with GamutMapping::Clip they shift in hue instead).
  float highlight_saturation = 1.0f;
  float exposure = 1.0f;
  PeakDetectParams peak_detect = {};
};

// What peak detection remembers of one stream between its frames. A renderer that draws several
// streams is given one for each (RenderParams::peak_history): sharing one, each stream is tone
// mapped to the peaks of the others.
class REGFX_API PeakHistory final {
private:
  friend class RendererPrivate;

  Arc<Texture> state_[2];
  int current_ = 0;
  bool fresh_ = true;

public:
  // Drops what is remembered, call on seek or source change.
  void reset() { fresh_ = true; }
};

struct REGFX_API RenderParams {
  FilterConfig upscaler = filters::ewaLanczosSharp();
  FilterConfig downscaler = filters::mitchell();
  FilterConfig chroma_upscaler = filters::bilinear(); // Separable, radius <= 2
  ScalingLight scaling_light = ScalingLight::Auto;
  SigmoidParams sigmoid = {};
  ColorMapParams color_map = {};
  bool dithering = true;     // Applied to 8 and 10 bit unorm targets
  bool fast_scaling = false; // Hardware bilinear instead of the scaler passes
  PeakHistory* peak_history = nullptr; // Null: the renderer's own. Has to outlive the call only

  static auto defaults() -> RenderParams { return {}; }
  static auto highQuality() -> RenderParams;
  static auto fast() -> RenderParams;
};

struct REGFX_API FrameInfo {
  ColorSpace color = {};
  ColorRepr repr = {};
  ChromaLocation chroma_location = ChromaLocation::Unknown;
  float src_peak_nits = 0.0f;
  float dst_peak_nits = 0.0f;
  ToneMapping tone_mapping = ToneMapping::Clip;
  bool scaled = false;
  bool polar = false;
  uint32_t passes = 0;
};

class RendererPrivate;

// One renderer per video stream, or one PeakHistory per stream: peak detection remembers the
// frames before.
class REGFX_API Renderer final {
private:
  RendererPrivate* pimpl;

public:
  // Loads the video_*.rgsh bundles from `resources`. Returns nullptr on failure.
  // NOLINTNEXTLINE(readability-identifier-naming)
  static auto Create(Context* context, Resources resources, ErrorCallback error_callback = {}) -> Renderer*;

  ~Renderer();

  Renderer(const Renderer&) = delete;
  auto operator=(const Renderer&) -> Renderer& = delete;

  // Records passes into `cmd` outside of any open pass. Uses the context transient uniform buffer.
  auto render(CommandBuffer* cmd, const Frame& frame, const Target& target, const RenderParams& params = {}) -> bool;

  // Whether Frame::dolby_vision can be applied. Loads its program the first time.
  auto canReshape() -> bool;

  // Drops the renderer's own peak detection history, call on seek or source change.
  void resetState();

  auto lastFrameInfo() const -> const FrameInfo&;

  void releaseCaches();

private:
  explicit Renderer(RendererPrivate* pimpl);
};

// Fills Unknown fields the same way the renderer does.
REGFX_API auto resolveColor(const Frame& frame) -> std::pair<ColorSpace, ColorRepr>;

} // namespace regfx::video
