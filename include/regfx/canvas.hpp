#pragma once

#include <regfx/backend.hpp>
#include <regfx/color_space.hpp>
#include <regfx/effects.hpp>
#include <regfx/ftmgr.hpp>
#include <regfx/image.hpp>
#include <optional>
#include <span>
#include <variant>

namespace regfx {

/// Dash pattern of a stroke: on, off, on, off, ... lengths in local units (an odd count
/// repeats with the roles swapped, like SVG). `phase` is the distance into the pattern at
/// which a contour starts. Applies to Canvas::drawPath.
struct REGFX_API Dash {
  static constexpr uint8_t MAX_INTERVALS = 8;
  float intervals[MAX_INTERVALS] = {};
  uint8_t count = 0;
  float phase = 0.0f;

  constexpr Dash() = default;
  constexpr Dash(float on, float off, float phase_in = 0.0f) : intervals {on, off}, count(2), phase(phase_in) {}
};

struct REGFX_API Stroke {
  float width = 0;
  Cap cap = Cap::Butt;
  Join join = Join::Miter;
  float miter_limit = 4.0f;
  Dash dash = {};
};

struct REGFX_API TextureFill {
  Arc<Picture> picture;
  FilterMode sampling = FilterMode::Linear;
};

struct REGFX_API SimpleGradient {
  bool radial = false;
  Color color;
  Point start;
  Point direction;
  Color second_color;
};

/// Linear (start -> end) or radial (centre `start`, radius |end - start|) gradient.
///
/// Two stops at the ends cost a lerp per pixel. Anything else - more stops, or stops that are
/// not at 0 and 1 - is drawn through a row of a color ramp texture the context keeps: one
/// fetch per pixel whatever the number of stops. A ramp is 256 texels long, so a hard edge
/// between two stops at the same offset is 1/256 of the gradient wide.
struct REGFX_API Gradient {
  bool radial = false;
  Point start;
  Point end;
  /// Up to eight stops, held here. `stops` are their offsets in [0, 1], increasing; left at
  /// zero, the stops are spread evenly.
  uint8_t stop_count = 0;
  float stops[8] = {};
  Color colors[8];
  /// Any number of stops: when not empty, these are the stops and the eight above are not
  /// read. `stop_offsets` is as long as `stop_colors`, or empty for evenly spread stops.
  /// Both are only read during the draw call the paint is passed to.
  std::span<const Color> stop_colors;
  std::span<const float> stop_offsets;
};

struct REGFX_API ColorSource {
  std::variant<Gradient, TextureFill> fill;
};

struct REGFX_API Paint {
  Color color;
  ColorSource color_source;
  PaintStyle style = PaintStyle::Fill;
  BlendMode blend_mode = BlendMode::SrcOver;
  Stroke stroke;
  /// Applied to the source color before blending.
  Arc<ColorFilter> color_filter;
  /// Blurs the coverage of the drawn shape.
  MaskFilter mask_filter;
  /// Draws through an implicit layer filtered by this graph.
  Arc<ImageFilter> image_filter;
};

struct REGFX_API Rect {
  float min_x = 0;
  float min_y = 0;
  float max_x = 0;
  float max_y = 0;

  // NOLINTNEXTLINE(readability-identifier-naming)
  constexpr static auto MakeXYWH(float x, float y, float width, float height) -> Rect {
    return {x, y, x + width, y + height};
  }

  constexpr auto min() const -> Point {
    return {min_x, min_y};
  }

  constexpr auto max() const -> Point {
    return {max_x, max_y};
  }

  constexpr auto width() const -> float {
    return max_x - min_x;
  }

  constexpr auto height() const -> float {
    return max_y - min_y;
  }

  constexpr auto size() const -> Point {
    return {width(), height()};
  }

  constexpr auto centerX() const -> float {
    return static_cast<float>(0.5 * (static_cast<double>(min_x) + max_x));
  }

  constexpr auto centerY() const -> float {
    return static_cast<float>(0.5 * (static_cast<double>(min_y) + max_y));
  }

  constexpr auto center() const -> Point {
    return {centerX(), centerY()};
  }
};

struct REGFX_API RRect {
  Rect rect;
  Rounding rounding;
};

/// Integer pixel rectangle (left/top inclusive, right/bottom exclusive).
struct REGFX_API IRect {
  int32_t left = 0;
  int32_t top = 0;
  int32_t right = 0;
  int32_t bottom = 0;

  constexpr auto width() const -> int32_t { return right - left; }
  constexpr auto height() const -> int32_t { return bottom - top; }
  constexpr auto isEmpty() const -> bool { return right <= left || bottom <= top; }
};

/// Parameters of Canvas::saveLayer.
struct REGFX_API LayerRec {
  /// Hint for the content extent in local coordinates; tighter bounds save memory and fill rate.
  std::optional<Rect> bounds;
  /// Group opacity applied on restore.
  float alpha = 1.0f;
  /// Blend mode used to composite the layer on restore (advanced modes allowed).
  BlendMode blend_mode = BlendMode::SrcOver;
  /// Applied to the layer content on restore, after `image_filter`.
  Arc<ColorFilter> color_filter;
  /// Applied to the layer content on restore.
  Arc<ImageFilter> image_filter;
  /// Filters what is already drawn under the layer and uses it as the layer's initial content
  /// (frosted glass, CSS backdrop-filter).
  Arc<ImageFilter> backdrop;
  /// Edge handling of the backdrop at the layer bounds. Mirror (the CSS backdrop-filter edge
  /// mode) keeps edges free of the streaks Clamp produces when a line crosses the boundary.
  TileMode backdrop_tile = TileMode::Mirror;
  /// The backdrop reads what is under the layer held to SDR white (1.0). For glass with an
  /// interface on it over HDR pictures: highlights many times as bright as white stay brighter
  /// than white through any tint, and what is drawn on the glass in white is lost on them.
  bool backdrop_sdr = false;
  /// Start with a copy of what is underneath (no filter) instead of transparent.
  bool init_with_previous = false;
};

/// How drawImageRect treats texels outside `src`.
enum class SrcRectConstraint : uint8_t {
  /// Never sample outside `src` (needed for atlases / sprite sheets).
  Strict,
  /// May bleed up to one filter radius; slightly faster.
  Fast,
};

struct REGFX_API EngineGlyph {
  Glyph glyph;
  //Texture atlas;
};

class Path; // <regfx/path.hpp>
class Paragraph;

enum class ClipOp {
  Intersect,
  Difference,
};

class CanvasPrivate;

class REGFX_API Canvas {
private:
  CanvasPrivate* pimpl;

public:
  Canvas();
  ~Canvas();

  Canvas(const Canvas&) = delete;
  auto operator=(const Canvas&) -> Canvas& = delete;

  void setContext(Context* context);
  auto getContext() const -> Context*;

  /// Clears all canvas commands. Drawing goes over what the surface holds until it is cleared. On a
  /// surface that is encoded at the end (PQ, HLG, scRGB with SDR white off 1.0) that is what this
  /// canvas drew on it, for as long as it is given the same one, and not what others put there.
  void setSurface(Arc<Texture> surface, const SurfaceProps& props = {});
  auto getSurface() const -> Arc<Texture>;
  auto getSurfaceProps() const -> const SurfaceProps&;

  void reset();
  void encodeCommands(CommandBuffer* command_encoder);

  /// Doesn't perform blending. This command replaces all pixels.
  /// Ignores clip.
  void clearColor(const Color& color);

  auto save() -> uint32_t;
  void restore(uint32_t pos);
  void restore();

  /// Redirects drawing into an offscreen layer that is filtered and composited on restore().
  /// Returns the save count to restore to, like save().
  auto saveLayer(const LayerRec& rec) -> uint32_t;
  /// Skia-style overload: `paint` supplies alpha, blend mode, color filter and image filter.
  auto saveLayer(std::optional<Rect> bounds, const Paint* paint) -> uint32_t;
  auto saveLayerAlpha(std::optional<Rect> bounds, float alpha) -> uint32_t;
  /// Number of saves (including layers) on the stack.
  auto getSaveCount() const -> uint32_t;

  /// Pictures drawn from here until the matching restore() show at most `headroom` multiples of
  /// SDR white: brighter ones are tone mapped into it (ToneMapHeadroom), on top of the surface's
  /// own limit (SurfaceProps::hdr_headroom). Only ever narrows, like a clip; 1 keeps a part of
  /// the interface at SDR, whatever the display can do. Other draws are colors at most SDR white
  /// and are not affected.
  void limitHeadroom(float headroom);
  /// The headroom pictures are fitted into where the canvas draws now; 0 for no limit.
  auto getHeadroomLimit() const -> float;

  auto getTransform() const -> Matrix2D;

  void translate(float dx, float dy);
  void scale(float sx, float sy);
  void skew(float kx, float ky);
  void rotate(float angle);
  void concat(const Matrix2D& matrix);

  void clipRect(const Rect& rect, ClipOp clip_op = ClipOp::Intersect);
  void clipRoundedRect(const RRect& rrect, ClipOp clip_op = ClipOp::Intersect);
  void clipPath(const Path& path, ClipOp clip_op = ClipOp::Intersect);

  void drawRect(const Paint& paint, const Rect& rect);
  void drawRoundedRect(const Paint& paint, const RRect& rrect);
  void drawCircle(const Paint& paint, Point center, float radius);
  void drawPath(const Paint& paint, const Path& path);

  /// Rounded rect shadow (CSS box-shadow), drawn analytically in one pass.
  void drawBoxShadow(const RRect& box, const BoxShadow& shadow);

  /// Draws `image` with its top-left corner at `pos`. `paint` (optional) supplies alpha, blend
  /// mode, color filter, mask/image filters; alpha-only images are tinted with paint.color.
  void drawImage(const Arc<Image>& image, Point pos, const SamplingOptions& sampling = {}, const Paint* paint = nullptr);
  void drawImageRect(const Arc<Image>& image, const Rect& dst, const SamplingOptions& sampling = {}, const Paint* paint = nullptr);
  void drawImageRect(const Arc<Image>& image, const Rect& src, const Rect& dst, const SamplingOptions& sampling = {},
                     const Paint* paint = nullptr, SrcRectConstraint constraint = SrcRectConstraint::Strict);
  /// Image clipped to an anti-aliased rounded rect (avatars, cards) without a clip mask.
  void drawImageRRect(const Arc<Image>& image, const Rect& src, const RRect& dst, const SamplingOptions& sampling = {},
                      const Paint* paint = nullptr);
  /// Nine-patch: corners keep their size, edges stretch along one axis, center in both.
  /// `center` is in image pixels.
  void drawImageNine(const Arc<Image>& image, const IRect& center, const Rect& dst,
                     FilterMode filter = FilterMode::Linear, const Paint* paint = nullptr);
  /// Fills `dst` with the image repeated/mirrored/clamped; `local` maps image pixels to
  /// local coordinates (identity = image at origin).
  void drawImageTiled(const Arc<Image>& image, const Rect& dst, TileMode tile_x, TileMode tile_y,
                      const Matrix2D& local = {}, const SamplingOptions& sampling = {}, const Paint* paint = nullptr);

  /// UTF-8. Shaped with HarfBuzz (kerning, ligatures, bidi, complex scripts) using only `font`,
  /// `pos` is the left end of the baseline. For rich text, fallback and wrapping use Paragraph.
  void drawText(const Paint& paint, const Font& font, const Point& pos, std::string_view text);

  /// UTF-32
  void drawText(const Paint& paint, const Font& font, const Point& pos, std::u32string_view text);

  /// Draws positioned glyphs (by glyph index) of one font. Positions are baseline origins
  /// relative to `origin`. Color glyphs (emoji) keep their own colors and only use paint alpha;
  /// COLR glyphs that paint with the text color take paint.color for it.
  void drawGlyphs(const Paint& paint, const Font& font, Point origin,
                  std::span<const uint32_t> glyphs, std::span<const Point> positions);

  /// Same as paragraph.paint(*this, offset).
  void drawParagraph(const Paragraph& paragraph, Point offset);

  /// The size, in pixels, of the cells draws are sorted into batches by (32 by default).
  /// Draws that share no pixel are batched whatever the size; it only bounds the work: a cell
  /// tells the draws in it apart up to a number of them, and a draw is looked up in every
  /// cell it touches. Smaller cells suit many small shapes packed tightly.
  void setGridCellSize(uint32_t cell_size);
  auto getGridCellSize() const -> uint32_t;
};

} // namespace regfx
