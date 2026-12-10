#include "colr_paint.hpp"

#include FT_OUTLINE_H

#include <hb-ot.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <type_traits>

namespace regfx {

namespace {

constexpr float INF = std::numeric_limits<float>::infinity();
constexpr float UNIT_TO_PIXEL = 1.0f / static_cast<float>(COLR_UNITS_PER_PIXEL);

/// x' = xx*x + xy*y + dx, y' = yx*x + yy*y + dy (the order of hb_paint_push_transform).
struct Affine {
  float xx = 1.0f, yx = 0.0f, xy = 0.0f, yy = 1.0f, dx = 0.0f, dy = 0.0f;

  auto mapX(float x, float y) const -> float { return xx * x + xy * y + dx; }
  auto mapY(float x, float y) const -> float { return yx * x + yy * y + dy; }

  /// `this` after `t`: t is applied first.
  auto operator*(const Affine& t) const -> Affine {
    return {xx * t.xx + xy * t.yx, yx * t.xx + yy * t.yx, xx * t.xy + xy * t.yy,
            yx * t.xy + yy * t.yy, xx * t.dx + xy * t.dy + dx, yx * t.dx + yy * t.dy + dy};
  }

  auto invert(Affine& out) const -> bool {
    const double det = static_cast<double>(xx) * yy - static_cast<double>(xy) * yx;
    if (!std::isfinite(det) || std::abs(det) < 1e-12) return false;
    const double inv = 1.0 / det;
    out.xx = static_cast<float>(yy * inv);
    out.xy = static_cast<float>(-xy * inv);
    out.yx = static_cast<float>(-yx * inv);
    out.yy = static_cast<float>(xx * inv);
    out.dx = static_cast<float>((static_cast<double>(xy) * dy - static_cast<double>(yy) * dx) * inv);
    out.dy = static_cast<float>((static_cast<double>(yx) * dx - static_cast<double>(xx) * dy) * inv);
    return true;
  }
};

/// Box in pixels; the default one is empty, Rect::infinite() is no bound at all.
struct Rect {
  float x0 = INF, y0 = INF, x1 = -INF, y1 = -INF;

  static auto infinite() -> Rect { return {-INF, -INF, INF, INF}; }
  auto empty() const -> bool { return !(x0 < x1 && y0 < y1); }
  auto bounded() const -> bool { return std::isfinite(x0) && std::isfinite(y0) && std::isfinite(x1) && std::isfinite(y1); }
  void add(float x, float y) {
    x0 = std::min(x0, x);
    y0 = std::min(y0, y);
    x1 = std::max(x1, x);
    y1 = std::max(y1, y);
  }
  void add(const Rect& r) {
    if (r.empty()) return;
    x0 = std::min(x0, r.x0);
    y0 = std::min(y0, r.y0);
    x1 = std::max(x1, r.x1);
    y1 = std::max(y1, r.y1);
  }
  auto intersect(const Rect& r) const -> Rect {
    return {std::max(x0, r.x0), std::max(y0, r.y0), std::min(x1, r.x1), std::min(y1, r.y1)};
  }
};

/// Whole pixels, [x0, x1) x [y0, y1).
struct IRect {
  int x0 = 0, y0 = 0, x1 = 0, y1 = 0;

  auto empty() const -> bool { return x0 >= x1 || y0 >= y1; }
  auto intersect(const IRect& r) const -> IRect {
    return {std::max(x0, r.x0), std::max(y0, r.y0), std::min(x1, r.x1), std::min(y1, r.y1)};
  }
};

auto TransformedRect(const Affine& m, float x0, float y0, float x1, float y1) -> Rect {
  Rect r;
  r.add(m.mapX(x0, y0), m.mapY(x0, y0));
  r.add(m.mapX(x1, y0), m.mapY(x1, y0));
  r.add(m.mapX(x0, y1), m.mapY(x0, y1));
  r.add(m.mapX(x1, y1), m.mapY(x1, y1));
  return r;
}

// ---------------------------------------------------------------------------------------------
// Outlines: hb_draw output mapped to device pixels, as a box or as an FT_Outline
// ---------------------------------------------------------------------------------------------

using FtTag = std::remove_pointer_t<decltype(FT_Outline::tags)>;
using FtContour = std::remove_pointer_t<decltype(FT_Outline::contours)>;
constexpr size_t MAX_OUTLINE_POINTS = 32767; // n_points is a short in older FreeTypes

struct OutlineBuilder {
  Affine m;
  /// Box of the mapped points (control points included: a superset of the outline).
  Rect box;
  /// Also collect the FT_Outline (otherwise only `box`).
  bool build = false;
  std::vector<FT_Vector> points;
  std::vector<FtTag> tags;
  std::vector<FtContour> contours;
  size_t contour_start = 0;

  /// Empty again, for points mapped by `matrix` (the storage is kept).
  void reset(const Affine& matrix) {
    m = matrix;
    box = {};
    build = true;
    points.clear();
    tags.clear();
    contours.clear();
    contour_start = 0;
  }

  void point(float x, float y, FtTag tag) {
    const float px = m.mapX(x, y);
    const float py = m.mapY(x, y);
    box.add(px, py);
    if (!build) return;
    constexpr float LIMIT = 1.0e6f; // far beyond any glyph, well inside 26.6 range
    points.push_back({static_cast<FT_Pos>(std::floor(std::clamp(px, -LIMIT, LIMIT) * 64.0f + 0.5f)),
                      static_cast<FT_Pos>(std::floor(std::clamp(py, -LIMIT, LIMIT) * 64.0f + 0.5f))});
    tags.push_back(tag);
  }

  void endContour() {
    if (!build) return;
    if (points.size() > contour_start) {
      contours.push_back(static_cast<FtContour>(points.size() - 1));
    }
    contour_start = points.size();
  }

  auto outline() -> FT_Outline {
    FT_Outline o {};
    o.n_points = static_cast<decltype(o.n_points)>(points.size());
    o.n_contours = static_cast<decltype(o.n_contours)>(contours.size());
    o.points = points.data();
    o.tags = tags.data();
    o.contours = contours.data();
    o.flags = FT_OUTLINE_NONE;
    return o;
  }
};

void DrawMoveTo(hb_draw_funcs_t*, void* data, hb_draw_state_t*, float x, float y, void*) {
  auto* b = static_cast<OutlineBuilder*>(data);
  b->endContour();
  b->point(x, y, FT_CURVE_TAG_ON);
}

void DrawLineTo(hb_draw_funcs_t*, void* data, hb_draw_state_t*, float x, float y, void*) {
  static_cast<OutlineBuilder*>(data)->point(x, y, FT_CURVE_TAG_ON);
}

void DrawQuadTo(hb_draw_funcs_t*, void* data, hb_draw_state_t*, float cx, float cy, float x, float y, void*) {
  auto* b = static_cast<OutlineBuilder*>(data);
  b->point(cx, cy, FT_CURVE_TAG_CONIC);
  b->point(x, y, FT_CURVE_TAG_ON);
}

void DrawCubicTo(hb_draw_funcs_t*, void* data, hb_draw_state_t*, float c1x, float c1y, float c2x, float c2y,
                 float x, float y, void*) {
  auto* b = static_cast<OutlineBuilder*>(data);
  b->point(c1x, c1y, FT_CURVE_TAG_CUBIC);
  b->point(c2x, c2y, FT_CURVE_TAG_CUBIC);
  b->point(x, y, FT_CURVE_TAG_ON);
}

void DrawClosePath(hb_draw_funcs_t*, void* data, hb_draw_state_t*, void*) {
  static_cast<OutlineBuilder*>(data)->endContour();
}

auto OutlineFuncs() -> hb_draw_funcs_t* {
  static hb_draw_funcs_t* funcs = [] {
    hb_draw_funcs_t* f = hb_draw_funcs_create();
    hb_draw_funcs_set_move_to_func(f, DrawMoveTo, nullptr, nullptr);
    hb_draw_funcs_set_line_to_func(f, DrawLineTo, nullptr, nullptr);
    hb_draw_funcs_set_quadratic_to_func(f, DrawQuadTo, nullptr, nullptr);
    hb_draw_funcs_set_cubic_to_func(f, DrawCubicTo, nullptr, nullptr);
    hb_draw_funcs_set_close_path_func(f, DrawClosePath, nullptr, nullptr);
    hb_draw_funcs_make_immutable(f);
    return f;
  }();
  return funcs;
}

// ---------------------------------------------------------------------------------------------
// Colors
// ---------------------------------------------------------------------------------------------

/// Premultiplied RGBA, 0..1, sRGB-encoded channels (COLR colors are blended as such, like
/// browsers do).
struct Rgba {
  float r = 0.0f, g = 0.0f, b = 0.0f, a = 0.0f;
};

auto Premultiplied(hb_color_t c) -> Rgba {
  const float a = static_cast<float>(hb_color_get_alpha(c)) / 255.0f;
  return {static_cast<float>(hb_color_get_red(c)) / 255.0f * a, static_cast<float>(hb_color_get_green(c)) / 255.0f * a,
          static_cast<float>(hb_color_get_blue(c)) / 255.0f * a, a};
}

auto Lerp(const Rgba& a, const Rgba& b, float t) -> Rgba {
  return {a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t, a.a + (b.a - a.a) * t};
}

/// A color line: stops sorted by offset, and its extend mode. Colors are interpolated
/// premultiplied, as COLRv1 asks.
class ColorLine {
public:
  explicit ColorLine(hb_color_line_t* line) {
    const unsigned int count = hb_color_line_get_color_stops(line, 0, nullptr, nullptr);
    std::vector<hb_color_stop_t> raw(count);
    unsigned int got = count;
    hb_color_line_get_color_stops(line, 0, &got, raw.data());
    raw.resize(got);
    std::ranges::stable_sort(raw, {}, &hb_color_stop_t::offset);
    stops_.reserve(raw.size());
    for (const hb_color_stop_t& stop : raw) {
      if (!std::isfinite(stop.offset)) continue;
      stops_.push_back({stop.offset, Premultiplied(stop.color)});
    }
    extend_ = hb_color_line_get_extend(line);
  }

  auto empty() const -> bool { return stops_.empty(); }

  auto at(float t) const -> Rgba {
    const float first = stops_.front().offset;
    const float last = stops_.back().offset;
    const float range = last - first;
    if (!std::isfinite(t)) return t > 0 ? stops_.back().color : stops_.front().color;
    if (range <= 0.0f) return t < first ? stops_.front().color : stops_.back().color;
    // Repeat and reflect take the span of the stops as the period (as Skia and HarfBuzz's
    // cairo backend do when stops lie outside 0..1).
    float u = (t - first) / range;
    switch (extend_) {
      case HB_PAINT_EXTEND_REPEAT:
        u -= std::floor(u);
        break;
      case HB_PAINT_EXTEND_REFLECT: {
        u = std::fmod(std::abs(u), 2.0f);
        if (u > 1.0f) u = 2.0f - u;
        break;
      }
      default:
        u = std::clamp(u, 0.0f, 1.0f);
        break;
    }
    t = first + u * range;
    if (t <= first) return stops_.front().color;
    if (t >= last) return stops_.back().color;
    // A few stops: a linear scan. Equal offsets make hard stops: the later one wins past it.
    size_t i = 1;
    while (i < stops_.size() && stops_[i].offset < t) ++i;
    const Stop& a = stops_[i - 1];
    const Stop& b = stops_[i];
    const float span = b.offset - a.offset;
    return span > 0.0f ? Lerp(a.color, b.color, (t - a.offset) / span) : b.color;
  }

private:
  struct Stop {
    float offset;
    Rgba color;
  };
  std::vector<Stop> stops_;
  hb_paint_extend_t extend_ = HB_PAINT_EXTEND_PAD;
};

auto LineUsesForeground(hb_color_line_t* line) -> bool {
  const unsigned int count = hb_color_line_get_color_stops(line, 0, nullptr, nullptr);
  std::vector<hb_color_stop_t> stops(count);
  unsigned int got = count;
  hb_color_line_get_color_stops(line, 0, &got, stops.data());
  for (unsigned int i = 0; i < got; ++i) {
    if (stops[i].is_foreground) return true;
  }
  return false;
}

// ---------------------------------------------------------------------------------------------
// Compositing (W3C Compositing and Blending, premultiplied)
// ---------------------------------------------------------------------------------------------

auto BlendSeparable(hb_paint_composite_mode_t mode, float cb, float cs) -> float {
  switch (mode) {
    case HB_PAINT_COMPOSITE_MODE_MULTIPLY:
      return cb * cs;
    case HB_PAINT_COMPOSITE_MODE_SCREEN:
      return cb + cs - cb * cs;
    case HB_PAINT_COMPOSITE_MODE_OVERLAY:
      return cb <= 0.5f ? 2.0f * cs * cb : 1.0f - 2.0f * (1.0f - cs) * (1.0f - cb);
    case HB_PAINT_COMPOSITE_MODE_DARKEN:
      return std::min(cb, cs);
    case HB_PAINT_COMPOSITE_MODE_LIGHTEN:
      return std::max(cb, cs);
    case HB_PAINT_COMPOSITE_MODE_COLOR_DODGE:
      if (cb <= 0.0f) return 0.0f;
      if (cs >= 1.0f) return 1.0f;
      return std::min(1.0f, cb / (1.0f - cs));
    case HB_PAINT_COMPOSITE_MODE_COLOR_BURN:
      if (cb >= 1.0f) return 1.0f;
      if (cs <= 0.0f) return 0.0f;
      return 1.0f - std::min(1.0f, (1.0f - cb) / cs);
    case HB_PAINT_COMPOSITE_MODE_HARD_LIGHT:
      return cs <= 0.5f ? 2.0f * cs * cb : 1.0f - 2.0f * (1.0f - cs) * (1.0f - cb);
    case HB_PAINT_COMPOSITE_MODE_SOFT_LIGHT: {
      if (cs <= 0.5f) return cb - (1.0f - 2.0f * cs) * cb * (1.0f - cb);
      const float d = cb <= 0.25f ? ((16.0f * cb - 12.0f) * cb + 4.0f) * cb : std::sqrt(cb);
      return cb + (2.0f * cs - 1.0f) * (d - cb);
    }
    case HB_PAINT_COMPOSITE_MODE_DIFFERENCE:
      return std::abs(cb - cs);
    case HB_PAINT_COMPOSITE_MODE_EXCLUSION:
      return cb + cs - 2.0f * cb * cs;
    default:
      return cs;
  }
}

struct Rgb {
  float r, g, b;
};

auto Lum(const Rgb& c) -> float { return 0.3f * c.r + 0.59f * c.g + 0.11f * c.b; }

auto ClipColor(Rgb c) -> Rgb {
  const float l = Lum(c);
  const float n = std::min({c.r, c.g, c.b});
  const float x = std::max({c.r, c.g, c.b});
  if (n < 0.0f && l - n > 0.0f) {
    c = {l + (c.r - l) * l / (l - n), l + (c.g - l) * l / (l - n), l + (c.b - l) * l / (l - n)};
  }
  if (x > 1.0f && x - l > 0.0f) {
    c = {l + (c.r - l) * (1.0f - l) / (x - l), l + (c.g - l) * (1.0f - l) / (x - l), l + (c.b - l) * (1.0f - l) / (x - l)};
  }
  return c;
}

auto SetLum(const Rgb& c, float l) -> Rgb {
  const float d = l - Lum(c);
  return ClipColor({c.r + d, c.g + d, c.b + d});
}

auto Sat(const Rgb& c) -> float { return std::max({c.r, c.g, c.b}) - std::min({c.r, c.g, c.b}); }

auto SetSat(Rgb c, float s) -> Rgb {
  float* ch[3] = {&c.r, &c.g, &c.b};
  std::sort(ch, ch + 3, [](const float* a, const float* b) { return *a < *b; });
  float& mn = *ch[0];
  float& mid = *ch[1];
  float& mx = *ch[2];
  if (mx > mn) {
    mid = (mid - mn) * s / (mx - mn);
    mx = s;
  } else {
    mid = 0.0f;
    mx = 0.0f;
  }
  mn = 0.0f;
  return c;
}

auto BlendNonSeparable(hb_paint_composite_mode_t mode, const Rgb& cb, const Rgb& cs) -> Rgb {
  switch (mode) {
    case HB_PAINT_COMPOSITE_MODE_HSL_HUE:
      return SetLum(SetSat(cs, Sat(cb)), Lum(cb));
    case HB_PAINT_COMPOSITE_MODE_HSL_SATURATION:
      return SetLum(SetSat(cb, Sat(cs)), Lum(cb));
    case HB_PAINT_COMPOSITE_MODE_HSL_COLOR:
      return SetLum(cs, Lum(cb));
    default: // HB_PAINT_COMPOSITE_MODE_HSL_LUMINOSITY
      return SetLum(cb, Lum(cs));
  }
}

auto Composite(hb_paint_composite_mode_t mode, const Rgba& s, const Rgba& d) -> Rgba {
  const auto pd = [](const Rgba& c, float fs, const Rgba& e, float fd) -> Rgba {
    return {c.r * fs + e.r * fd, c.g * fs + e.g * fd, c.b * fs + e.b * fd, c.a * fs + e.a * fd};
  };
  switch (mode) {
    case HB_PAINT_COMPOSITE_MODE_CLEAR:
      return {};
    case HB_PAINT_COMPOSITE_MODE_SRC:
      return s;
    case HB_PAINT_COMPOSITE_MODE_DEST:
      return d;
    case HB_PAINT_COMPOSITE_MODE_SRC_OVER:
      return pd(s, 1.0f, d, 1.0f - s.a);
    case HB_PAINT_COMPOSITE_MODE_DEST_OVER:
      return pd(s, 1.0f - d.a, d, 1.0f);
    case HB_PAINT_COMPOSITE_MODE_SRC_IN:
      return pd(s, d.a, d, 0.0f);
    case HB_PAINT_COMPOSITE_MODE_DEST_IN:
      return pd(s, 0.0f, d, s.a);
    case HB_PAINT_COMPOSITE_MODE_SRC_OUT:
      return pd(s, 1.0f - d.a, d, 0.0f);
    case HB_PAINT_COMPOSITE_MODE_DEST_OUT:
      return pd(s, 0.0f, d, 1.0f - s.a);
    case HB_PAINT_COMPOSITE_MODE_SRC_ATOP:
      return pd(s, d.a, d, 1.0f - s.a);
    case HB_PAINT_COMPOSITE_MODE_DEST_ATOP:
      return pd(s, 1.0f - d.a, d, s.a);
    case HB_PAINT_COMPOSITE_MODE_XOR:
      return pd(s, 1.0f - d.a, d, 1.0f - s.a);
    case HB_PAINT_COMPOSITE_MODE_PLUS:
      return {std::min(1.0f, s.r + d.r), std::min(1.0f, s.g + d.g), std::min(1.0f, s.b + d.b), std::min(1.0f, s.a + d.a)};
    default:
      break;
  }
  // Blend modes: co = cs * (1 - ab) + cb * (1 - as) + as * ab * B(Cb, Cs), on unpremultiplied B.
  const float as = s.a;
  const float ab = d.a;
  const float ao = as + ab - as * ab;
  if (as <= 0.0f) return d;
  if (ab <= 0.0f) return s;
  const Rgb cs {s.r / as, s.g / as, s.b / as};
  const Rgb cb {d.r / ab, d.g / ab, d.b / ab};
  Rgb blended;
  if (mode >= HB_PAINT_COMPOSITE_MODE_HSL_HUE) {
    blended = BlendNonSeparable(mode, cb, cs);
  } else {
    blended = {BlendSeparable(mode, cb.r, cs.r), BlendSeparable(mode, cb.g, cs.g), BlendSeparable(mode, cb.b, cs.b)};
  }
  const float both = as * ab;
  return {s.r * (1.0f - ab) + d.r * (1.0f - as) + both * blended.r,
          s.g * (1.0f - ab) + d.g * (1.0f - as) + both * blended.g,
          s.b * (1.0f - ab) + d.b * (1.0f - as) + both * blended.b, ao};
}

// ---------------------------------------------------------------------------------------------
// Pass 1: what the glyph covers and whether it uses the text color
// ---------------------------------------------------------------------------------------------

struct Analyzer {
  std::vector<Affine> transforms;
  std::vector<Rect> clips;
  Rect painted;
  bool unbounded = false;
  bool uses_foreground = false;
  /// Track what is painted where (painted, unbounded): false when only uses_foreground is asked.
  bool bounds = true;
  /// Per push_group, in the order they come: 1 when the group is popped with SRC_OVER and no
  /// group directly inside it is popped otherwise, so that its content can be painted straight
  /// into the surface under it (Renderer::pushGroup).
  std::vector<uint8_t> group_direct;
  /// The open groups: their index in group_direct.
  std::vector<size_t> open_groups;

  Analyzer(const Affine& base) {
    transforms.push_back(base);
    clips.push_back(Rect::infinite());
  }

  void paint() {
    const Rect& clip = clips.back();
    if (!clip.bounded()) {
      unbounded = true;
    } else {
      painted.add(clip);
    }
  }
};

void APushTransform(hb_paint_funcs_t*, void* data, float xx, float yx, float xy, float yy, float dx, float dy, void*) {
  auto* a = static_cast<Analyzer*>(data);
  a->transforms.push_back(a->transforms.back() * Affine {xx, yx, xy, yy, dx, dy});
}

void APopTransform(hb_paint_funcs_t*, void* data, void*) {
  auto* a = static_cast<Analyzer*>(data);
  if (a->transforms.size() > 1) a->transforms.pop_back();
}

void APushClipGlyph(hb_paint_funcs_t*, void* data, hb_codepoint_t glyph, hb_font_t* font, void*) {
  auto* a = static_cast<Analyzer*>(data);
  if (!a->bounds) {
    a->clips.push_back(Rect::infinite());
    return;
  }
  OutlineBuilder builder;
  builder.m = a->transforms.back();
  hb_font_draw_glyph(font, glyph, OutlineFuncs(), &builder);
  a->clips.push_back(builder.box.intersect(a->clips.back()));
}

void APushClipRect(hb_paint_funcs_t*, void* data, float x0, float y0, float x1, float y1, void*) {
  auto* a = static_cast<Analyzer*>(data);
  a->clips.push_back(TransformedRect(a->transforms.back(), x0, y0, x1, y1).intersect(a->clips.back()));
}

void APopClip(hb_paint_funcs_t*, void* data, void*) {
  auto* a = static_cast<Analyzer*>(data);
  if (a->clips.size() > 1) a->clips.pop_back();
}

void AColor(hb_paint_funcs_t*, void* data, hb_bool_t is_foreground, hb_color_t, void*) {
  auto* a = static_cast<Analyzer*>(data);
  a->uses_foreground |= is_foreground != 0;
  a->paint();
}

void ALinear(hb_paint_funcs_t*, void* data, hb_color_line_t* line, float, float, float, float, float, float, void*) {
  auto* a = static_cast<Analyzer*>(data);
  a->uses_foreground |= LineUsesForeground(line);
  a->paint();
}

void ARadial(hb_paint_funcs_t*, void* data, hb_color_line_t* line, float, float, float, float, float, float, void*) {
  auto* a = static_cast<Analyzer*>(data);
  a->uses_foreground |= LineUsesForeground(line);
  a->paint();
}

void ASweep(hb_paint_funcs_t*, void* data, hb_color_line_t* line, float, float, float, float, void*) {
  auto* a = static_cast<Analyzer*>(data);
  a->uses_foreground |= LineUsesForeground(line);
  a->paint();
}

void APushGroup(hb_paint_funcs_t*, void* data, void*) {
  auto* a = static_cast<Analyzer*>(data);
  a->open_groups.push_back(a->group_direct.size());
  a->group_direct.push_back(1);
}

void APopGroup(hb_paint_funcs_t*, void* data, hb_paint_composite_mode_t mode, void*) {
  auto* a = static_cast<Analyzer*>(data);
  if (a->open_groups.empty()) return;
  const size_t index = a->open_groups.back();
  a->open_groups.pop_back();
  if (mode != HB_PAINT_COMPOSITE_MODE_SRC_OVER) {
    a->group_direct[index] = 0;
    // Composited onto what the parent group alone painted: the parent needs a surface too.
    if (!a->open_groups.empty()) a->group_direct[a->open_groups.back()] = 0;
  }
}

auto AnalyzerFuncs() -> hb_paint_funcs_t* {
  static hb_paint_funcs_t* funcs = [] {
    hb_paint_funcs_t* f = hb_paint_funcs_create();
    hb_paint_funcs_set_push_transform_func(f, APushTransform, nullptr, nullptr);
    hb_paint_funcs_set_pop_transform_func(f, APopTransform, nullptr, nullptr);
    hb_paint_funcs_set_push_clip_glyph_func(f, APushClipGlyph, nullptr, nullptr);
    hb_paint_funcs_set_push_clip_rectangle_func(f, APushClipRect, nullptr, nullptr);
    hb_paint_funcs_set_pop_clip_func(f, APopClip, nullptr, nullptr);
    hb_paint_funcs_set_color_func(f, AColor, nullptr, nullptr);
    hb_paint_funcs_set_linear_gradient_func(f, ALinear, nullptr, nullptr);
    hb_paint_funcs_set_radial_gradient_func(f, ARadial, nullptr, nullptr);
    hb_paint_funcs_set_sweep_gradient_func(f, ASweep, nullptr, nullptr);
    hb_paint_funcs_set_push_group_func(f, APushGroup, nullptr, nullptr);
    hb_paint_funcs_set_pop_group_func(f, APopGroup, nullptr, nullptr);
    hb_paint_funcs_make_immutable(f);
    return f;
  }();
  return funcs;
}

// ---------------------------------------------------------------------------------------------
// Pass 2: rendering
// ---------------------------------------------------------------------------------------------

class Renderer {
public:
  /// `group_direct`: Analyzer::group_direct of the same glyph.
  Renderer(FT_Library library, const Affine& base, uint32_t width, uint32_t height, const std::vector<uint8_t>& group_direct)
      : library_(library), width_(static_cast<int>(width)), height_(static_cast<int>(height)), group_direct_(group_direct) {
    transforms_.push_back(base);
    Clip root;
    root.box = {0, 0, width_, height_};
    root.full = true;
    clips_.push_back(std::move(root));
    surfaces_.push_back(newSurface());
  }

  /// Premultiplied RGBA of every pixel, width * height * 4.
  auto output() const -> const std::vector<float>& { return surfaces_.front().pixels; }

  void pushTransform(const Affine& t) { transforms_.push_back(transforms_.back() * t); }
  void popTransform() {
    if (transforms_.size() > 1) transforms_.pop_back();
  }

  void pushClipGlyph(hb_font_t* font, hb_codepoint_t glyph) {
    builder_.reset(transforms_.back());
    hb_font_draw_glyph(font, glyph, OutlineFuncs(), &builder_);
    builder_.endContour();
    pushClipOutline();
  }

  void pushClipRect(float x0, float y0, float x1, float y1) {
    builder_.reset(transforms_.back());
    builder_.point(x0, y0, FT_CURVE_TAG_ON);
    builder_.point(x1, y0, FT_CURVE_TAG_ON);
    builder_.point(x1, y1, FT_CURVE_TAG_ON);
    builder_.point(x0, y1, FT_CURVE_TAG_ON);
    builder_.endContour();
    pushClipOutline();
  }

  void popClip() {
    if (clips_.size() <= 1) return;
    mask_pool_.push_back(std::move(clips_.back().mask));
    clips_.pop_back();
  }

  void pushGroup() {
    // A group the analyzer found to be popped with SRC_OVER, with nothing but SRC_OVER inside
    // it, paints straight into the surface below: source-over is associative. HarfBuzz makes
    // one of these for every layer of a PaintColrLayers, i.e. for almost every layer of an emoji.
    const bool direct = next_group_ < group_direct_.size() && group_direct_[next_group_] != 0;
    ++next_group_;
    groups_.push_back(direct);
    if (!direct) surfaces_.push_back(newSurface());
  }

  void popGroup(hb_paint_composite_mode_t mode) {
    if (groups_.empty()) return;
    const bool direct = groups_.back();
    groups_.pop_back();
    if (direct || surfaces_.size() < 2) return;
    Surface src = std::move(surfaces_.back());
    surfaces_.pop_back();
    Surface& dst = surfaces_.back();
    const Clip& clip = clips_.back();
    // Where the group is transparent most modes leave the backdrop as it is: only what the
    // group painted needs compositing then. The others (CLEAR, SRC, the IN modes, DEST_ATOP)
    // clear the backdrop there too, within the clip.
    const bool keeps_backdrop = mode != HB_PAINT_COMPOSITE_MODE_CLEAR && mode != HB_PAINT_COMPOSITE_MODE_SRC &&
                                mode != HB_PAINT_COMPOSITE_MODE_SRC_IN && mode != HB_PAINT_COMPOSITE_MODE_DEST_IN &&
                                mode != HB_PAINT_COMPOSITE_MODE_SRC_OUT && mode != HB_PAINT_COMPOSITE_MODE_DEST_ATOP;
    const IRect region = keeps_backdrop ? clip.box.intersect(src.dirty) : clip.box;
    if (!region.empty()) {
      forEachCovered(region, [&](size_t i, float coverage) {
        float* d = &dst.pixels[i * 4];
        const float* s4 = &src.pixels[i * 4];
        float* const out4 = d;
        if (mode == HB_PAINT_COMPOSITE_MODE_SRC_OVER) {
          const float keep = 1.0f - s4[3] * coverage;
          for (int c = 0; c < 4; ++c) out4[c] = s4[c] * coverage + d[c] * keep;
          return;
        }
        const Rgba s {s4[0], s4[1], s4[2], s4[3]};
        const Rgba before {d[0], d[1], d[2], d[3]};
        Rgba out = Composite(mode, s, before);
        if (coverage < 1.0f) out = Lerp(before, out, coverage);
        out4[0] = out.r;
        out4[1] = out.g;
        out4[2] = out.b;
        out4[3] = out.a;
      });
      dst.dirty = Union(dst.dirty, region);
    }
    releaseSurface(std::move(src));
  }

  void fillSolid(hb_color_t color) {
    const Rgba c = Premultiplied(color);
    if (c.a <= 0.0f) return;
    Surface& dst = surfaces_.back();
    const Clip& clip = clips_.back();
    forEachCovered(clip.box, [&](size_t i, float coverage) {
      float* d = &dst.pixels[i * 4];
      const float keep = 1.0f - c.a * coverage;
      d[0] = c.r * coverage + d[0] * keep;
      d[1] = c.g * coverage + d[1] * keep;
      d[2] = c.b * coverage + d[2] * keep;
      d[3] = c.a * coverage + d[3] * keep;
    });
    dst.dirty = Union(dst.dirty, clip.box);
  }

  void fillLinear(hb_color_line_t* line, float x0, float y0, float x1, float y1, float x2, float y2) {
    const ColorLine colors(line);
    if (colors.empty()) return;
    // The gradient runs from p0 towards p1 projected onto the normal of p0->p2: lines of equal
    // color are parallel to p0->p2.
    const float vx = x2 - x0;
    const float vy = y2 - y0;
    float gx = x1 - x0;
    float gy = y1 - y0;
    const float vv = vx * vx + vy * vy;
    if (vv > 0.0f) {
      const float nx = -vy;
      const float ny = vx;
      const float k = (gx * nx + gy * ny) / vv;
      gx = nx * k;
      gy = ny * k;
    }
    const float gg = gx * gx + gy * gy;
    if (!(gg > 0.0f) || !std::isfinite(gg)) return; // degenerate: paints nothing
    fillMapped([&](float x, float y) { return colors.at(((x - x0) * gx + (y - y0) * gy) / gg); });
  }

  void fillRadial(hb_color_line_t* line, float cx0, float cy0, float r0, float cx1, float cy1, float r1) {
    const ColorLine colors(line);
    if (colors.empty()) return;
    // Two-point conical gradient (the canvas / Skia semantics COLRv1 follows): the largest t
    // whose circle c(t), r(t) >= 0 passes through the point.
    const float cdx = cx1 - cx0;
    const float cdy = cy1 - cy0;
    const float dr = r1 - r0;
    const float a = cdx * cdx + cdy * cdy - dr * dr;
    const bool linear = std::abs(a) < 1e-6f * std::max(1.0f, cdx * cdx + cdy * cdy + dr * dr);
    fillMapped([&](float x, float y) -> Rgba {
      const float pdx = x - cx0;
      const float pdy = y - cy0;
      const float b = pdx * cdx + pdy * cdy + r0 * dr;
      const float c = pdx * pdx + pdy * pdy - r0 * r0;
      float t = 0.0f;
      if (linear) {
        if (b == 0.0f) return {};
        t = c / (2.0f * b);
        if (r0 + t * dr < 0.0f) return {};
      } else {
        const float disc = b * b - a * c;
        if (disc < 0.0f) return {};
        const float root = std::sqrt(disc);
        const float t1 = (b + root) / a;
        const float t2 = (b - root) / a;
        const float hi = std::max(t1, t2);
        const float lo = std::min(t1, t2);
        if (r0 + hi * dr >= 0.0f) {
          t = hi;
        } else if (r0 + lo * dr >= 0.0f) {
          t = lo;
        } else {
          return {};
        }
      }
      return colors.at(t);
    });
  }

  void fillSweep(hb_color_line_t* line, float cx, float cy, float start, float end) {
    const ColorLine colors(line);
    if (colors.empty()) return;
    constexpr float TWO_PI = 2.0f * std::numbers::pi_v<float>;
    const float span = end - start;
    fillMapped([&](float x, float y) -> Rgba {
      // Counter-clockwise from the x axis in the glyph's own (y up) space.
      float angle = std::atan2(y - cy, x - cx);
      if (angle < 0.0f) angle += TWO_PI;
      if (std::abs(span) < 1e-6f) return angle < start ? colors.at(-INF) : colors.at(INF);
      return colors.at((angle - start) / span);
    });
  }

private:
  struct Clip {
    /// Coverage of the pixels of `box`, row after row (box width a row); unused when `full`.
    std::vector<float> mask;
    IRect box;
    bool full = false;

    auto at(int x, int y) const -> float {
      return full ? 1.0f : mask[static_cast<size_t>(y - box.y0) * (box.x1 - box.x0) + (x - box.x0)];
    }
  };

  struct Surface {
    /// Premultiplied RGBA, width * height * 4; zero outside `dirty`.
    std::vector<float> pixels;
    /// What may have been painted.
    IRect dirty;
  };

  static auto Union(const IRect& a, const IRect& b) -> IRect {
    if (a.empty()) return b;
    if (b.empty()) return a;
    return {std::min(a.x0, b.x0), std::min(a.y0, b.y0), std::max(a.x1, b.x1), std::max(a.y1, b.y1)};
  }

  FT_Library library_;
  int width_;
  int height_;
  const std::vector<uint8_t>& group_direct_;
  size_t next_group_ = 0;
  std::vector<Affine> transforms_;
  std::vector<Clip> clips_;
  /// Per open group: drawn straight into the surface below (see pushGroup).
  std::vector<bool> groups_;
  std::vector<Surface> surfaces_;
  /// Zeroed surfaces and spare clip masks, for reuse.
  std::vector<Surface> pool_;
  std::vector<std::vector<float>> mask_pool_;
  OutlineBuilder builder_;

  auto newSurface() -> Surface {
    if (!pool_.empty()) {
      Surface s = std::move(pool_.back());
      pool_.pop_back();
      return s;
    }
    Surface s;
    s.pixels.assign(static_cast<size_t>(width_) * height_ * 4, 0.0f);
    return s;
  }

  /// Back to the pool, zeroed again where it was painted.
  void releaseSurface(Surface s) {
    const IRect& d = s.dirty;
    if (!d.empty()) {
      for (int y = d.y0; y < d.y1; ++y) {
        float* row = &s.pixels[(static_cast<size_t>(y) * width_ + d.x0) * 4];
        std::fill(row, row + static_cast<size_t>(d.x1 - d.x0) * 4, 0.0f);
      }
    }
    s.dirty = {};
    pool_.push_back(std::move(s));
  }

  struct SpanTarget {
    float* coverage;
    IRect box;
  };

  static void Spans(int y, int count, const FT_Span* spans, void* user) {
    const auto* t = static_cast<const SpanTarget*>(user);
    if (y < t->box.y0 || y >= t->box.y1) return;
    const int width = t->box.x1 - t->box.x0;
    float* row = t->coverage + static_cast<size_t>(y - t->box.y0) * width;
    for (int i = 0; i < count; ++i) {
      const int x0 = std::max(t->box.x0, static_cast<int>(spans[i].x));
      const int x1 = std::min(t->box.x1, static_cast<int>(spans[i].x) + static_cast<int>(spans[i].len));
      const float value = static_cast<float>(spans[i].coverage) * (1.0f / 255.0f);
      for (int x = x0; x < x1; ++x) row[x - t->box.x0] = value;
    }
  }

  void pushClipOutline() {
    const Clip& parent = clips_.back();
    Clip clip;
    OutlineBuilder& b = builder_;
    if (b.points.empty() || b.box.empty() || b.points.size() > MAX_OUTLINE_POINTS ||
        b.contours.size() > MAX_OUTLINE_POINTS) {
      clips_.push_back(std::move(clip)); // covers nothing
      return;
    }
    const IRect outline_box {static_cast<int>(std::floor(b.box.x0)), static_cast<int>(std::floor(b.box.y0)),
                             static_cast<int>(std::ceil(b.box.x1)), static_cast<int>(std::ceil(b.box.y1))};
    clip.box = parent.box.intersect(outline_box);
    if (clip.box.empty()) {
      clip.box = {};
      clips_.push_back(std::move(clip));
      return;
    }
    // The coverage is rendered straight into the mask, which only spans the box.
    if (!mask_pool_.empty()) {
      clip.mask = std::move(mask_pool_.back());
      mask_pool_.pop_back();
    }
    const int box_width = clip.box.x1 - clip.box.x0;
    clip.mask.assign(static_cast<size_t>(box_width) * (clip.box.y1 - clip.box.y0), 0.0f);
    SpanTarget target {clip.mask.data(), clip.box};
    FT_Outline outline = b.outline();
    FT_Raster_Params params {};
    params.source = &outline;
    params.flags = FT_RASTER_FLAG_AA | FT_RASTER_FLAG_DIRECT | FT_RASTER_FLAG_CLIP;
    params.gray_spans = Spans;
    params.user = &target;
    params.clip_box = {clip.box.x0, clip.box.y0, clip.box.x1, clip.box.y1};
    // The points are in device pixels, y down: the rows the rasterizer reports are the
    // bitmap's rows, and the nonzero winding rule does not care about the flip.
    if (FT_Outline_Render(library_, &outline, &params) != 0) {
      mask_pool_.push_back(std::move(clip.mask));
      clip.box = {};
      clips_.push_back(std::move(clip));
      return;
    }
    if (!parent.full) {
      for (int y = clip.box.y0; y < clip.box.y1; ++y) {
        float* row = &clip.mask[static_cast<size_t>(y - clip.box.y0) * box_width];
        for (int x = clip.box.x0; x < clip.box.x1; ++x) row[x - clip.box.x0] *= parent.at(x, y);
      }
    }
    clips_.push_back(std::move(clip));
  }

  /// Calls visit(pixel index, coverage) for the pixels of `region` (inside the current clip's
  /// box) that the clip covers.
  template<typename F>
  void forEachCovered(const IRect& region, F&& visit) {
    const Clip& clip = clips_.back();
    const int box_width = clip.box.x1 - clip.box.x0;
    for (int y = region.y0; y < region.y1; ++y) {
      const size_t row = static_cast<size_t>(y) * width_;
      if (clip.full) {
        for (int x = region.x0; x < region.x1; ++x) visit(row + x, 1.0f);
        continue;
      }
      const float* mask = clip.mask.data() + static_cast<size_t>(y - clip.box.y0) * box_width;
      for (int x = region.x0; x < region.x1; ++x) {
        const float coverage = mask[x - clip.box.x0];
        if (coverage > 0.0f) visit(row + x, coverage);
      }
    }
  }

  /// Source-over of `color_at` (premultiplied, taking a point of the paint's own space) onto
  /// the current surface, within the clip.
  template<typename F>
  void fillMapped(F&& color_at) {
    Affine inverse;
    if (!transforms_.back().invert(inverse)) return;
    Surface& dst = surfaces_.back();
    const Clip& clip = clips_.back();
    forEachCovered(clip.box, [&](size_t i, float coverage) {
      const float px = static_cast<float>(i % width_) + 0.5f;
      const float py = static_cast<float>(i / width_) + 0.5f;
      const Rgba c = color_at(inverse.mapX(px, py), inverse.mapY(px, py));
      const float a = c.a * coverage;
      if (a <= 0.0f) return;
      float* d = &dst.pixels[i * 4];
      const float keep = 1.0f - a;
      d[0] = c.r * coverage + d[0] * keep;
      d[1] = c.g * coverage + d[1] * keep;
      d[2] = c.b * coverage + d[2] * keep;
      d[3] = a + d[3] * keep;
    });
    dst.dirty = Union(dst.dirty, clip.box);
  }
};

void RPushTransform(hb_paint_funcs_t*, void* data, float xx, float yx, float xy, float yy, float dx, float dy, void*) {
  static_cast<Renderer*>(data)->pushTransform({xx, yx, xy, yy, dx, dy});
}

void RPopTransform(hb_paint_funcs_t*, void* data, void*) { static_cast<Renderer*>(data)->popTransform(); }

void RPushClipGlyph(hb_paint_funcs_t*, void* data, hb_codepoint_t glyph, hb_font_t* font, void*) {
  static_cast<Renderer*>(data)->pushClipGlyph(font, glyph);
}

void RPushClipRect(hb_paint_funcs_t*, void* data, float x0, float y0, float x1, float y1, void*) {
  static_cast<Renderer*>(data)->pushClipRect(x0, y0, x1, y1);
}

void RPopClip(hb_paint_funcs_t*, void* data, void*) { static_cast<Renderer*>(data)->popClip(); }

void RColor(hb_paint_funcs_t*, void* data, hb_bool_t, hb_color_t color, void*) {
  static_cast<Renderer*>(data)->fillSolid(color);
}

void RLinear(hb_paint_funcs_t*, void* data, hb_color_line_t* line, float x0, float y0, float x1, float y1, float x2,
             float y2, void*) {
  static_cast<Renderer*>(data)->fillLinear(line, x0, y0, x1, y1, x2, y2);
}

void RRadial(hb_paint_funcs_t*, void* data, hb_color_line_t* line, float x0, float y0, float r0, float x1, float y1,
             float r1, void*) {
  static_cast<Renderer*>(data)->fillRadial(line, x0, y0, r0, x1, y1, r1);
}

void RSweep(hb_paint_funcs_t*, void* data, hb_color_line_t* line, float x0, float y0, float start, float end, void*) {
  static_cast<Renderer*>(data)->fillSweep(line, x0, y0, start, end);
}

void RPushGroup(hb_paint_funcs_t*, void* data, void*) { static_cast<Renderer*>(data)->pushGroup(); }

void RPopGroup(hb_paint_funcs_t*, void* data, hb_paint_composite_mode_t mode, void*) {
  static_cast<Renderer*>(data)->popGroup(mode);
}

auto RendererFuncs() -> hb_paint_funcs_t* {
  static hb_paint_funcs_t* funcs = [] {
    hb_paint_funcs_t* f = hb_paint_funcs_create();
    hb_paint_funcs_set_push_transform_func(f, RPushTransform, nullptr, nullptr);
    hb_paint_funcs_set_pop_transform_func(f, RPopTransform, nullptr, nullptr);
    hb_paint_funcs_set_push_clip_glyph_func(f, RPushClipGlyph, nullptr, nullptr);
    hb_paint_funcs_set_push_clip_rectangle_func(f, RPushClipRect, nullptr, nullptr);
    hb_paint_funcs_set_pop_clip_func(f, RPopClip, nullptr, nullptr);
    hb_paint_funcs_set_color_func(f, RColor, nullptr, nullptr);
    hb_paint_funcs_set_linear_gradient_func(f, RLinear, nullptr, nullptr);
    hb_paint_funcs_set_radial_gradient_func(f, RRadial, nullptr, nullptr);
    hb_paint_funcs_set_sweep_gradient_func(f, RSweep, nullptr, nullptr);
    hb_paint_funcs_set_push_group_func(f, RPushGroup, nullptr, nullptr);
    hb_paint_funcs_set_pop_group_func(f, RPopGroup, nullptr, nullptr);
    hb_paint_funcs_make_immutable(f);
    return f;
  }();
  return funcs;
}

/// Font units scaled by the hb_font (y up) to pixels from the pen position, y down.
auto PixelSpace() -> Affine { return {UNIT_TO_PIXEL, 0.0f, 0.0f, -UNIT_TO_PIXEL, 0.0f, 0.0f}; }

} // namespace

auto HasColrGlyph(hb_face_t* face, uint32_t glyph_id) -> bool {
  if (!face) return false;
  return hb_ot_color_glyph_has_paint(face, glyph_id) ||
         hb_ot_color_glyph_get_layers(face, glyph_id, 0, nullptr, nullptr) > 0;
}

auto ColrUsesForeground(hb_font_t* font, uint32_t glyph_id) -> bool {
  Analyzer analyzer(PixelSpace());
  analyzer.bounds = false; // no outlines needed
  hb_font_paint_glyph(font, glyph_id, AnalyzerFuncs(), &analyzer, 0, COLR_DEFAULT_FOREGROUND);
  return analyzer.uses_foreground;
}

auto RenderColrGlyph(FT_Library library, hb_font_t* font, uint32_t glyph_id, hb_color_t foreground,
                     uint32_t max_extent, ColrImage& out) -> bool {
  out = {};
  if (!font || !HasColrGlyph(hb_font_get_face(font), glyph_id)) return false;

  Analyzer analyzer(PixelSpace());
  hb_font_paint_glyph(font, glyph_id, AnalyzerFuncs(), &analyzer, 0, foreground);
  Rect bounds = analyzer.painted;
  if (analyzer.unbounded) {
    // Something was painted without a clip (no ClipBox either): the glyph's extents.
    hb_glyph_extents_t extents {};
    if (!hb_font_get_glyph_extents(font, glyph_id, &extents)) return false;
    bounds = TransformedRect(PixelSpace(), static_cast<float>(extents.x_bearing), static_cast<float>(extents.y_bearing),
                             static_cast<float>(extents.x_bearing + extents.width),
                             static_cast<float>(extents.y_bearing + extents.height));
  }
  if (bounds.empty()) return true; // paints nothing
  if (!bounds.bounded()) return false;

  const double left = std::floor(bounds.x0);
  const double top = std::floor(bounds.y0);
  const double width = std::ceil(bounds.x1) - left;
  const double height = std::ceil(bounds.y1) - top;
  if (width <= 0 || height <= 0) return true;
  if (width > max_extent || height > max_extent) return false;

  out.left = static_cast<int32_t>(left);
  out.top = static_cast<int32_t>(-top);
  out.width = static_cast<uint32_t>(width);
  out.height = static_cast<uint32_t>(height);

  Affine base = PixelSpace();
  base.dx = static_cast<float>(-left);
  base.dy = static_cast<float>(-top);
  Renderer renderer(library, base, out.width, out.height, analyzer.group_direct);
  hb_font_paint_glyph(font, glyph_id, RendererFuncs(), &renderer, 0, foreground);

  const std::vector<float>& pixels = renderer.output();
  const size_t count = static_cast<size_t>(out.width) * out.height;
  out.rgba.resize(count * 4);
  bool any = false;
  for (size_t i = 0; i < count; ++i) {
    const float a = std::clamp(pixels[i * 4 + 3], 0.0f, 1.0f);
    uint8_t* d = &out.rgba[i * 4];
    if (a <= 0.0f) {
      d[0] = d[1] = d[2] = d[3] = 0;
      continue;
    }
    any = true;
    const float inverse = 255.0f / a;
    const auto channel = [&](float premul) {
      return static_cast<uint8_t>(std::clamp(premul * inverse, 0.0f, 255.0f) + 0.5f);
    };
    d[0] = channel(pixels[i * 4]);
    d[1] = channel(pixels[i * 4 + 1]);
    d[2] = channel(pixels[i * 4 + 2]);
    d[3] = static_cast<uint8_t>(a * 255.0f + 0.5f);
  }
  if (!any) out = {};
  return true;
}

} // namespace regfx
