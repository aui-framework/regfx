#include "effects_internal.hpp"
#include <algorithm>
#include <cmath>
#include <memory>

namespace regfx {

// ---------------------------------------------------------------------------------------------
// ColorMatrix
// ---------------------------------------------------------------------------------------------

namespace {

constexpr float LUM_R = 0.2126f;
constexpr float LUM_G = 0.7152f;
constexpr float LUM_B = 0.0722f;

auto rgbMatrix(const float m3[9]) -> ColorMatrix {
  ColorMatrix r;
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      r.m[i * 5 + j] = m3[i * 3 + j];
    }
    r.m[i * 5 + 3] = 0.0f;
    r.m[i * 5 + 4] = 0.0f;
  }
  return r;
}

auto lerpMatrix(const ColorMatrix& a, const ColorMatrix& b, float t) -> ColorMatrix {
  ColorMatrix r;
  for (int i = 0; i < 20; i++) {
    r.m[i] = a.m[i] + (b.m[i] - a.m[i]) * t;
  }
  return r;
}

} // namespace

auto ColorMatrix::Scale(float r, float g, float b, float a) -> ColorMatrix {
  ColorMatrix cm;
  cm.m[0] = r;
  cm.m[6] = g;
  cm.m[12] = b;
  cm.m[18] = a;
  return cm;
}

auto ColorMatrix::Translate(float r, float g, float b, float a) -> ColorMatrix {
  ColorMatrix cm;
  cm.m[4] = r;
  cm.m[9] = g;
  cm.m[14] = b;
  cm.m[19] = a;
  return cm;
}

auto ColorMatrix::Saturation(float s) -> ColorMatrix {
  const float m3[9] = {
      LUM_R + (1 - LUM_R) * s, LUM_G - LUM_G * s, LUM_B - LUM_B * s,
      LUM_R - LUM_R * s, LUM_G + (1 - LUM_G) * s, LUM_B - LUM_B * s,
      LUM_R - LUM_R * s, LUM_G - LUM_G * s, LUM_B + (1 - LUM_B) * s,
  };
  return rgbMatrix(m3);
}

auto ColorMatrix::HueRotate(float radians) -> ColorMatrix {
  // Filter Effects Module Level 1, feColorMatrix type="hueRotate".
  const float c = std::cos(radians);
  const float s = std::sin(radians);
  const float m3[9] = {
      0.213f + c * 0.787f - s * 0.213f, 0.715f - c * 0.715f - s * 0.715f, 0.072f - c * 0.072f + s * 0.928f,
      0.213f - c * 0.213f + s * 0.143f, 0.715f + c * 0.285f + s * 0.140f, 0.072f - c * 0.072f - s * 0.283f,
      0.213f - c * 0.213f - s * 0.787f, 0.715f - c * 0.715f + s * 0.715f, 0.072f + c * 0.928f + s * 0.072f,
  };
  return rgbMatrix(m3);
}

auto ColorMatrix::Brightness(float amount) -> ColorMatrix {
  return Scale(amount, amount, amount, 1.0f);
}

auto ColorMatrix::Contrast(float amount) -> ColorMatrix {
  ColorMatrix cm = Scale(amount, amount, amount, 1.0f);
  const float t = 0.5f - 0.5f * amount;
  cm.m[4] = cm.m[9] = cm.m[14] = t;
  return cm;
}

auto ColorMatrix::Grayscale(float amount) -> ColorMatrix {
  return Saturation(1.0f - std::clamp(amount, 0.0f, 1.0f));
}

auto ColorMatrix::Sepia(float amount) -> ColorMatrix {
  const float a = std::clamp(amount, 0.0f, 1.0f);
  const float m3[9] = {
      0.393f, 0.769f, 0.189f,
      0.349f, 0.686f, 0.168f,
      0.272f, 0.534f, 0.131f,
  };
  return lerpMatrix(Identity(), rgbMatrix(m3), a);
}

auto ColorMatrix::Invert(float amount) -> ColorMatrix {
  const float a = std::clamp(amount, 0.0f, 1.0f);
  ColorMatrix cm = Scale(1 - 2 * a, 1 - 2 * a, 1 - 2 * a, 1.0f);
  cm.m[4] = cm.m[9] = cm.m[14] = a;
  return cm;
}

auto ColorMatrix::Opacity(float amount) -> ColorMatrix {
  return Scale(1, 1, 1, std::clamp(amount, 0.0f, 1.0f));
}

auto ColorMatrix::LumaToAlpha() -> ColorMatrix {
  ColorMatrix cm;
  for (float& v : cm.m) {
    v = 0.0f;
  }
  cm.m[15] = LUM_R;
  cm.m[16] = LUM_G;
  cm.m[17] = LUM_B;
  return cm;
}

auto ColorMatrix::Lighting(Color mul, Color add) -> ColorMatrix {
  ColorMatrix cm = Scale(mul.r, mul.g, mul.b, 1.0f);
  cm.m[4] = add.r;
  cm.m[9] = add.g;
  cm.m[14] = add.b;
  return cm;
}

auto ColorMatrix::operator*(const ColorMatrix& o) const -> ColorMatrix {
  // Treat both as 5x5 affine matrices with an implicit [0 0 0 0 1] row.
  ColorMatrix r;
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 5; j++) {
      float acc = j == 4 ? m[i * 5 + 4] : 0.0f;
      for (int k = 0; k < 4; k++) {
        acc += m[i * 5 + k] * o.m[k * 5 + j];
      }
      r.m[i * 5 + j] = acc;
    }
  }
  return r;
}

auto ColorMatrix::isIdentity() const -> bool {
  const ColorMatrix id;
  for (int i = 0; i < 20; i++) {
    if (std::abs(m[i] - id.m[i]) > 1e-6f) {
      return false;
    }
  }
  return true;
}

auto ColorMatrix::apply(const Color& c) const -> Color {
  const float in[4] = {c.r, c.g, c.b, c.a};
  float out[4];
  for (int i = 0; i < 4; i++) {
    out[i] = m[i * 5 + 0] * in[0] + m[i * 5 + 1] * in[1] + m[i * 5 + 2] * in[2] + m[i * 5 + 3] * in[3] + m[i * 5 + 4];
    out[i] = std::clamp(out[i], 0.0f, 1.0f);
  }
  return {out[0], out[1], out[2], out[3]};
}

// ---------------------------------------------------------------------------------------------
// Blend (CPU mirror of shaders/color.hlsl)
// ---------------------------------------------------------------------------------------------

namespace {

auto lum(const float c[3]) -> float { return 0.3f * c[0] + 0.59f * c[1] + 0.11f * c[2]; }

void clipColor(float c[3]) {
  const float l = lum(c);
  const float n = std::min({c[0], c[1], c[2]});
  const float x = std::max({c[0], c[1], c[2]});
  for (int i = 0; i < 3; i++) {
    if (n < 0.0f) {
      c[i] = l + (c[i] - l) * l / std::max(l - n, 1e-6f);
    }
    if (x > 1.0f) {
      c[i] = l + (c[i] - l) * (1.0f - l) / std::max(x - l, 1e-6f);
    }
  }
}

void setLum(float c[3], float l) {
  const float d = l - lum(c);
  for (int i = 0; i < 3; i++) {
    c[i] += d;
  }
  clipColor(c);
}

auto sat(const float c[3]) -> float { return std::max({c[0], c[1], c[2]}) - std::min({c[0], c[1], c[2]}); }

void setSat(float c[3], float s) {
  const float mx = std::max({c[0], c[1], c[2]});
  const float mn = std::min({c[0], c[1], c[2]});
  const float range = mx - mn;
  for (int i = 0; i < 3; i++) {
    c[i] = range > 1e-6f ? (c[i] - mn) * s / range : 0.0f;
  }
}

auto sepBlend(BlendMode mode, float cs, float cd) -> float {
  switch (mode) {
    case BlendMode::Screen: return cs + cd - cs * cd;
    case BlendMode::Overlay: return cd <= 0.5f ? 2 * cs * cd : 1 - 2 * (1 - cs) * (1 - cd);
    case BlendMode::Darken: return std::min(cs, cd);
    case BlendMode::Lighten: return std::max(cs, cd);
    case BlendMode::ColorDodge:
      if (cd <= 0.0f) return 0.0f;
      if (cs >= 1.0f) return 1.0f;
      return std::min(1.0f, cd / (1.0f - cs));
    case BlendMode::ColorBurn:
      if (cd >= 1.0f) return 1.0f;
      if (cs <= 0.0f) return 0.0f;
      return 1.0f - std::min(1.0f, (1.0f - cd) / cs);
    case BlendMode::HardLight: return cs <= 0.5f ? 2 * cs * cd : 1 - 2 * (1 - cs) * (1 - cd);
    case BlendMode::SoftLight: {
      if (cs <= 0.5f) return cd - (1 - 2 * cs) * cd * (1 - cd);
      const float d = cd <= 0.25f ? ((16 * cd - 12) * cd + 4) * cd : std::sqrt(cd);
      return cd + (2 * cs - 1) * (d - cd);
    }
    case BlendMode::Difference: return std::abs(cs - cd);
    case BlendMode::Exclusion: return cs + cd - 2 * cs * cd;
    case BlendMode::Multiply: return cs * cd;
    default: return cs;
  }
}

} // namespace

auto blendPremulCpu(BlendMode mode, Color s, Color d) -> Color {
  auto scale = [](Color c, float k) { return Color {c.r * k, c.g * k, c.b * k, c.a * k}; };
  auto add = [](Color a, Color b) { return Color {a.r + b.r, a.g + b.g, a.b + b.b, a.a + b.a}; };
  switch (mode) {
    case BlendMode::Clear: return {0, 0, 0, 0};
    case BlendMode::Src: return s;
    case BlendMode::Dst: return d;
    case BlendMode::SrcOver: return add(s, scale(d, 1 - s.a));
    case BlendMode::DstOver: return add(d, scale(s, 1 - d.a));
    case BlendMode::SrcIn: return scale(s, d.a);
    case BlendMode::DstIn: return scale(d, s.a);
    case BlendMode::SrcOut: return scale(s, 1 - d.a);
    case BlendMode::DstOut: return scale(d, 1 - s.a);
    case BlendMode::SrcATop: return add(scale(s, d.a), scale(d, 1 - s.a));
    case BlendMode::DstATop: return add(scale(d, s.a), scale(s, 1 - d.a));
    case BlendMode::Xor: return add(scale(s, 1 - d.a), scale(d, 1 - s.a));
    case BlendMode::Plus: {
      Color r = add(s, d);
      return {std::min(r.r, 1.f), std::min(r.g, 1.f), std::min(r.b, 1.f), std::min(r.a, 1.f)};
    }
    case BlendMode::Modulate: return {s.r * d.r, s.g * d.g, s.b * d.b, s.a * d.a};
    default: break;
  }
  float cs[3] = {s.a > 0 ? s.r / s.a : 0, s.a > 0 ? s.g / s.a : 0, s.a > 0 ? s.b / s.a : 0};
  float cd[3] = {d.a > 0 ? d.r / d.a : 0, d.a > 0 ? d.g / d.a : 0, d.a > 0 ? d.b / d.a : 0};
  for (int i = 0; i < 3; i++) {
    cs[i] = std::clamp(cs[i], 0.0f, 1.0f);
    cd[i] = std::clamp(cd[i], 0.0f, 1.0f);
  }
  float b[3];
  switch (mode) {
    case BlendMode::Hue:
      std::copy(cs, cs + 3, b);
      setSat(b, sat(cd));
      setLum(b, lum(cd));
      break;
    case BlendMode::Saturation:
      std::copy(cd, cd + 3, b);
      setSat(b, sat(cs));
      setLum(b, lum(cd));
      break;
    case BlendMode::Color:
      std::copy(cs, cs + 3, b);
      setLum(b, lum(cd));
      break;
    case BlendMode::Luminosity:
      std::copy(cd, cd + 3, b);
      setLum(b, lum(cs));
      break;
    default:
      for (int i = 0; i < 3; i++) {
        b[i] = sepBlend(mode, cs[i], cd[i]);
      }
      break;
  }
  const float sa = s.a, da = d.a;
  return {
      (1 - da) * s.r + (1 - sa) * d.r + sa * da * b[0],
      (1 - da) * s.g + (1 - sa) * d.g + sa * da * b[1],
      (1 - da) * s.b + (1 - sa) * d.b + sa * da * b[2],
      sa + da - sa * da,
  };
}

// ---------------------------------------------------------------------------------------------
// ColorFilter
// ---------------------------------------------------------------------------------------------

void appendColorFilterStage(std::vector<ColorFilterStage>& stages, const ColorFilterStage& stage) {
  if (stage.type == CF_MATRIX && !stages.empty() && stages.back().type == CF_MATRIX) {
    // Both act on unpremultiplied color, but the shader clamps between stages; clamping only
    // matters for out-of-range intermediates, which fused matrices avoid anyway.
    stages.back().matrix = stage.matrix * stages.back().matrix;
    return;
  }
  if (stage.type == CF_MATRIX && stage.matrix.isIdentity()) return;
  stages.push_back(stage);
}

auto ColorFilterPrivate::apply(Color c) const -> Color {
  static const TransferFunction srgb = TransferFunction::SRGB();
  for (const auto& st : stages) {
    switch (st.type) {
      case CF_MATRIX: c = st.matrix.apply(c); break;
      case CF_BLEND: c = unpremulColor(blendPremulCpu(st.mode, premulColor(st.color), premulColor(c))); break;
      case CF_TO_LINEAR: c = {srgb.toLinear(c.r), srgb.toLinear(c.g), srgb.toLinear(c.b), c.a}; break;
      case CF_TO_SRGB: c = {srgb.fromLinear(c.r), srgb.fromLinear(c.g), srgb.fromLinear(c.b), c.a}; break;
      default: break;
    }
  }
  return c;
}

auto ColorFilterPrivate::toGpu(ColorFilterGpu& out) const -> bool {
  out = {};
  if (stages.size() > CF_MAX_STAGES) return false;
  for (size_t s = 0; s < stages.size(); s++) {
    const auto& st = stages[s];
    out.types[s] = st.type;
    vec4* d = &out.data[s * 5];
    if (st.type == CF_MATRIX) {
      for (int r = 0; r < 4; r++) {
        d[r] = {st.matrix.m[r * 5 + 0], st.matrix.m[r * 5 + 1], st.matrix.m[r * 5 + 2], st.matrix.m[r * 5 + 3]};
      }
      d[4] = {st.matrix.m[4], st.matrix.m[9], st.matrix.m[14], st.matrix.m[19]};
    } else if (st.type == CF_BLEND) {
      const Color p = premulColor(st.color);
      d[0] = {p.r, p.g, p.b, p.a};
      d[1] = {static_cast<float>(st.mode), 0, 0, 0};
    }
  }
  return true;
}

ColorFilter::ColorFilter(ColorFilterPrivate* p) : pimpl(p) {}
ColorFilter::~ColorFilter() { delete pimpl; }

namespace {

auto makeFilter(std::vector<ColorFilterStage> stages) -> Arc<ColorFilter> {
  auto* p = new ColorFilterPrivate();
  p->stages = std::move(stages);
  return std::make_shared<ColorFilter>(p);
}

} // namespace

auto ColorFilter::Matrix(const ColorMatrix& matrix) -> Arc<ColorFilter> {
  ColorFilterStage st;
  st.type = CF_MATRIX;
  st.matrix = matrix;
  return makeFilter({st});
}

auto ColorFilter::Blend(Color color, BlendMode mode) -> Arc<ColorFilter> {
  if (mode == BlendMode::Dst) return makeFilter({});
  ColorFilterStage st;
  st.type = CF_BLEND;
  st.color = color;
  st.mode = mode;
  return makeFilter({st});
}

auto ColorFilter::Compose(Arc<ColorFilter> outer, Arc<ColorFilter> inner) -> Arc<ColorFilter> {
  if (!outer) return inner;
  if (!inner) return outer;
  return outer->makeComposed(std::move(inner));
}

auto ColorFilter::LinearToSRGBGamma() -> Arc<ColorFilter> {
  ColorFilterStage st;
  st.type = CF_TO_SRGB;
  return makeFilter({st});
}

auto ColorFilter::SRGBToLinearGamma() -> Arc<ColorFilter> {
  ColorFilterStage st;
  st.type = CF_TO_LINEAR;
  return makeFilter({st});
}

auto ColorFilter::Lerp(float t, Arc<ColorFilter> dst, Arc<ColorFilter> src) -> Arc<ColorFilter> {
  t = std::clamp(t, 0.0f, 1.0f);
  auto as_matrix = [](const Arc<ColorFilter>& f, ColorMatrix& m) {
    if (!f || f->pimpl->stages.empty()) {
      m = {};
      return true;
    }
    if (f->pimpl->stages.size() == 1 && f->pimpl->stages[0].type == CF_MATRIX) {
      m = f->pimpl->stages[0].matrix;
      return true;
    }
    return false;
  };
  ColorMatrix a, b;
  if (as_matrix(dst, a) && as_matrix(src, b)) return Matrix(lerpMatrix(a, b, t));
  // Non-matrix filters: approximate with whichever end is closer.
  return t < 0.5f ? dst : src;
}

auto ColorFilter::makeComposed(Arc<ColorFilter> inner) const -> Arc<ColorFilter> {
  std::vector<ColorFilterStage> stages = inner ? inner->pimpl->stages : std::vector<ColorFilterStage> {};
  for (const auto& st : pimpl->stages) {
    appendColorFilterStage(stages, st);
  }
  return makeFilter(std::move(stages));
}

auto ColorFilter::filterColor(const Color& color) const -> Color {
  return pimpl->apply(color);
}

auto ColorFilter::affectsTransparentBlack() const -> bool {
  const Color c = pimpl->apply({0, 0, 0, 0});
  return c.a > 1.0f / 512.0f;
}

// ---------------------------------------------------------------------------------------------
// ImageFilter
// ---------------------------------------------------------------------------------------------

FilterProgram::FilterProgram(FilterProgramPrivate* p) : pimpl(p) {}
FilterProgram::~FilterProgram() { delete pimpl; }

auto FilterProgram::getUniformSize() const -> size_t { return pimpl->uniform_size; }
auto FilterProgram::getInputMask() const -> uint32_t { return pimpl->input_mask; }

ImageFilter::ImageFilter(ImageFilterPrivate* p) : pimpl(p) {}
ImageFilter::~ImageFilter() { delete pimpl; }

namespace {

auto makeImageFilter(ImageFilterKind kind, std::vector<Arc<ImageFilter>> inputs) -> std::pair<Arc<ImageFilter>, ImageFilterPrivate*> {
  auto* p = new ImageFilterPrivate();
  p->kind = kind;
  p->inputs = std::move(inputs);
  return {std::make_shared<ImageFilter>(p), p};
}

} // namespace

auto ImageFilter::Blur(float sigma_x, float sigma_y, TileMode tile, Arc<ImageFilter> input) -> Arc<ImageFilter> {
  auto [f, p] = makeImageFilter(ImageFilterKind::Blur, {std::move(input)});
  p->sx = std::max(sigma_x, 0.0f);
  p->sy = std::max(sigma_y, 0.0f);
  p->tile = tile;
  return f;
}

auto ImageFilter::DropShadow(float dx, float dy, float sigma_x, float sigma_y, Color color, Arc<ImageFilter> input) -> Arc<ImageFilter> {
  auto [f, p] = makeImageFilter(ImageFilterKind::DropShadow, {std::move(input)});
  p->dx = dx;
  p->dy = dy;
  p->sx = std::max(sigma_x, 0.0f);
  p->sy = std::max(sigma_y, 0.0f);
  p->color = color;
  return f;
}

auto ImageFilter::DropShadowOnly(float dx, float dy, float sigma_x, float sigma_y, Color color, Arc<ImageFilter> input) -> Arc<ImageFilter> {
  auto f = DropShadow(dx, dy, sigma_x, sigma_y, color, std::move(input));
  f->pimpl->shadow_only = true;
  return f;
}

auto ImageFilter::ColorFilter(Arc<regfx::ColorFilter> cf, Arc<ImageFilter> input) -> Arc<ImageFilter> {
  // Fuse ColorFilter(ColorFilter(x)) into one pass.
  if (input && input->pimpl->kind == ImageFilterKind::ColorFilter) {
    return ColorFilter(regfx::ColorFilter::Compose(cf, input->pimpl->color_filter), input->pimpl->inputs[0]);
  }
  auto [f, p] = makeImageFilter(ImageFilterKind::ColorFilter, {std::move(input)});
  p->color_filter = std::move(cf);
  return f;
}

auto ImageFilter::Offset(float dx, float dy, Arc<ImageFilter> input) -> Arc<ImageFilter> {
  auto [f, p] = makeImageFilter(ImageFilterKind::Offset, {std::move(input)});
  p->dx = dx;
  p->dy = dy;
  return f;
}

namespace {

auto morphology(float rx, float ry, bool dilate, Arc<ImageFilter> input) -> Arc<ImageFilter> {
  auto [f, p] = makeImageFilter(ImageFilterKind::Morphology, {std::move(input)});
  p->sx = std::max(rx, 0.0f);
  p->sy = std::max(ry, 0.0f);
  p->dilate = dilate;
  return f;
}

} // namespace

auto ImageFilter::Dilate(float rx, float ry, Arc<ImageFilter> input) -> Arc<ImageFilter> {
  return morphology(rx, ry, true, std::move(input));
}

auto ImageFilter::Erode(float rx, float ry, Arc<ImageFilter> input) -> Arc<ImageFilter> {
  return morphology(rx, ry, false, std::move(input));
}

auto ImageFilter::Compose(Arc<ImageFilter> outer, Arc<ImageFilter> inner) -> Arc<ImageFilter> {
  if (!outer) return inner;
  if (!inner) return outer;
  auto [f, p] = makeImageFilter(ImageFilterKind::Compose, {std::move(outer), std::move(inner)});
  return f;
}

auto ImageFilter::Merge(std::vector<Arc<ImageFilter>> inputs) -> Arc<ImageFilter> {
  auto [f, p] = makeImageFilter(ImageFilterKind::Merge, std::move(inputs));
  return f;
}

auto ImageFilter::Blend(BlendMode mode, Arc<ImageFilter> background, Arc<ImageFilter> foreground) -> Arc<ImageFilter> {
  auto [f, p] = makeImageFilter(ImageFilterKind::Blend, {std::move(background), std::move(foreground)});
  p->mode = mode;
  return f;
}

auto ImageFilter::Runtime(RuntimeFilter filter, std::vector<Arc<ImageFilter>> inputs) -> Arc<ImageFilter> {
  Arc<ImageFilter> first = inputs.empty() ? nullptr : inputs.front();
  if (!filter.program || filter.uniforms.size() > filter.program->getUniformSize()) return first;
  if (inputs.empty()) inputs.emplace_back();
  if (inputs.size() > fx::RUNTIME_INPUTS) inputs.resize(fx::RUNTIME_INPUTS);
  auto [f, p] = makeImageFilter(ImageFilterKind::Runtime, std::move(inputs));
  p->runtime = std::move(filter);
  return f;
}

} // namespace regfx
