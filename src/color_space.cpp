#include <regfx/color_space.hpp>
#include "color_math.hpp"
#include "effects_internal.hpp"
#include <algorithm>
#include <array>
#include <initializer_list>
#include <cmath>
#include <cstring>

namespace regfx {

// ---------------------------------------------------------------------------------------------
// ColorMatrix3
// ---------------------------------------------------------------------------------------------

auto ColorMatrix3::operator*(const ColorMatrix3& o) const -> ColorMatrix3 {
  ColorMatrix3 r;
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      double acc = 0.0;
      for (int k = 0; k < 3; k++) {
        acc += static_cast<double>(m[i][k]) * o.m[k][j];
      }
      r.m[i][j] = static_cast<float>(acc);
    }
  }
  return r;
}

auto ColorMatrix3::inverted() const -> ColorMatrix3 {
  const double a = m[0][0], b = m[0][1], c = m[0][2];
  const double d = m[1][0], e = m[1][1], f = m[1][2];
  const double g = m[2][0], h = m[2][1], i = m[2][2];
  const double A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const double det = a * A + b * B + c * C;
  ColorMatrix3 r;
  if (std::abs(det) < 1e-20) return r;
  const double inv = 1.0 / det;
  r.m[0][0] = static_cast<float>(A * inv);
  r.m[0][1] = static_cast<float>(-(b * i - c * h) * inv);
  r.m[0][2] = static_cast<float>((b * f - c * e) * inv);
  r.m[1][0] = static_cast<float>(B * inv);
  r.m[1][1] = static_cast<float>((a * i - c * g) * inv);
  r.m[1][2] = static_cast<float>(-(a * f - c * d) * inv);
  r.m[2][0] = static_cast<float>(C * inv);
  r.m[2][1] = static_cast<float>(-(a * h - b * g) * inv);
  r.m[2][2] = static_cast<float>((a * e - b * d) * inv);
  return r;
}

auto ColorMatrix3::isIdentity(float eps) const -> bool {
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      if (std::abs(m[i][j] - (i == j ? 1.0f : 0.0f)) > eps) return false;
    }
  }
  return true;
}

void ColorMatrix3::apply(const float in[3], float out[3]) const {
  float r[3];
  for (int i = 0; i < 3; i++) {
    r[i] = m[i][0] * in[0] + m[i][1] * in[1] + m[i][2] * in[2];
  }
  out[0] = r[0];
  out[1] = r[1];
  out[2] = r[2];
}

// ---------------------------------------------------------------------------------------------
// TransferFunction
// ---------------------------------------------------------------------------------------------

auto TransferFunction::SRGB() -> TransferFunction {
  return {Kind::Parametric, 2.4f, 1.0f / 1.055f, 0.055f / 1.055f, 1.0f / 12.92f, 0.04045f, 0.0f, 0.0f};
}

auto TransferFunction::Linear() -> TransferFunction {
  return {Kind::Parametric, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
}

auto TransferFunction::Gamma(float gamma) -> TransferFunction {
  return {Kind::Parametric, gamma, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
}

auto TransferFunction::Rec709() -> TransferFunction {
  return {Kind::Parametric, 1.0f / 0.45f, 1.0f / 1.099f, 0.099f / 1.099f, 1.0f / 4.5f, 0.081f, 0.0f, 0.0f};
}

auto TransferFunction::PQ() -> TransferFunction {
  TransferFunction tf;
  tf.kind = Kind::PQ;
  return tf;
}

auto TransferFunction::HLG() -> TransferFunction {
  TransferFunction tf;
  tf.kind = Kind::HLG;
  return tf;
}

auto TransferFunction::isLinear() const -> bool {
  return kind == Kind::Parametric && g == 1.0f && a == 1.0f && b == 0.0f && e == 0.0f &&
         (d <= 0.0f || (c == 1.0f && f == 0.0f));
}

auto TransferFunction::operator==(const TransferFunction& o) const -> bool {
  if (kind != o.kind) return false;
  if (kind != Kind::Parametric) return true;
  return g == o.g && a == o.a && b == o.b && c == o.c && d == o.d && e == o.e && f == o.f;
}

auto hlgReferenceWhite() -> double {
  return detail::hlgReferenceWhite();
}

auto TransferFunction::toLinear(float x) const -> float {
  if (kind == Kind::PQ) return static_cast<float>(detail::pqDecode(x) / detail::SDR_WHITE_NITS);
  if (kind == Kind::HLG) return static_cast<float>(detail::hlgInvOetf(x) / detail::hlgReferenceWhite());
  const float s = x < 0.0f ? -1.0f : 1.0f;
  const float ax = std::abs(x);
  const float lin = ax < d ? c * ax + f : std::pow(std::max(a * ax + b, 0.0f), g) + e;
  return s * lin;
}

auto TransferFunction::fromLinear(float x) const -> float {
  if (kind == Kind::PQ) return static_cast<float>(detail::pqEncode(x * detail::SDR_WHITE_NITS));
  if (kind == Kind::HLG) return static_cast<float>(detail::hlgOetf(x * detail::hlgReferenceWhite()));
  const float s = x < 0.0f ? -1.0f : 1.0f;
  const float ax = std::abs(x);
  const float threshold = c * d + f;
  float enc;
  if (ax < threshold && c > 0.0f) {
    enc = (ax - f) / c;
  } else {
    enc = (std::pow(std::max(ax - e, 0.0f), 1.0f / g) - b) / a;
  }
  return s * enc;
}

// ---------------------------------------------------------------------------------------------
// ColorSpace
// ---------------------------------------------------------------------------------------------

namespace {

using detail::Xy;
using detail::D50;
using detail::D65;

/// ICC profiles store the gamut relative to D50, so every gamut is adapted on the way in.
auto rgbToXyzD50(Xy r, Xy g, Xy b, Xy w) -> ColorMatrix3 {
  const detail::Mat3 adapted = detail::bradford(w, D50) * detail::rgbToXyz(r, g, b, w);
  ColorMatrix3 out;
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      out.m[i][j] = static_cast<float>(adapted.m[i][j]);
    }
  }
  return out;
}

const ColorMatrix3& srgbGamut() {
  static const ColorMatrix3 m = rgbToXyzD50({0.64, 0.33}, {0.30, 0.60}, {0.15, 0.06}, D65);
  return m;
}
const ColorMatrix3& p3Gamut() {
  static const ColorMatrix3 m = rgbToXyzD50({0.680, 0.320}, {0.265, 0.690}, {0.150, 0.060}, D65);
  return m;
}
const ColorMatrix3& adobeGamut() {
  static const ColorMatrix3 m = rgbToXyzD50({0.64, 0.33}, {0.21, 0.71}, {0.15, 0.06}, D65);
  return m;
}
const ColorMatrix3& rec2020Gamut() {
  static const ColorMatrix3 m = rgbToXyzD50({0.708, 0.292}, {0.170, 0.797}, {0.131, 0.046}, D65);
  return m;
}

} // namespace

ColorSpace::ColorSpace() : transfer(TransferFunction::SRGB()), to_xyz_d50(srgbGamut()) {}

auto ColorSpace::SRGB() -> ColorSpace { return {}; }
auto ColorSpace::SRGBLinear() -> ColorSpace { return MakeRGB(TransferFunction::Linear(), srgbGamut()); }
auto ColorSpace::DisplayP3() -> ColorSpace { return MakeRGB(TransferFunction::SRGB(), p3Gamut()); }
auto ColorSpace::DisplayP3Linear() -> ColorSpace { return MakeRGB(TransferFunction::Linear(), p3Gamut()); }
auto ColorSpace::AdobeRGB() -> ColorSpace { return MakeRGB(TransferFunction::Gamma(563.0f / 256.0f), adobeGamut()); }
auto ColorSpace::Rec2020() -> ColorSpace { return MakeRGB(TransferFunction::Rec709(), rec2020Gamut()); }
auto ColorSpace::Rec2020Linear() -> ColorSpace { return MakeRGB(TransferFunction::Linear(), rec2020Gamut()); }
auto ColorSpace::Rec2020PQ() -> ColorSpace { return MakeRGB(TransferFunction::PQ(), rec2020Gamut()); }
auto ColorSpace::Rec2020HLG() -> ColorSpace { return MakeRGB(TransferFunction::HLG(), rec2020Gamut()); }

auto ColorSpace::MakeRGB(const TransferFunction& tf, float rx, float ry, float gx, float gy, float bx,
                         float by, float wx, float wy) -> ColorSpace {
  return MakeRGB(tf, rgbToXyzD50({rx, ry}, {gx, gy}, {bx, by}, {wx, wy}));
}

auto ColorSpace::MakeRGB(const TransferFunction& tf, const ColorMatrix3& m) -> ColorSpace {
  ColorSpace cs;
  cs.transfer = tf;
  cs.to_xyz_d50 = m;
  return cs;
}

auto ColorSpace::withTransfer(const TransferFunction& tf) const -> ColorSpace {
  ColorSpace cs = *this;
  cs.transfer = tf;
  return cs;
}

auto ColorSpace::gamutEquals(const ColorSpace& o) const -> bool {
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      if (std::abs(to_xyz_d50.m[i][j] - o.to_xyz_d50.m[i][j]) > 1e-4f) {
        return false;
      }
    }
  }
  return true;
}

auto ColorSpace::operator==(const ColorSpace& o) const -> bool {
  return transfer == o.transfer && gamutEquals(o);
}

auto ColorSpace::isSRGB() const -> bool {
  return *this == SRGB();
}

// ---------------------------------------------------------------------------------------------
// ICC (matrix / TRC profiles)
// ---------------------------------------------------------------------------------------------

namespace {

auto be32(const uint8_t* p) -> uint32_t {
  return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
}
auto be16(const uint8_t* p) -> uint16_t {
  return static_cast<uint16_t>((p[0] << 8) | p[1]);
}
auto s15f16(const uint8_t* p) -> float {
  return static_cast<float>(static_cast<int32_t>(be32(p))) / 65536.0f;
}

struct IccTag {
  const uint8_t* data = nullptr;
  uint32_t size = 0;
};

auto findTag(const uint8_t* icc, size_t size, uint32_t sig) -> IccTag {
  if (size < 132) return {};
  const uint32_t count = be32(icc + 128);
  if (count > (size - 132) / 12) return {};
  for (uint32_t i = 0; i < count; i++) {
    const uint8_t* t = icc + 132 + i * 12;
    if (be32(t) != sig) continue;
    const uint32_t off = be32(t + 4);
    const uint32_t len = be32(t + 8);
    if (off > size || len > size - off || len < 8) return {};
    return {icc + off, len};
  }
  return {};
}

auto readXyz(IccTag tag, float out[3]) -> bool {
  if (!tag.data || tag.size < 20 || be32(tag.data) != 0x58595A20 /* 'XYZ ' */) return false;
  out[0] = s15f16(tag.data + 8);
  out[1] = s15f16(tag.data + 12);
  out[2] = s15f16(tag.data + 16);
  return true;
}

// Fits a parametric curve to a sampled 'curv' table (gamma fit, or sRGB if it matches).
auto fitCurve(const uint8_t* entries, uint32_t n, TransferFunction& tf) -> bool {
  auto sample = [&](uint32_t i) { return be16(entries + i * 2) / 65535.0f; };
  const TransferFunction srgb = TransferFunction::SRGB();
  float err_srgb = 0.0f;
  double log_sum = 0.0;
  int log_count = 0;
  for (uint32_t i = 0; i < n; i++) {
    const float x = static_cast<float>(i) / static_cast<float>(n - 1);
    const float y = sample(i);
    err_srgb = std::max(err_srgb, std::abs(srgb.toLinear(x) - y));
    if (x > 0.05f && x < 0.95f && y > 1e-4f) {
      log_sum += std::log(y) / std::log(x);
      log_count++;
    }
  }
  if (err_srgb < 2.0f / 255.0f) {
    tf = srgb;
    return true;
  }
  if (log_count == 0) return false;
  tf = TransferFunction::Gamma(static_cast<float>(log_sum / log_count));
  return true;
}

auto readTrc(IccTag tag, TransferFunction& tf) -> bool {
  if (!tag.data || tag.size < 12) return false;
  const uint32_t type = be32(tag.data);
  if (type == 0x63757276 /* 'curv' */) {
    const uint32_t n = be32(tag.data + 8);
    if (n > (tag.size - 12) / 2) return false; // not `12 + n * 2`, which a large count wraps
    if (n == 0) {
      tf = TransferFunction::Linear();
      return true;
    }
    if (n == 1) {
      tf = TransferFunction::Gamma(be16(tag.data + 12) / 256.0f);
      return true;
    }
    return fitCurve(tag.data + 12, n, tf);
  }
  if (type == 0x70617261 /* 'para' */) {
    const uint16_t fn = be16(tag.data + 8);
    static constexpr int PARAMS[] = {1, 3, 4, 5, 7};
    if (fn > 4 || tag.size < 12u + 4u * PARAMS[fn]) return false;
    float p[7] = {};
    for (int i = 0; i < PARAMS[fn]; i++) {
      p[i] = s15f16(tag.data + 12 + 4 * i);
    }
    tf = TransferFunction::Linear();
    tf.g = p[0];
    switch (fn) {
      case 0: tf.a = 1; tf.b = 0; tf.c = 0; tf.d = 0; tf.e = 0; tf.f = 0; break;
      case 1: tf.a = p[1]; tf.b = p[2]; tf.d = -p[2] / p[1]; tf.c = 0; tf.e = 0; tf.f = 0; break;
      case 2: tf.a = p[1]; tf.b = p[2]; tf.e = p[3]; tf.d = -p[2] / p[1]; tf.c = 0; tf.f = p[3]; break;
      case 3: tf.a = p[1]; tf.b = p[2]; tf.c = p[3]; tf.d = p[4]; tf.e = 0; tf.f = 0; break;
      case 4: tf.a = p[1]; tf.b = p[2]; tf.c = p[3]; tf.d = p[4]; tf.e = p[5]; tf.f = p[6]; break;
      default: break;
    }
    return true;
  }
  return false;
}

} // namespace

auto ColorSpace::MakeFromICC(std::span<const uint8_t> profile) -> std::optional<ColorSpace> {
  const uint8_t* icc = profile.data();
  const size_t size = profile.size();
  if (size < 132) return std::nullopt;
  if (be32(icc + 36) != 0x61637370 /* 'acsp' */) return std::nullopt;
  if (be32(icc + 16) != 0x52474220 /* 'RGB ' */) return std::nullopt;
  float r[3], g[3], b[3];
  if (!readXyz(findTag(icc, size, 0x7258595A), r) ||  // rXYZ
      !readXyz(findTag(icc, size, 0x6758595A), g) ||  // gXYZ
      !readXyz(findTag(icc, size, 0x6258595A), b)) {  // bXYZ
    return std::nullopt;
  }
  // The three curves have to be there, but differ only in pathological profiles: the green
  // one is used for all channels.
  TransferFunction tr, tg, tb;
  if (!readTrc(findTag(icc, size, 0x72545243), tr) ||  // rTRC
      !readTrc(findTag(icc, size, 0x67545243), tg) ||  // gTRC
      !readTrc(findTag(icc, size, 0x62545243), tb)) {  // bTRC
    return std::nullopt;
  }
  ColorMatrix3 m;
  for (int i = 0; i < 3; i++) {
    m.m[i][0] = r[i];
    m.m[i][1] = g[i];
    m.m[i][2] = b[i];
  }
  ColorSpace out = MakeRGB(tg, m);
  // Snap well-known profiles so equality checks (and the fast paths behind them) hit.
  for (const ColorSpace& known : {SRGB(), DisplayP3(), AdobeRGB(), Rec2020(), SRGBLinear()}) {
    if (known.gamutEquals(out) && known.transfer.kind == out.transfer.kind) {
      bool same_tf = true;
      for (int i = 1; i < 16; i++) {
        const float x = static_cast<float>(i) / 16.0f;
        if (std::abs(known.transfer.toLinear(x) - out.transfer.toLinear(x)) > 1e-3f) {
          same_tf = false;
        }
      }
      if (same_tf) {
        out = known;
        break;
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// ColorSpaceXform
// ---------------------------------------------------------------------------------------------

auto NeedsHeadroomToneMap(float content_headroom, float target_headroom) -> bool {
  if (!(target_headroom > 0.0f)) return false;
  // Content with no known peak may go anywhere: it is fitted whatever it turns out to be.
  return !(content_headroom > 0.0f) || content_headroom > target_headroom;
}

// The same arithmetic as toneMapHeadroom in shaders/color.hlsl, in the same order.
void ToneMapHeadroom(float rgb[3], float content_headroom, float target_headroom) {
  if (!NeedsHeadroomToneMap(content_headroom, target_headroom)) return;
  const float m = std::max(std::max(rgb[0], rgb[1]), rgb[2]);
  const float knee = 0.8f * target_headroom;
  if (!(m > knee)) return;
  // x / (1 + x * (1/out - 1/in)): slope 1 at the knee, `out` at x = `in`, and towards `out` when
  // `in` is unbounded. Monotonic as long as in >= out, which NeedsHeadroomToneMap ensures.
  const float range_out = target_headroom - knee;
  const float inv_in = content_headroom > 0.0f ? 1.0f / (content_headroom - knee) : 0.0f;
  const float x = m - knee;
  const float mapped = knee + x / (1.0f + x * (1.0f / range_out - inv_in));
  const float k = mapped / m;
  rgb[0] *= k;
  rgb[1] *= k;
  rgb[2] *= k;
}

ColorSpaceXform::ColorSpaceXform(const ColorSpace& src_in, const ColorSpace& dst_in, float linear_scale)
    : src(src_in), dst(dst_in), scale(linear_scale) {
  gamut = dst.to_xyz_d50.inverted() * src.to_xyz_d50;
  gamut_identity = src.gamutEquals(dst);
  if (gamut_identity) {
    gamut = ColorMatrix3 {};
  }
  identity = gamut_identity && src.transfer == dst.transfer && scale == 1.0f;
}

void ColorSpaceXform::limitHeadroom(float content, float target) {
  content_headroom = content;
  target_headroom = target;
  if (NeedsHeadroomToneMap(content, target)) identity = false;
}

auto ColorSpaceXform::apply(const Color& c) const -> Color {
  if (identity) return c;
  float rgb[3] = {src.transfer.toLinear(c.r), src.transfer.toLinear(c.g), src.transfer.toLinear(c.b)};
  if (!gamut_identity) {
    gamut.apply(rgb, rgb);
  }
  if (NeedsHeadroomToneMap(content_headroom, target_headroom)) {
    ToneMapHeadroom(rgb, content_headroom, target_headroom);
  }
  return {dst.transfer.fromLinear(rgb[0] * scale), dst.transfer.fromLinear(rgb[1] * scale),
          dst.transfer.fromLinear(rgb[2] * scale), c.a};
}

} // namespace regfx
