#ifndef VIDEO_TONEMAP_HLSL_
#define VIDEO_TONEMAP_HLSL_

#include "video_common.hlsl"

// regfx::video::ToneMapping. Curves map PQ intensity to PQ intensity.

#define TM_AUTO 0
#define TM_CLIP 1
#define TM_LINEAR 2
#define TM_SPLINE 3
#define TM_BT2390 4
#define TM_BT2446A 5
#define TM_REINHARD 6
#define TM_MOBIUS 7
#define TM_HABLE 8

struct ToneParams {
  float src_min;
  float src_max;
  float dst_min;
  float dst_max;
  float scene_avg; // 0 = unknown
  float param;
};

float tmClip(float x, ToneParams p) {
  return clamp(x, p.dst_min, p.dst_max);
}

float tmLinear(float x, ToneParams p) {
  float t = (x - p.src_min) / max(p.src_max - p.src_min, 1e-6);
  return p.dst_min + t * p.param * (p.dst_max - p.dst_min);
}

// Two hyperbolas joined by a straight line, C1 continuous and monotonic. The line goes through the
// knee: the scene's average, and where it is shown. The approach is that of libplacebo's spline, with
// its constants, so that a picture looks here as it does in the players built on that.
//
// The knee keeps its place in the range, only pulled towards being shown as bright as it is. A scene
// that is all highlights (a fade to white) thus stays at the top of the display's range: held to a
// fixed level below it, it came out grey, with what little it varies by stretched over the rest.
float tmSpline(float x, ToneParams p) {
  const float KNEE_MIN = 0.1;
  const float KNEE_MAX = 0.8;
  const float KNEE_DEFAULT = 0.4;
  const float KNEE_RELATIVE = 0.4; // 0: as bright as in the source, 1: at the same place of the range
  float src_range = max(p.src_max - p.src_min, 1e-4);
  float dst_range = max(p.dst_max - p.dst_min, 1e-4);

  float place = p.scene_avg > 0.0 ? (p.scene_avg - p.src_min) / src_range : KNEE_DEFAULT;
  place = clamp(place, KNEE_MIN, KNEE_MAX);
  float src_knee = p.src_min + place * src_range;
  float relative = p.dst_min + place * dst_range;
  float dst_knee_min = p.dst_min + KNEE_MIN * dst_range;
  float dst_knee_max = p.dst_min + KNEE_MAX * dst_range;
  // A knee darker than the display's black cannot be shown as it is.
  float t = saturate((src_knee - p.dst_min) / (dst_knee_min - p.dst_min));
  float weight = lerp(1.0, KNEE_RELATIVE, t * t * (3.0 - 2.0 * t));
  float dst_knee = max(lerp(min(src_knee, dst_knee_max), relative, weight), dst_knee_min);

  // From here on relative to the knee.
  float in_min = p.src_min - src_knee;
  float in_max = p.src_min + src_range - src_knee;
  float out_min = p.dst_min - dst_knee;
  float out_max = p.dst_min + dst_range - dst_knee;

  // The closer the two peaks, the closer to 1 the slope at the knee.
  float ratio = clamp(1.5 * (p.src_max / max(p.dst_max, 1e-4) - 1.0), 0.2, 1.2);
  float slope = pow(out_min / in_min, (1.0 - p.param) * ratio);

  float v = clamp(x - src_knee, in_min, in_max);
  if (v < 0.0) {
    float k = (slope * in_min - out_min) / (out_min * in_min);
    return dst_knee + slope * v / (1.0 + k * v);
  }
  // Straight a little past the knee, where there is something to compress above it.
  float line_out = slope * in_max > out_max ? 0.135 * out_max : 0.0;
  float line_in = line_out / slope;
  if (v <= line_in) return dst_knee + slope * v;
  float rest_in = in_max - line_in;
  float rest_out = out_max - line_out;
  float q = (slope * rest_in - rest_out) / (rest_out * rest_in);
  float d = v - line_in;
  return dst_knee + line_out + slope * d / (1.0 + q * d);
}

// ITU-R BT.2390 EETF
float tmBt2390(float x, ToneParams p) {
  float range = max(p.src_max - p.src_min, 1e-6);
  float e = saturate((x - p.src_min) / range);
  float max_lum = (p.dst_max - p.src_min) / range;
  float min_lum = (p.dst_min - p.src_min) / range;
  float offset = p.param;
  float ks = (1.0 + offset) * max_lum - offset;
  if (e > ks && ks < 1.0) {
    float t = (e - ks) / (1.0 - ks);
    float t2 = t * t;
    float t3 = t2 * t;
    e = (2.0 * t3 - 3.0 * t2 + 1.0) * ks + (t3 - 2.0 * t2 + t) * (1.0 - ks) + (-2.0 * t3 + 3.0 * t2) * max_lum;
  }
  float inv = 1.0 - e;
  e += min_lum * inv * inv * inv * inv;
  return e * range + p.src_min;
}

// ITU-R BT.2446 method A
float tmBt2446a(float x, ToneParams p) {
  float lhdr = pqToNits(p.src_max);
  float lsdr = pqToNits(p.dst_max);
  float y = pqToNits(x) / lhdr;
  float rho_hdr = 1.0 + 32.0 * pow(lhdr / 10000.0, 1.0 / 2.4);
  float rho_sdr = 1.0 + 32.0 * pow(lsdr / 10000.0, 1.0 / 2.4);
  float yp = log(1.0 + (rho_hdr - 1.0) * pow(saturate(y), 1.0 / 2.4)) / log(rho_hdr);
  float yc;
  if (yp <= 0.7399) {
    yc = 1.0770 * yp;
  } else if (yp < 0.9909) {
    yc = -1.1510 * yp * yp + 2.7811 * yp - 0.6302;
  } else {
    yc = 0.5 * yp + 0.5;
  }
  float ysdr = (pow(rho_sdr, yc) - 1.0) / (rho_sdr - 1.0);
  return nitsToPq(pow(saturate(ysdr), 2.4) * lsdr);
}

float tmReinhard(float x, ToneParams p) {
  float dst = pqToNits(p.dst_max);
  float r = pqToNits(x) / dst;
  float peak = pqToNits(p.src_max) / dst;
  float offset = (1.0 - p.param) / p.param;
  float y = r / (r + offset) * (peak + offset) / peak;
  return nitsToPq(y * dst);
}

float tmMobius(float x, ToneParams p) {
  float dst = pqToNits(p.dst_max);
  float r = pqToNits(x) / dst;
  float peak = pqToNits(p.src_max) / dst;
  float j = p.param;
  if (r <= j || peak <= 1.0) return nitsToPq(min(r, 1.0) * dst);
  float a = -j * j * (peak - 1.0) / (j * j - 2.0 * j + peak);
  float b = (j * j - 2.0 * j * peak + peak) / max(peak - 1.0, 1e-6);
  float y = (b * b + 2.0 * b * j + j * j) / (b - a) * (r + a) / (r + b);
  return nitsToPq(y * dst);
}

float hableCurve(float x) {
  const float A = 0.15, B = 0.50, C = 0.10, D = 0.20, E = 0.02, F = 0.30;
  return (x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F) - E / F;
}

float tmHable(float x, ToneParams p) {
  float dst = pqToNits(p.dst_max);
  float r = pqToNits(x) / dst;
  float peak = pqToNits(p.src_max) / dst;
  return nitsToPq(hableCurve(r) / hableCurve(peak) * dst);
}

float toneMap(int fn, float x, ToneParams p) {
  if (fn == TM_LINEAR) return tmLinear(x, p);
  if (fn == TM_SPLINE) return tmSpline(x, p);
  if (fn == TM_BT2390) return tmBt2390(x, p);
  if (fn == TM_BT2446A) return tmBt2446a(x, p);
  if (fn == TM_REINHARD) return tmReinhard(x, p);
  if (fn == TM_MOBIUS) return tmMobius(x, p);
  if (fn == TM_HABLE) return tmHable(x, p);
  return tmClip(x, p);
}

#endif
