// Linearize -> tone map (gain from the brightest target channel) -> gamut map -> target transfer -> dither.

#include "video_common.hlsl"
#include "video_tonemap.hlsl"

#define GAMUT_CLIP 0
#define GAMUT_DESATURATE 1
#define GAMUT_PERCEPTUAL 2
#define GAMUT_RELATIVE 3
#define GAMUT_HIGHLIGHT 4

#define FLAG_PEAK_DETECT 1
#define FLAG_PREMULTIPLY_OUT 2
#define FLAG_TONE_MAP 4
#define FLAG_SRC_GAMUT_WIDER 8
#define FLAG_BLACK_POINT 16

[[vk::binding(1, 0)]] cbuffer OutputUBO : register(b0) {
  float4 u_src_size;      // xy = size, zw = 1 / size
  float4 u_xform;         // src px = dst px * xy + zw
  int4 u_spaces;          // x = input light space, y = source transfer, z = target transfer, w = flags
  int4 u_mapping;         // x = tone mapping function, y = gamut mapping, z = dither bits (0 = off)
  float4 u_src_tp;        // source TransferParams.p
  float4 u_dst_tp;        // target TransferParams.p
  float4 u_src_lum;       // xyz = source luminance coefficients, w = exposure
  float4 u_dst_lum;       // xyz = target luminance coefficients, w = linear output scale
  float4 u_src_to_dst[3]; // linear source RGB -> linear target RGB
  float4 u_src_to_lms[3]; // linear source RGB -> LMS
  float4 u_lms_to_dst[3]; // LMS -> linear target RGB
  float4 u_dst_to_lms[3]; // linear target RGB -> LMS
  float4 u_lms_to_src[3]; // LMS -> linear source RGB
  float4 u_tone;          // PQ: src_min, src_max, dst_min, dst_max
  float4 u_tone2;         // x = param, y = scene average (PQ, 0 = unknown), z = saturation, w = perceptual knee
  float4 u_peak;          // x = detected peak floor (PQ), y = cap (PQ), z = target peak (linear), w = highlight saturation
};

[[vk::binding(2, 0), vk::combinedImageSampler]] Texture2D<float4> u_src : register(t0);
[[vk::binding(2, 0), vk::combinedImageSampler]] SamplerState u_src_sampler : register(s0);
[[vk::binding(3, 0), vk::combinedImageSampler]] Texture2D<float4> u_peak_state : register(t1);
[[vk::binding(3, 0), vk::combinedImageSampler]] SamplerState u_peak_state_sampler : register(s1);

struct PSInput {
  float4 position : SV_Position;
  float2 coord : TEXCOORD0; // Pixels relative to the target rect
};


float3 lmspToItp(float3 l) {
  return float3(0.5 * l.x + 0.5 * l.y,
                (6610.0 * l.x - 13613.0 * l.y + 7003.0 * l.z) / 4096.0,
                (17933.0 * l.x - 17390.0 * l.y - 543.0 * l.z) / 4096.0);
}

float3 itpToLmsp(float3 i) {
  return float3(i.x + 0.00860904 * i.y + 0.11102963 * i.z,
                i.x - 0.00860904 * i.y - 0.11102963 * i.z,
                i.x + 0.56003134 * i.y - 0.32062717 * i.z);
}

float3 lmsToItp(float3 lms) { return lmspToItp(linearToPq(max(lms, 0.0) * (SDR_WHITE / PQ_MAX))); }
float3 itpToLms(float3 itp) { return pqToLinear(itpToLmsp(itp)) * (PQ_MAX / SDR_WHITE); }

float3 itpToDst(float3 itp) { return mul3(u_lms_to_dst[0], u_lms_to_dst[1], u_lms_to_dst[2], itpToLms(itp)); }
float3 itpToSrc(float3 itp) { return mul3(u_lms_to_src[0], u_lms_to_src[1], u_lms_to_src[2], itpToLms(itp)); }

float3 dstToLms(float3 c) { return mul3(u_dst_to_lms[0], u_dst_to_lms[1], u_dst_to_lms[2], c); }
float3 dstToSrc(float3 c) { return mul3(u_lms_to_src[0], u_lms_to_src[1], u_lms_to_src[2], dstToLms(c)); }

bool inDstGamut(float3 rgb, float peak) {
  return all(rgb >= -1e-4) && all(rgb <= peak * 1.0001 + 1e-5);
}

// Largest in-gamut chroma along `dir` at intensity I. The source gamut is the source primaries
// under the target peak: the tone curve has already brought every channel below it, so a
// colour that only the peak limits has nothing left to be compressed from.
float gamutBoundary(float I, float2 dir, bool dst, float peak) {
  float lo = 0.0;
  float hi = 0.6;
  [loop] for (int i = 0; i < 12; i++) {
    float mid = 0.5 * (lo + hi);
    float3 itp = float3(I, dir * mid);
    float3 rgb = itpToDst(itp);
    bool inside;
    if (dst) {
      inside = inDstGamut(rgb, peak);
    } else {
      inside = all(rgb <= peak * 1.0001 + 1e-5) && all(itpToSrc(itp) >= -1e-4);
    }
    if (inside) lo = mid; else hi = mid;
  }
  return lo;
}

static const float RAY_MAX = 16.0;

// Largest t in [0, RAY_MAX] with g + t * d inside the target gamut or, with `src`, inside the
// source primaries and under the target peak. Both volumes are convex in linear light, so this
// is exact and, unlike the bisection above, continuous in its arguments.
float rayLimit(float3 g, float3 d, bool src, float peak) {
  float t = RAY_MAX;
  [unroll] for (int i = 0; i < 3; i++) {
    if (d[i] > 1e-7) t = min(t, (peak - g[i]) / d[i]);
    if (!src && d[i] < -1e-7) t = min(t, -g[i] / d[i]);
  }
  if (src) {
    float3 gs = dstToSrc(g);
    float3 ds = dstToSrc(d);
    [unroll] for (int j = 0; j < 3; j++) {
      if (ds[j] < -1e-7) t = min(t, -gs[j] / ds[j]);
    }
  }
  return max(t, 0.0);
}

float itpChroma(float3 rgb) {
  return length(lmsToItp(dstToLms(rgb)).yz);
}

// Colours outside the LMS cone (scaler undershoot, sources wider than BT.2020) have no ICtCp
// representation. They are desaturated towards their own luminance until they do, which keeps
// the luminance; anything darker than black becomes black.
float3 toLmsCone(float3 c) {
  float3 lms = dstToLms(c);
  if (all(lms >= 0.0)) return c;
  float y = max(dot(u_dst_lum.xyz, c), 0.0);
  float3 gray = dstToLms(float3(y, y, y));
  float t = 1.0;
  [unroll] for (int i = 0; i < 3; i++) {
    if (lms[i] < 0.0) t = min(t, gray[i] / max(gray[i] - lms[i], 1e-9));
  }
  return y + saturate(t) * (c - y);
}

float3 desaturateToGamut(float3 c, float peak) {
  float y = clamp(dot(u_dst_lum.xyz, c), 0.0, peak);
  float t = 1.0;
  [unroll] for (int i = 0; i < 3; i++) {
    float v = c[i];
    if (v > peak) t = min(t, (peak - y) / max(v - y, 1e-6));
    if (v < 0.0) t = min(t, y / max(y - v, 1e-6));
  }
  return y + saturate(t) * (c - y);
}

float3 gamutMap(float3 c, int mode, bool src_wider, float peak) {
  if (mode == GAMUT_HIGHLIGHT) {
    return inDstGamut(c, peak) ? c : float3(peak, 0.0, peak);
  }
  if (mode == GAMUT_DESATURATE) {
    return clamp(desaturateToGamut(c, peak), 0.0, peak);
  }
  if (mode == GAMUT_PERCEPTUAL || mode == GAMUT_RELATIVE) {
    bool inside = inDstGamut(c, peak);
    if (inside && (mode == GAMUT_RELATIVE || !src_wider)) return c;
    c = toLmsCone(c);
    float3 itp = lmsToItp(dstToLms(c));
    float chroma = length(itp.yz);
    if (chroma > 1e-5) {
      float2 dir = itp.yz / chroma;
      // Only perceptual mapping with a wider source gets here while already in gamut. Such a
      // pixel is left untouched whenever chroma <= knee * cd, and cd is at least the boundary
      // along `dir`: it is enough that the point at chroma / knee is still inside the target
      // gamut. One probe replaces the boundary searches for the (common) low-chroma pixels.
      if (inside) {
        float knee_rel = u_tone2.w;
        float probe = knee_rel > 0.0 ? chroma / knee_rel : 1e9;
        if (probe <= 0.6 && inDstGamut(itpToDst(float3(itp.x, dir * probe)), peak)) {
          return clamp(c, 0.0, peak);
        }
      }
      // The target boundary is the larger of two estimates: the bisection along the constant
      // hue line, and the chroma where the straight (linear light) segment from the neutral of
      // the same intensity leaves the gamut. Near the blue and red primaries the hue line runs
      // almost tangent to a gamut face, where the bisection alone is ill-conditioned (a barely
      // out-of-gamut blue lost half of its chroma) and jumps between neighbouring colours.
      float3 gray = min(itpToDst(float3(itp.x, 0.0, 0.0)), peak);
      float3 dv = c - gray;
      float cd = itpChroma(gray + rayLimit(gray, dv, false, peak) * dv);
      cd = max(cd, gamutBoundary(itp.x, dir, true, peak));
      if (inside) cd = max(cd, chroma);
      float mapped = min(chroma, cd);
      bool changed = chroma > cd;
      if (mode == GAMUT_PERCEPTUAL) {
        float knee = u_tone2.w * cd;
        float cs = chroma;
        if (src_wider) {
          float ts = rayLimit(gray, dv, true, peak);
          if (ts > 1.0) cs = max(cs, itpChroma(gray + ts * dv));
          cs = max(cs, gamutBoundary(itp.x, dir, false, peak));
        }
        float x = chroma - knee;
        if (x > 0.0 && cs > cd * 1.0001) {
          float a = cd - knee;
          float b = cs - knee;
          mapped = min(knee + x / (1.0 + x * (1.0 / max(a, 1e-6) - 1.0 / max(b, 1e-6))), cd);
          changed = true;
        }
      }
      // Untouched colours skip the ICtCp round trip.
      if (changed) c = itpToDst(float3(itp.x, dir * mapped));
    }
  }
  return clamp(c, 0.0, peak);
}

float4 main(PSInput input) : SV_Target0 {
  float2 p = input.coord;
  int flags = u_spaces.w;

  TransferParams src_tp;
  src_tp.trc = u_spaces.y;
  src_tp.p = u_src_tp;
  src_tp.lum = u_src_lum.xyz;

  TransferParams dst_tp;
  dst_tp.trc = u_spaces.z;
  dst_tp.p = u_dst_tp;
  dst_tp.lum = u_dst_lum.xyz;

  float2 sp = p * u_xform.xy + u_xform.zw;
  float4 c = unpremultiply(u_src.SampleLevel(u_src_sampler, sp * u_src_size.zw, 0.0));
  float3 lin = spaceToLinear(c.rgb, u_spaces.x, src_tp) * u_src_lum.w;

  float peak = u_peak.z;
  float3 dst;

  if ((flags & FLAG_TONE_MAP) != 0) {
    ToneParams tparams;
    tparams.src_min = u_tone.x;
    tparams.src_max = u_tone.y;
    tparams.dst_min = u_tone.z;
    tparams.dst_max = u_tone.w;
    tparams.scene_avg = u_tone2.y;
    tparams.param = u_tone2.x;
    if ((flags & FLAG_PEAK_DETECT) != 0) {
      float4 state = u_peak_state.SampleLevel(u_peak_state_sampler, float2(0.5, 0.5), 0.0);
      if (state.b > 0.5) {
        tparams.src_max = clamp(state.r, u_peak.x, u_peak.y);
        tparams.scene_avg = min(state.g, tparams.src_max);
      }
    }

    // The curve is applied as a gain on linear light, which keeps hue and saturation, and by
    // default is driven by the brightest target channel: no channel is left above the target
    // peak for the gamut mapping to wash out towards white. The price is that a saturated colour
    // comes out darker than a neutral one of the same intensity. A highlight saturation below 1
    // moves the driving signal towards the ICtCp intensity, which trades that darkening for
    // channels above the peak. Neutral colours map exactly as the curve says either way.
    float3 d = mul3(u_src_to_dst[0], u_src_to_dst[1], u_src_to_dst[2], lin);
    float m = max(max(d.r, d.g), d.b);
    float gain = 1.0;
    if (m > 1e-6) {
      float nits = m * SDR_WHITE;
      float signal = nitsToPq(nits);
      if (u_peak.w < 1.0) {
        float intensity = lmsToItp(mul3(u_src_to_lms[0], u_src_to_lms[1], u_src_to_lms[2], lin)).x;
        signal = lerp(min(intensity, signal), signal, saturate(u_peak.w));
        nits = max(pqToNits(signal), 1e-4);
      }
      float shown = pqToNits(toneMap(u_mapping.x, signal, tparams));
      if ((flags & FLAG_BLACK_POINT) != 0) {
        // The curve ends at the display's black, which the display adds by itself: it is sent as 0.
        float black = pqToNits(tparams.dst_min);
        float white = pqToNits(tparams.dst_max);
        shown = max(shown - black, 0.0) * white / (white - black);
      }
      gain = shown / nits;
    }
    if (u_tone2.z != 1.0) {
      float3 itp = lmsToItp(mul3(u_src_to_lms[0], u_src_to_lms[1], u_src_to_lms[2], lin * gain));
      dst = itpToDst(float3(itp.x, itp.yz * u_tone2.z));
    } else {
      dst = d * gain;
    }
  } else {
    dst = mul3(u_src_to_dst[0], u_src_to_dst[1], u_src_to_dst[2], lin);
  }

  dst = gamutMap(dst, u_mapping.y, (flags & FLAG_SRC_GAMUT_WIDER) != 0, peak);

  float3 outc = oetf(dst * u_dst_lum.w, dst_tp);

  if (u_mapping.z > 0) {
    float levels = exp2(float(u_mapping.z)) - 1.0;
    outc = saturate(outc + bayer8(p) / levels);
  }

  float alpha = c.a;
  if ((flags & FLAG_PREMULTIPLY_OUT) != 0) outc *= alpha;
  return float4(outc, alpha);
}
