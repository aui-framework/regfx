// Planes -> premultiplied RGBA in the requested light space, at luma resolution.

#include "video_common.hlsl"

#define DECODE_STANDARD 0
#define DECODE_BT2020_CL 1
#define DECODE_ICTCP_PQ 2
#define DECODE_ICTCP_HLG 3
#define DECODE_DOLBY_VISION 4

[[vk::binding(1, 0)]] cbuffer DecodeUBO : register(b0) {
  float4 u_plane_size[4];  // xy = texture size, zw = 1 / size
  float4 u_plane_xform[4]; // plane px = luma px * xy + zw
  int4 u_plane_map[4];     // texture channel -> component (0..3), -1 = unused
  float4 u_plane_scale;    // per plane: normalized sample -> code value
  float4 u_plane_filter;   // per plane: 1 = 4x4 LUT-filtered (chroma upscaler), 0 = direct
  float4 u_rows[3];        // code values -> RGB' (or Y'CbCr / ITP), w = offset
  float4 u_alpha;          // x = scale, y = offset, z = has alpha, w = input premultiplied
  int4 u_mode;             // x = decode mode, y = transfer, z = output space, w = num planes
  float4 u_transfer;       // TransferParams.p
  float4 u_lum;            // xyz = luminance coefficients, w = chroma LUT rows
  float4 u_cl;             // x = Kr, y = Kb, z = Kg (BT.2020 constant luminance)
  float4 u_itp_to_lms[3];  // ITP -> L'M'S'
  float4 u_lms_to_rgb[3];  // linear LMS -> linear RGB (source primaries)
#ifdef DOLBY_VISION
  float4 u_dv_pivots[9];  // per component: 9 pivots
  float4 u_dv_range;      // per component: the last pivot
  float4 u_dv_pieces[24]; // per component, 8 pieces: polynomial or MMR constant, w = MMR order
  float4 u_dv_mmr[144];   // per component, piece and order: x, y, z, 0 | xy, xz, yz, xyz
#endif
};

[[vk::binding(2, 0), vk::combinedImageSampler]] Texture2D<float4> u_plane0 : register(t0);
[[vk::binding(2, 0), vk::combinedImageSampler]] SamplerState u_plane0_sampler : register(s0);
[[vk::binding(3, 0), vk::combinedImageSampler]] Texture2D<float4> u_plane1 : register(t1);
[[vk::binding(3, 0), vk::combinedImageSampler]] SamplerState u_plane1_sampler : register(s1);
[[vk::binding(4, 0), vk::combinedImageSampler]] Texture2D<float4> u_plane2 : register(t2);
[[vk::binding(4, 0), vk::combinedImageSampler]] SamplerState u_plane2_sampler : register(s2);
[[vk::binding(5, 0), vk::combinedImageSampler]] Texture2D<float4> u_plane3 : register(t3);
[[vk::binding(5, 0), vk::combinedImageSampler]] SamplerState u_plane3_sampler : register(s3);
[[vk::binding(6, 0), vk::combinedImageSampler]] Texture2D<float4> u_chroma_lut : register(t4);
[[vk::binding(6, 0), vk::combinedImageSampler]] SamplerState u_chroma_lut_sampler : register(s4);

struct PSInput {
  float4 position : SV_Position;
  float2 coord : TEXCOORD0; // Luma pixels
};

float4 chromaWeights(float f) {
  float rows = u_lum.w;
  return u_chroma_lut.SampleLevel(u_chroma_lut_sampler, float2(0.5, (f * (rows - 1.0) + 0.5) / rows), 0.0);
}

float4 samplePlane(Texture2D<float4> tex, SamplerState smp, int index, float2 luma_px) {
  float4 size = u_plane_size[index];
  float4 xf = u_plane_xform[index];
  float2 pp = luma_px * xf.xy + xf.zw;
  if (u_plane_filter[index] < 0.5) {
    return tex.SampleLevel(smp, pp * size.zw, 0.0);
  }
  // Tap i samples base + i - 1
  float2 t = pp - 0.5;
  float2 base = floor(t);
  float2 f = t - base;
  float4 wx = chromaWeights(f.x);
  float4 wy = chromaWeights(f.y);
  float4 sum = float4(0.0, 0.0, 0.0, 0.0);
  [unroll] for (int j = 0; j < 4; j++) {
    float4 row = float4(0.0, 0.0, 0.0, 0.0);
    [unroll] for (int i = 0; i < 4; i++) {
      float2 uv = (base + float2(float(i) - 0.5, float(j) - 0.5)) * size.zw;
      row += wx[i] * tex.SampleLevel(smp, uv, 0.0);
    }
    sum += wy[j] * row;
  }
  return sum / max(dot(wx, 1.0.xxxx) * dot(wy, 1.0.xxxx), 1e-6);
}

float4 scatter(float4 comps, float4 s, int4 map, float scale) {
  s *= scale;
  [unroll] for (int c = 0; c < 4; c++) {
    int m = map[c];
    float4 sel = float4(m == 0, m == 1, m == 2, m == 3);
    comps = lerp(comps, s[c].xxxx, sel);
  }
  return comps;
}

#ifdef DOLBY_VISION
float reshape(int component, float3 signal) {
  float x = clamp(signal[component], u_dv_pivots[component * 3].x, u_dv_range[component]);
  // The piece x lies in: how many of the inner pivots are not above it.
  float4 inner0 = float4(u_dv_pivots[component * 3].yzw, u_dv_pivots[component * 3 + 1].x);
  float3 inner1 = u_dv_pivots[component * 3 + 1].yzw;
  int piece = int(dot(step(inner0, x.xxxx), 1.0.xxxx) + dot(step(inner1, x.xxx), 1.0.xxx) + 0.5);
  float4 p = u_dv_pieces[component * 8 + piece];
  int order = int(p.w + 0.5);
  float y = p.x;
  if (order == 0) {
    y = (p.z * x + p.y) * x + p.x;
  } else {
    float3 s = signal;
    float4 cross_terms = float4(s.x * s.y, s.x * s.z, s.y * s.z, s.x * s.y * s.z);
    float3 power = s;
    float4 cross_power = cross_terms;
    [unroll] for (int i = 0; i < 3; i++) {
      if (i < order) {
        int row = ((component * 8 + piece) * 3 + i) * 2;
        y += dot(u_dv_mmr[row].xyz, power) + dot(u_dv_mmr[row + 1], cross_power);
      }
      power *= s;
      cross_power *= cross_terms;
    }
  }
  return saturate(y);
}
#endif

float4 main(PSInput input) : SV_Target0 {
  float2 p = input.coord;
  int num = u_mode.w;

  float4 comps = float4(0.0, 0.0, 0.0, 0.0);
  comps = scatter(comps, samplePlane(u_plane0, u_plane0_sampler, 0, p), u_plane_map[0], u_plane_scale.x);
  if (num > 1) comps = scatter(comps, samplePlane(u_plane1, u_plane1_sampler, 1, p), u_plane_map[1], u_plane_scale.y);
  if (num > 2) comps = scatter(comps, samplePlane(u_plane2, u_plane2_sampler, 2, p), u_plane_map[2], u_plane_scale.z);
  if (num > 3) comps = scatter(comps, samplePlane(u_plane3, u_plane3_sampler, 3, p), u_plane_map[3], u_plane_scale.w);

  float alpha = u_alpha.z > 0.5 ? saturate(comps.w * u_alpha.x + u_alpha.y) : 1.0;
  float3 c = affine3(u_rows[0], u_rows[1], u_rows[2], comps.xyz);

  TransferParams tp;
  tp.trc = u_mode.y;
  tp.p = u_transfer;
  tp.lum = u_lum.xyz;

  int mode = u_mode.x;
  int space = u_mode.z;

  if (u_alpha.w > 0.5 && mode == DECODE_STANDARD) {
    c = alpha > 1e-6 ? c / alpha : float3(0.0, 0.0, 0.0);
  }

  float3 nl = c;
  float3 lin = float3(0.0, 0.0, 0.0);
  bool have_lin = false;

  if (mode == DECODE_BT2020_CL) {
    float y = c.x;
    float cb = c.y;
    float cr = c.z;
    float b = y + cb * (cb <= 0.0 ? 1.9404 : 1.5816);
    float r = y + cr * (cr <= 0.0 ? 1.7184 : 0.9936);
    float3 l = eotf(float3(r, y, b), tp);
    float g = (l.y - u_cl.x * l.x - u_cl.y * l.z) / u_cl.z;
    lin = float3(l.x, g, l.z);
    have_lin = true;
  } else if (mode == DECODE_ICTCP_PQ) {
    float3 lms = mul3(u_itp_to_lms[0], u_itp_to_lms[1], u_itp_to_lms[2], c);
    lms = pqToLinear(lms) * (PQ_MAX / SDR_WHITE);
    lin = mul3(u_lms_to_rgb[0], u_lms_to_rgb[1], u_lms_to_rgb[2], lms);
    have_lin = true;
  } else if (mode == DECODE_ICTCP_HLG) {
    float3 lms = mul3(u_itp_to_lms[0], u_itp_to_lms[1], u_itp_to_lms[2], c);
    float3 scene = mul3(u_lms_to_rgb[0], u_lms_to_rgb[1], u_lms_to_rgb[2], hlgInvOetf(lms));
    float ys = max(dot(tp.lum, scene), 1e-6);
    lin = scene * pow(ys, tp.p.y - 1.0) * tp.p.x;
    have_lin = true;
  }
#ifdef DOLBY_VISION
  else if (mode == DECODE_DOLBY_VISION) {
    float3 s = saturate(comps.xyz * u_alpha.x);
    s = float3(reshape(0, s), reshape(1, s), reshape(2, s));
    float3 lms = affine3(u_itp_to_lms[0], u_itp_to_lms[1], u_itp_to_lms[2], s);
    lms = pqToLinear(saturate(lms)) * (PQ_MAX / SDR_WHITE);
    lin = mul3(u_lms_to_rgb[0], u_lms_to_rgb[1], u_lms_to_rgb[2], lms);
    have_lin = true;
  }
#endif

  float3 outc;
  if (space == SPACE_NONLINEAR) {
    outc = have_lin ? oetf(lin, tp) : nl;
  } else {
    if (!have_lin) lin = eotf(nl, tp);
    outc = space == SPACE_SIGMOID ? sigmoidize(lin, tp.p.z, tp.p.w) : lin;
  }

  return float4(outc * alpha, alpha);
}
