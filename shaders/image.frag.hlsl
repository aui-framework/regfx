#include <constants.hlsl>
#include <color.hlsl>
#include <bspline.hlsl>
#include <dithering.hlsl>
#define LINE_CAP_BUTT 0
#define LINE_CAP_ROUND 1
#define LINE_CAP_SQUARE 2
#include <sdf_shape.hlsl>
#include <clip_mask.hlsl>

#define IMG_MASK 1
#define IMG_CUBIC 2
#define IMG_ALPHA_ONLY 4
#define IMG_GRAY 8
#define IMG_CLAMP 16
#define IMG_XFORM 32
#define IMG_DST_READ 64
#define IMG_DECAL_X 128
#define IMG_DECAL_Y 256
#define IMG_OPAQUE 512
#define IMG_MIPMAP 1024
#define IMG_MASK_COVERAGE 2048
#define IMG_BSPLINE 4096

[[vk::binding(1, 0)]] cbuffer FragmentUBO : register(b0) {
    int u_flags;
    int u_blendMode;
    float u_lodBias;
    float u_ditherScale;
    float4 u_texSize;   // w, h, 1/w, 1/h
    float4 u_cubic;     // B, C, last mip level, ceiling of a filtered texel over its alpha (0: 1)
    float4 u_dstXform;  // dst copy uv = devicepos * xy + zw
    float4 u_srcTf0;
    float4 u_srcTf1;
    float4 u_dstTf0;
    float4 u_dstTf1;
    float4 u_gamut[3];  // rows of linear src -> linear dst; w: linear scale, content headroom, target headroom
    int4 u_cfTypes;
    float4 u_cf[20];
};

[[vk::binding(2, 0), vk::combinedImageSampler]] Texture2D<float4> s_texture : register(t0);
[[vk::binding(2, 0), vk::combinedImageSampler]] SamplerState s_texture_sampler : register(s0);
[[vk::binding(3, 0), vk::combinedImageSampler]] Texture2D<float4> s_mask : register(t1);
[[vk::binding(3, 0), vk::combinedImageSampler]] SamplerState s_mask_sampler : register(s1);
[[vk::binding(4, 0), vk::combinedImageSampler]] Texture2D<float4> s_dst : register(t2);
[[vk::binding(4, 0), vk::combinedImageSampler]] SamplerState s_dst_sampler : register(s2);

struct PSInput {
    float4 position : SV_Position;
    float2 centerpos : TEXCOORD0;
    float2 texuv : TEXCOORD1;
    float4 maskuv : TEXCOORD2;
    float2 devicepos : TEXCOORD3;
    nointerpolation float2 half_bounds : TEXCOORD4;
    nointerpolation float4 rounding : TEXCOORD5;
    nointerpolation float4 clamp_rect : TEXCOORD6;
    nointerpolation float4 color : TEXCOORD7;
    nointerpolation float4 pixel_steps : TEXCOORD8; // LocalPixelSteps
};

// Mitchell-Netravali weights for the 4 taps around a texel fraction t.
float4 cubicWeights(float t, float B, float C) {
    float t2 = t * t;
    float t3 = t2 * t;
    float4 w;
    // |x| in [1, 2): tap 0 (x = 1 + t) and tap 3 (x = 2 - t); |x| < 1: taps 1 and 2.
    float x0 = 1.0 + t;
    float x1 = t;
    float x2 = 1.0 - t;
    float x3 = 2.0 - t;
    float a = -B - 6.0 * C;
    float b = 6.0 * B + 30.0 * C;
    float c = -12.0 * B - 48.0 * C;
    float d = 8.0 * B + 24.0 * C;
    float e = 12.0 - 9.0 * B - 6.0 * C;
    float f = -18.0 + 12.0 * B + 6.0 * C;
    float g = 6.0 - 2.0 * B;
    w.x = ((a * x0 + b) * x0 + c) * x0 + d;
    w.y = (e * x1 + f) * x1 * x1 + g;
    w.z = (e * x2 + f) * x2 * x2 + g;
    w.w = ((a * x3 + b) * x3 + c) * x3 + d;
    return w / 6.0;
}

// One bilinear tap with the edge handling of the draw applied (decal fade / clamp), so that a
// multi-tap filter treats the content rect exactly like a single sample would.
float4 fetchTap(float2 uv, float4 cr) {
    float inside = 1.0;
    if (u_flags & IMG_DECAL_X) uv.x = tileCoord(uv.x, cr.x, cr.z, TILE_DECAL, 0.5 * u_texSize.z, inside);
    if (u_flags & IMG_DECAL_Y) uv.y = tileCoord(uv.y, cr.y, cr.w, TILE_DECAL, 0.5 * u_texSize.w, inside);
    if (u_flags & IMG_CLAMP) uv = clamp(uv, cr.xy, cr.zw);
    return s_texture.SampleLevel(s_texture_sampler, uv, 0.0) * inside;
}

// Cubic B-spline upsample, matching fx_effect.frag.hlsl: a reduced-resolution intermediate
// (a blur pyramid level) can be composited straight into the destination.
float4 sampleBSpline(float2 uv, float4 cr) {
    BSpline4 b = bspline4(uv, u_texSize.zw);
    return b.g0.y * (b.g0.x * fetchTap(float2(b.h0.x, b.h0.y), cr) + b.g1.x * fetchTap(float2(b.h1.x, b.h0.y), cr)) +
           b.g1.y * (b.g0.x * fetchTap(float2(b.h0.x, b.h1.y), cr) + b.g1.x * fetchTap(float2(b.h1.x, b.h1.y), cr));
}

float4 sampleCubic(float2 uv, float4 clamp_rect) {
    float2 texel = uv * u_texSize.xy - 0.5;
    float2 base = floor(texel);
    float2 f = texel - base;
    float4 wx = cubicWeights(f.x, u_cubic.x, u_cubic.y);
    float4 wy = cubicWeights(f.y, u_cubic.x, u_cubic.y);
    float4 sum = float4(0.0, 0.0, 0.0, 0.0);
    [loop] for (int j = 0; j < 4; j++) {
        float4 row = float4(0.0, 0.0, 0.0, 0.0);
        [unroll] for (int i = 0; i < 4; i++) {
            float2 tuv = (base + float2(i - 1, j - 1) + 0.5) * u_texSize.zw;
            if (u_flags & IMG_CLAMP) tuv = clamp(tuv, clamp_rect.xy, clamp_rect.zw);
            row += wx[i] * s_texture.SampleLevel(s_texture_sampler, tuv, 0.0);
        }
        sum += wy[j] * row;
    }
    // Negative lobes may overshoot: keep the result a valid premultiplied color, no brighter than
    // the texture can hold -- SDR white for a unorm one, far more for a float (HDR) one.
    sum.a = saturate(sum.a);
    sum.rgb = clamp(sum.rgb, 0.0, sum.a * (u_cubic.w > 0.0 ? u_cubic.w : 1.0));
    return sum;
}

// Minification: a real resampling filter instead of trilinear.
//
// The picture is reduced the way an image resizer does it: a Catmull-Rom kernel stretched to the
// pixel footprint (two pixels each way, with its negative lobes -- those are what keeps detail
// crisp where a box or a tent turns it to mush). Evaluated on level 0 that would take hundreds of
// texels at a strong reduction, so it runs on a mip instead -- but a sharp one, whose texels are
// 0.35..0.7 of a pixel: the box filter the level was built with is then too narrow to cost
// sharpness, and the kernel never spans more than 12 texels an axis.
//
// Those texels are not fetched one by one. On each axis they fall into the two negative lobes and
// two or three slices of the positive one; all weights within a group share a sign, so one
// bilinear tap at the group's centroid carrying its summed weight stands for the group. That is
// 4 or 5 taps an axis, 16..25 fetches, within a fraction of a level of the full kernel.
#define REDUCE_GROUPS 5
#define REDUCE_TEXELS 13

float catmullRom(float d) {
    d = abs(d);
    if (d < 1.0) return (1.5 * d - 2.5) * d * d + 1.0;
    if (d < 2.0) return ((-0.5 * d + 2.5) * d - 4.0) * d + 2.0;
    return 0.0;
}

// One axis: `x` is the sample position in texels of the level (texel i centered on i), `t` the
// size of one such texel in pixels. Returns tap positions (texels) and normalized weights.
void reduceAxis(float x, float t, int slices, out float pos[REDUCE_GROUPS], out float wgt[REDUCE_GROUPS]) {
    // Enlarged on this axis: the kernel stays one texel wide and simply interpolates.
    float tt = min(t, 1.0);
    float W[REDUCE_GROUPS] = {0.0, 0.0, 0.0, 0.0, 0.0};
    float P[REDUCE_GROUPS] = {0.0, 0.0, 0.0, 0.0, 0.0};
    float first = ceil(x - 2.0 / tt) - x;
    float total = 0.0;
    [loop] for (int k = 0; k < REDUCE_TEXELS; k++) {
        float o = first + float(k);  // texel offset from the sample position
        float d = o * tt;            // the same in pixels
        float w = catmullRom(d);
        int g = d < -1.0 ? 0 : (d >= 1.0 ? slices + 1 : 1 + min(int((d + 1.0) * 0.5 * float(slices)), slices - 1));
        W[g] += w;
        P[g] += w * o;
        total += w;
    }
    float inv = 1.0 / total;
    [unroll] for (int g2 = 0; g2 < REDUCE_GROUPS; g2++) {
        bool used = abs(W[g2]) > 1e-5;
        pos[g2] = x + (used ? P[g2] / W[g2] : 0.0);
        wgt[g2] = used ? W[g2] * inv : 0.0;
    }
}

float4 sampleReduced(float2 uv, float4 cr) {
    float2 dx = ddx(uv);
    float2 dy = ddy(uv);
    // Texels of level 0 one pixel step covers, along each texture axis.
    float2 s0 = float2(length(float2(dx.x, dy.x)), length(float2(dx.y, dy.y))) * u_texSize.xy;
    float smax = max(s0.x, s0.y);
    if (smax <= 1.0) return s_texture.SampleLevel(s_texture_sampler, (u_flags & IMG_CLAMP) ? clamp(uv, cr.xy, cr.zw) : uv, 0.0);

    float level = clamp(floor(log2(smax) - 0.5 + u_lodBias), 0.0, u_cubic.z);
    float2 size = max(floor(u_texSize.xy * exp2(-level)), 1.0);
    float2 t = 1.0 / max(float2(length(float2(dx.x, dy.x)), length(float2(dx.y, dy.y))) * size, 1e-6);
    float2 x = uv * size - 0.5;

    // A third slice of the positive lobe only where it is more than four texels wide.
    int nx = t.x < 0.5 ? 3 : 2;
    int ny = t.y < 0.5 ? 3 : 2;
    float px[REDUCE_GROUPS], wx[REDUCE_GROUPS], py[REDUCE_GROUPS], wy[REDUCE_GROUPS];
    reduceAxis(x.x, t.x, nx, px, wx);
    reduceAxis(x.y, t.y, ny, py, wy);

    float2 inv_size = 1.0 / size;
    float4 sum = float4(0.0, 0.0, 0.0, 0.0);
    [loop] for (int j = 0; j < ny + 2; j++) {
        float4 row = float4(0.0, 0.0, 0.0, 0.0);
        [loop] for (int i = 0; i < nx + 2; i++) {
            float2 tuv = (float2(px[i], py[j]) + 0.5) * inv_size;
            if (u_flags & IMG_CLAMP) tuv = clamp(tuv, cr.xy, cr.zw);
            row += wx[i] * s_texture.SampleLevel(s_texture_sampler, tuv, level);
        }
        sum += wy[j] * row;
    }
    // Negative lobes may overshoot: keep the result a valid premultiplied color, no brighter than
    // the texture can hold -- SDR white for a unorm one, far more for a float (HDR) one.
    sum.a = saturate(sum.a);
    sum.rgb = clamp(sum.rgb, 0.0, sum.a * (u_cubic.w > 0.0 ? u_cubic.w : 1.0));
    return sum;
}


// Coverage of the rounded rect of the draw. Most pixels of an image are inside it: only the
// ones on its edge pay for the edge.
float ImageCoverage(PSInput input) {
    // A rect that is all inside (image::Instance::a_clip): the same for every pixel of the
    // primitive, so the branch is free.
    [branch] if (input.rounding.x < 0.0) return 1.0;
    const float2 p = input.centerpos;
    const float4 steps = input.pixel_steps;
    [branch] if (RoundedRectInterior(p, input.half_bounds, SelectCornerRadius(p, input.rounding), rcp(InvMaxPixel(steps)))) return 1.0;
    return RoundedRectCoverage(p, input.half_bounds, input.rounding, steps);
}


float4 main(PSInput input) : SV_Target0 {
    // The plain picture: one sample, its edge and maybe a clip mask. It is most of what is
    // drawn (a photo, an icon, a layer or a plane put back), and it should not pay for the
    // tests of everything else an image draw can be.
    const int plain_flags = IMG_CLAMP | IMG_OPAQUE | IMG_MASK;
    [branch] if ((u_flags & ~plain_flags) == 0 && u_ditherScale == 0.0 && all(u_cfTypes == int4(CF_NONE, CF_NONE, CF_NONE, CF_NONE))) {
        float2 suv = (u_flags & IMG_CLAMP) ? clamp(input.texuv, input.clamp_rect.xy, input.clamp_rect.zw) : input.texuv;
        float4 texel = s_texture.SampleLevel(s_texture_sampler, suv, 0.0);
        if (u_flags & IMG_OPAQUE) texel.a = 1.0;
        [branch] if (input.rounding.x < 0.0 && (u_flags & IMG_MASK) == 0) return texel * input.color.a;
        float cov = ImageCoverage(input) * input.color.a;
        [branch] if (u_flags & IMG_MASK) {
            const float mask_value = s_mask.SampleLevel(s_mask_sampler, ClipMaskUV(input.maskuv), 0.0).r;
            cov *= mask_value;
        }
        return texel * cov;
    }

    // Texture footprint, used to pick cubic (magnification) vs trilinear (minification).
    float footprint = 0.0;
    if (u_flags & IMG_CUBIC) {
        float2 tdx = ddx(input.texuv) * u_texSize.xy;
        float2 tdy = ddy(input.texuv) * u_texSize.xy;
        footprint = max(dot(tdx, tdx), dot(tdy, tdy));
    }

    float2 uv = input.texuv;
    float inside = 1.0;
    float4 cr = input.clamp_rect;
    if (u_flags & IMG_DECAL_X) uv.x = tileCoord(uv.x, cr.x, cr.z, TILE_DECAL, 0.5 * u_texSize.z, inside);
    if (u_flags & IMG_DECAL_Y) uv.y = tileCoord(uv.y, cr.y, cr.w, TILE_DECAL, 0.5 * u_texSize.w, inside);

    float4 tex;
    if (u_flags & IMG_BSPLINE) {
        // The taps already fold in the decal fade; IMG_BSPLINE never comes with GRAY / OPAQUE.
        tex = sampleBSpline(input.texuv, cr);
        inside = 1.0;
    } else if ((u_flags & IMG_CUBIC) && footprint <= 1.0001) {
        tex = sampleCubic(uv, cr);
    } else {
        if (u_flags & IMG_MIPMAP) {
            tex = sampleReduced(uv, cr);
        } else {
            float2 suv = (u_flags & IMG_CLAMP) ? clamp(uv, cr.xy, cr.zw) : uv;
            tex = s_texture.SampleLevel(s_texture_sampler, suv, 0.0);
        }
    }
    tex *= inside;

    float mask_value = 1.0;
    if (u_flags & IMG_MASK) {
        mask_value = s_mask.SampleLevel(s_mask_sampler, ClipMaskUV(input.maskuv), 0.0).r;
    }

    float4 color;
    if (u_flags & IMG_ALPHA_ONLY) {
        color = float4(input.color.rgb * input.color.a, input.color.a) * tex.r;
    } else {
        if (u_flags & IMG_GRAY) tex = float4(tex.rrr, 1.0) * (inside);
        if (u_flags & IMG_OPAQUE) tex.a = inside;

        if (u_flags & IMG_XFORM) {
            float4 u = unpremul(tex);
            float3 lin = toLinear(u.rgb, u_srcTf0, u_srcTf1);
            lin = float3(dot(u_gamut[0].xyz, lin), dot(u_gamut[1].xyz, lin), dot(u_gamut[2].xyz, lin));
            // w of the other two rows: the picture's headroom and the one it is fitted into.
            lin = toneMapHeadroom(lin, u_gamut[1].w, u_gamut[2].w) * u_gamut[0].w;
            u.rgb = fromLinear(lin, u_dstTf0, u_dstTf1);
            tex = premul(u);
        }
        color = tex * input.color.a;
    }

    if (any(u_cfTypes != int4(CF_NONE, CF_NONE, CF_NONE, CF_NONE))) {
        [loop] for (int s = 0; s < CF_MAX_STAGES; s++) {
            int type = u_cfTypes[s];
            if (type != CF_NONE) {
                color = applyColorFilterStage(type, color, u_cf[s * 5 + 0], u_cf[s * 5 + 1], u_cf[s * 5 + 2], u_cf[s * 5 + 3], u_cf[s * 5 + 4]);
            }
        }
    }

    float coverage = ImageCoverage(input) * mask_value;

    if (u_flags & IMG_MASK_COVERAGE) {
        // The texture holds source * coverage and the mask the coverage itself.
        color = mask_value > 1e-4 ? color / mask_value : float4(0.0, 0.0, 0.0, 0.0);
    }

    if (u_flags & IMG_DST_READ) {
        float4 dst = s_dst.SampleLevel(s_dst_sampler, input.devicepos * u_dstXform.xy + u_dstXform.zw, 0.0);
        float4 blended = blendPremul(u_blendMode, color, dst);
        return OrderedDither8x8(lerp(dst, blended, coverage), input.position.xy, u_ditherScale);
    }
    return OrderedDither8x8(color * coverage, input.position.xy, u_ditherScale);
}

