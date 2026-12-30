#ifndef COLOR_HLSL_
#define COLOR_HLSL_

#include <transfer.hlsl>

// ---------------------------------------------------------------------------------------------
// Transfer functions. Packed as tf0 = (g, a, b, c), tf1 = (d, e, f, kind).
//   kind 0: parametric (ICC / skcms 7-parameter curve, sign-symmetric for extended range)
//   kind 1: PQ  (e = sdr_white_nits / 10000: linear 1.0 == SDR white)
//   kind 2: HLG (e = normalization so that 75% signal == SDR white)
// ---------------------------------------------------------------------------------------------

#define TF_PARAMETRIC 0
#define TF_PQ 1
#define TF_HLG 2

float3 tfParametricToLinear(float3 x, float4 tf0, float4 tf1) {
    float3 s = sign(x);
    float3 ax = abs(x);
    float3 lo = tf0.w * ax + tf1.z;
    float3 hi = pow(max(tf0.y * ax + tf0.z, 0.0), tf0.x) + tf1.y;
    return s * lerp(hi, lo, float3(ax < tf1.x));
}

float3 tfParametricFromLinear(float3 x, float4 tf0, float4 tf1) {
    float3 s = sign(x);
    float3 ax = abs(x);
    float threshold = tf0.w * tf1.x + tf1.z;
    float3 lo = (ax - tf1.z) / max(tf0.w, 1e-12);
    float3 hi = (pow(max(ax - tf1.y, 0.0), 1.0 / tf0.x) - tf0.z) / tf0.y;
    return s * lerp(hi, lo, float3(ax < threshold));
}

float3 toLinear(float3 x, float4 tf0, float4 tf1) {
    int kind = int(tf1.w);
    if (kind == TF_PQ) return pqEotf(x) / tf1.y;
    if (kind == TF_HLG) return hlgInvOetf(x) * tf1.y;
    return tfParametricToLinear(x, tf0, tf1);
}

float3 fromLinear(float3 x, float4 tf0, float4 tf1) {
    int kind = int(tf1.w);
    if (kind == TF_PQ) return pqInvEotf(x * tf1.y);
    if (kind == TF_HLG) return hlgOetf(x / tf1.y);
    return tfParametricFromLinear(x, tf0, tf1);
}

// Fits linear light (1.0 = SDR white) into `target` multiples of SDR white, from content that
// reaches `content` of them (0: not known). regfx::ToneMapHeadroom is the same on the CPU, and
// the reference for it: identity up to a knee at 80% of the target, then the brightest channel
// along x / (1 + x * (1/out - 1/in)), all three channels scaled alike.
float3 toneMapHeadroom(float3 c, float content, float target) {
    if (!(target > 0.0) || (content > 0.0 && content <= target)) return c;
    float m = max(max(c.r, c.g), c.b);
    float knee = 0.8 * target;
    if (!(m > knee)) return c;
    float range_out = target - knee;
    float inv_in = content > 0.0 ? 1.0 / (content - knee) : 0.0;
    float x = m - knee;
    float mapped = knee + x / (1.0 + x * (1.0 / range_out - inv_in));
    return c * (mapped / m);
}

float4 unpremul(float4 c) {
    return c.a > 0.0 ? float4(c.rgb / c.a, c.a) : float4(0.0, 0.0, 0.0, 0.0);
}

float4 premul(float4 c) {
    return float4(c.rgb * c.a, c.a);
}

// ---------------------------------------------------------------------------------------------
// Blend modes, numbered like regfx::BlendMode. Premultiplied in and out.
// ---------------------------------------------------------------------------------------------

#define BLEND_CLEAR 0
#define BLEND_SRC 1
#define BLEND_DST 2
#define BLEND_SRC_OVER 3
#define BLEND_DST_OVER 4
#define BLEND_SRC_IN 5
#define BLEND_DST_IN 6
#define BLEND_SRC_OUT 7
#define BLEND_DST_OUT 8
#define BLEND_SRC_ATOP 9
#define BLEND_DST_ATOP 10
#define BLEND_XOR 11
#define BLEND_PLUS 12
#define BLEND_MODULATE 13
#define BLEND_SCREEN 14
#define BLEND_OVERLAY 15
#define BLEND_DARKEN 16
#define BLEND_LIGHTEN 17
#define BLEND_COLOR_DODGE 18
#define BLEND_COLOR_BURN 19
#define BLEND_HARD_LIGHT 20
#define BLEND_SOFT_LIGHT 21
#define BLEND_DIFFERENCE 22
#define BLEND_EXCLUSION 23
#define BLEND_MULTIPLY 24
#define BLEND_HUE 25
#define BLEND_SATURATION 26
#define BLEND_COLOR 27
#define BLEND_LUMINOSITY 28

// Separable blend functions B(Cs, Cd) on unpremultiplied colors.
float3 blendColorDodge(float3 cs, float3 cd) {
    float3 r = min(1.0, cd / max(1.0 - cs, 1e-6));
    r = lerp(r, float3(1.0, 1.0, 1.0), float3(cs >= 1.0));
    return lerp(r, float3(0.0, 0.0, 0.0), float3(cd <= 0.0));
}

float3 blendColorBurn(float3 cs, float3 cd) {
    float3 r = 1.0 - min(1.0, (1.0 - cd) / max(cs, 1e-6));
    r = lerp(r, float3(0.0, 0.0, 0.0), float3(cs <= 0.0));
    return lerp(r, float3(1.0, 1.0, 1.0), float3(cd >= 1.0));
}

float3 blendSoftLight(float3 cs, float3 cd) {
    float3 d = lerp(sqrt(cd), ((16.0 * cd - 12.0) * cd + 4.0) * cd, float3(cd <= 0.25));
    float3 lo = cd - (1.0 - 2.0 * cs) * cd * (1.0 - cd);
    float3 hi = cd + (2.0 * cs - 1.0) * (d - cd);
    return lerp(hi, lo, float3(cs <= 0.5));
}

float blendLum(float3 c) {
    return dot(c, float3(0.3, 0.59, 0.11));
}

float3 blendClipColor(float3 c) {
    float l = blendLum(c);
    float n = min(min(c.r, c.g), c.b);
    float x = max(max(c.r, c.g), c.b);
    if (n < 0.0) c = l + (c - l) * l / max(l - n, 1e-6);
    if (x > 1.0) c = l + (c - l) * (1.0 - l) / max(x - l, 1e-6);
    return c;
}

float3 blendSetLum(float3 c, float l) {
    return blendClipColor(c + (l - blendLum(c)));
}

float blendSat(float3 c) {
    return max(max(c.r, c.g), c.b) - min(min(c.r, c.g), c.b);
}

float3 blendSetSat(float3 c, float s) {
    float mx = max(max(c.r, c.g), c.b);
    float mn = min(min(c.r, c.g), c.b);
    float range = mx - mn;
    if (range <= 1e-6) return float3(0.0, 0.0, 0.0);
    return (c - mn) * s / range;
}

float3 blendFunc(int mode, float3 cs, float3 cd) {
    switch (mode) {
        case BLEND_SCREEN: return cs + cd - cs * cd;
        case BLEND_OVERLAY: return lerp(2.0 * cs * cd, 1.0 - 2.0 * (1.0 - cs) * (1.0 - cd), float3(cd > 0.5));
        case BLEND_DARKEN: return min(cs, cd);
        case BLEND_LIGHTEN: return max(cs, cd);
        case BLEND_COLOR_DODGE: return blendColorDodge(cs, cd);
        case BLEND_COLOR_BURN: return blendColorBurn(cs, cd);
        case BLEND_HARD_LIGHT: return lerp(2.0 * cs * cd, 1.0 - 2.0 * (1.0 - cs) * (1.0 - cd), float3(cs > 0.5));
        case BLEND_SOFT_LIGHT: return blendSoftLight(cs, cd);
        case BLEND_DIFFERENCE: return abs(cs - cd);
        case BLEND_EXCLUSION: return cs + cd - 2.0 * cs * cd;
        case BLEND_MULTIPLY: return cs * cd;
        case BLEND_HUE: return blendSetLum(blendSetSat(cs, blendSat(cd)), blendLum(cd));
        case BLEND_SATURATION: return blendSetLum(blendSetSat(cd, blendSat(cs)), blendLum(cd));
        case BLEND_COLOR: return blendSetLum(cs, blendLum(cd));
        case BLEND_LUMINOSITY: return blendSetLum(cd, blendLum(cs));
        default: return cs;
    }
}

float4 blendPremul(int mode, float4 s, float4 d) {
    switch (mode) {
        case BLEND_CLEAR: return float4(0.0, 0.0, 0.0, 0.0);
        case BLEND_SRC: return s;
        case BLEND_DST: return d;
        case BLEND_SRC_OVER: return s + d * (1.0 - s.a);
        case BLEND_DST_OVER: return d + s * (1.0 - d.a);
        case BLEND_SRC_IN: return s * d.a;
        case BLEND_DST_IN: return d * s.a;
        case BLEND_SRC_OUT: return s * (1.0 - d.a);
        case BLEND_DST_OUT: return d * (1.0 - s.a);
        case BLEND_SRC_ATOP: return s * d.a + d * (1.0 - s.a);
        case BLEND_DST_ATOP: return d * s.a + s * (1.0 - d.a);
        case BLEND_XOR: return s * (1.0 - d.a) + d * (1.0 - s.a);
        case BLEND_PLUS: return min(s + d, 1.0);
        case BLEND_MODULATE: return s * d;
        default: {
            float3 cs = s.a > 0.0 ? s.rgb / s.a : float3(0.0, 0.0, 0.0);
            float3 cd = d.a > 0.0 ? d.rgb / d.a : float3(0.0, 0.0, 0.0);
            float3 b = blendFunc(mode, saturate(cs), saturate(cd));
            float3 rgb = (1.0 - d.a) * s.rgb + (1.0 - s.a) * d.rgb + s.a * d.a * b;
            return float4(rgb, s.a + d.a - s.a * d.a);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Dual-source blending. The Porter-Duff modes marked coverage-unsafe (regfx's
// isCoverageUnsafeBlendMode) change pixels the shape does not cover when they are run as plain
// fixed-function blending, because the source alpha carries the shape coverage. With a second
// fragment output the hardware can compute
//     out = coverage * blend(S, D) + (1 - coverage) * D
// in one pass: output 0 is the premultiplied source weighted by coverage, output 1 is the
// factor below, and the pipeline reads it through the SRC1 blend factors (see
// fx::dualSourceColorDesc).
//
//   mode                       src factor          dst factor        output 1
//   Clear                      ZERO                1 - SRC1          coverage
//   Src                        ONE                 1 - SRC1          coverage
//   SrcIn                      DST_ALPHA           1 - SRC1          coverage
//   SrcOut                     1 - DST_ALPHA       1 - SRC1          coverage
//   DstIn                      ZERO                SRC1              coverage * Sa + 1 - cov
//   DstATop                    1 - DST_ALPHA       SRC1              coverage * Sa + 1 - cov
//   Modulate                   ZERO                SRC1              coverage * S + 1 - cov
// ---------------------------------------------------------------------------------------------

// `src_premul` is the premultiplied source color without coverage applied.
float4 dualSourceFactor(int mode, float4 src_premul, float coverage) {
    if (mode == BLEND_DST_IN || mode == BLEND_DST_ATOP) {
        return coverage * src_premul.a + (1.0 - coverage);
    }
    if (mode == BLEND_MODULATE) {
        return coverage * src_premul + (1.0 - coverage);
    }
    // Clear, Src, SrcIn, SrcOut: the destination only needs to survive outside the shape.
    return coverage;
}

// ---------------------------------------------------------------------------------------------
// Color filter stages (see ColorFilterPrivate::toGpu). Each stage is 5 float4:
//   type in u_cfTypes, matrix = 4 rows (rgba coefficients) + translation.
// Matrix stages act on unpremultiplied color; blend stages on premultiplied.
// ---------------------------------------------------------------------------------------------

#define CF_NONE 0
#define CF_MATRIX 1
#define CF_BLEND 2
#define CF_TO_LINEAR 3
#define CF_TO_SRGB 4
#define CF_MAX_STAGES 4

float4 applyColorFilterStage(int type, float4 c, float4 d0, float4 d1, float4 d2, float4 d3, float4 d4) {
    // c is premultiplied in and out.
    if (type == CF_MATRIX) {
        float4 u = unpremul(c);
        float4 r = float4(dot(d0, u), dot(d1, u), dot(d2, u), dot(d3, u)) + d4;
        r = saturate(r);
        return premul(r);
    }
    if (type == CF_BLEND) {
        return blendPremul(int(d1.x), d0, c);
    }
    if (type == CF_TO_LINEAR) {
        float4 u = unpremul(c);
        return premul(float4(srgbToLinear(u.rgb), u.a));
    }
    if (type == CF_TO_SRGB) {
        float4 u = unpremul(c);
        return premul(float4(linearToSrgb(u.rgb), u.a));
    }
    return c;
}

// ---------------------------------------------------------------------------------------------
// Tiling of a sub-rectangle `rect` (uv min.xy, max.zw). Returns the tiled uv; `inside` is 0 for
// decal texels outside the rect.
// ---------------------------------------------------------------------------------------------

#define TILE_CLAMP 0
#define TILE_REPEAT 1
#define TILE_MIRROR 2
#define TILE_DECAL 3

float tileCoord(float x, float lo, float hi, int mode, float half_texel, inout float inside) {
    float size = hi - lo;
    if (mode == TILE_REPEAT) {
        x = lo + (x - lo) - floor((x - lo) / size) * size;
    } else if (mode == TILE_MIRROR) {
        float t = (x - lo) / size;
        float m = t - 2.0 * floor(t * 0.5);
        x = lo + (m > 1.0 ? 2.0 - m : m) * size;
    }
    if (mode == TILE_DECAL) {
        // Fade over half a texel so the edge stays anti-aliased.
        float edge = min(x - lo, hi - x) / max(half_texel * 2.0, 1e-8) + 0.5;
        inside *= saturate(edge);
    }
    // Keep bilinear footprints inside the rect: texels past it belong to something else (or
    // to the transparent border of a pooled texture).
    return clamp(x, lo + half_texel, hi - half_texel);
}

#endif
