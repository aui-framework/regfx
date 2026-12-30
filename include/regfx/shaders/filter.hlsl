// The fragment stage of an application filter (regfx::ImageFilter::Runtime).
//
// Compile it with rgshader, with the include directory of regfx (the one that holds regfx/), into
// NAME.rgsh for the backends the application runs on, and load it with
// Context::createFilterProgram. A filter that takes parameters declares them as a struct and
// names it before including this file:
//
//     struct Params {
//         float4 color;
//         float amount;
//     };
//     #define REGFX_FILTER_PARAMS Params
//     #include <regfx/shaders/filter.hlsl>
//
//     float4 main(FilterInput input) : SV_Target0 {
//         const float4 c = sampleInput0(input.device);
//         return lerp(c, u_params.color * c.a, u_params.amount);
//     }
//
// The C++ side of the struct is RuntimeFilter::uniforms; it is laid out as an HLSL constant
// buffer (keep to float4, int4 and arrays of them to have it match a C++ struct of floats).
//
// Colours are premultiplied, in the working space of the canvas (linear when isLinearSpace()),
// on the way in and on the way out. Positions are device pixels; a pixel's own position is the
// centre of it. Inputs not given to the filter read as transparent.

#ifndef REGFX_SHADERS_FILTER_HLSL
#define REGFX_SHADERS_FILTER_HLSL

#define REGFX_FILTER_INPUTS 4

[[vk::binding(1, 0)]] cbuffer FragmentUBO : register(b0) {
    float4 u_localFromDevice0; // local.x = dot(xy, device) + z
    float4 u_localFromDevice1; // local.y = dot(xy, device) + z
    float4 u_filterInfo;       // xy: device pixels per local unit along each local axis,
                               // z: 1 in a linear working space, w: number of inputs
    float4 u_inputUv[REGFX_FILTER_INPUTS];    // uv = device * xy + zw
    float4 u_inputRect[REGFX_FILTER_INPUTS];  // what there is of the input, in uv: lo.xy, hi.zw
    float4 u_inputTexel[REGFX_FILTER_INPUTS]; // 1/w, 1/h, edge (0 transparent, 1 clamp), 1 if given
#ifdef REGFX_FILTER_PARAMS
    REGFX_FILTER_PARAMS u_params;
#endif
};

[[vk::binding(2, 0), vk::combinedImageSampler]] Texture2D<float4> s_input0 : register(t0);
[[vk::binding(2, 0), vk::combinedImageSampler]] SamplerState s_input0_sampler : register(s0);
[[vk::binding(3, 0), vk::combinedImageSampler]] Texture2D<float4> s_input1 : register(t1);
[[vk::binding(3, 0), vk::combinedImageSampler]] SamplerState s_input1_sampler : register(s1);
[[vk::binding(4, 0), vk::combinedImageSampler]] Texture2D<float4> s_input2 : register(t2);
[[vk::binding(4, 0), vk::combinedImageSampler]] SamplerState s_input2_sampler : register(s2);
[[vk::binding(5, 0), vk::combinedImageSampler]] Texture2D<float4> s_input3 : register(t3);
[[vk::binding(5, 0), vk::combinedImageSampler]] SamplerState s_input3_sampler : register(s3);

struct FilterInput {
    float4 position : SV_Position;
    float2 device : TEXCOORD0; // device position of the pixel
};

/// The position in the filter's local coordinates (those its parameters are given in).
float2 localPosition(float2 device) {
    return float2(dot(u_localFromDevice0.xy, device) + u_localFromDevice0.z,
                  dot(u_localFromDevice1.xy, device) + u_localFromDevice1.z);
}

/// Device pixels per local unit along the local x and y axes.
float2 deviceScale() {
    return u_filterInfo.xy;
}

bool isLinearSpace() {
    return u_filterInfo.z != 0.0;
}

/// Where input `i` is sampled for a device position.
float2 inputUv(int i, float2 device) {
    return device * u_inputUv[i].xy + u_inputUv[i].zw;
}

/// Size of one texel of input `i`, in its uv.
float2 inputTexel(int i) {
    return u_inputTexel[i].xy;
}

float4 regfxSampleInput(Texture2D<float4> t, SamplerState s, int i, float2 device) {
    const float4 texel = u_inputTexel[i];
    if (texel.w == 0.0) return float4(0.0, 0.0, 0.0, 0.0);
    const float4 rect = u_inputRect[i];
    const float2 half_texel = 0.5 * texel.xy;
    float2 uv = inputUv(i, device);
    float inside = 1.0;
    if (texel.z == 0.0) {
        // Transparent outside, faded over half a texel so that the edge stays anti-aliased.
        const float2 edge = min(uv - rect.xy, rect.zw - uv) / max(texel.xy, 1e-8) + 0.5;
        inside = saturate(edge.x) * saturate(edge.y);
    }
    // Bilinear footprints stay inside: texels past the rect belong to something else.
    uv = clamp(uv, rect.xy + half_texel, max(rect.zw - half_texel, rect.xy + half_texel));
    return inside * t.SampleLevel(s, uv, 0.0);
}

/// Texel `texel` of input `N` as it is stored: no filtering, no edge, no device mapping. For the
/// data images of RuntimeFilter::textures (and any input, in its own texels).
float4 loadInput1(int2 texel) { return s_input1.Load(int3(texel, 0)); }
float4 loadInput2(int2 texel) { return s_input2.Load(int3(texel, 0)); }
float4 loadInput3(int2 texel) { return s_input3.Load(int3(texel, 0)); }

/// Size in texels of input `i`.
int2 inputSize(int i) {
    return int2(round(1.0 / max(u_inputTexel[i].xy, 1e-8)));
}

/// Input `N` at a device position, filtered bilinearly.
float4 sampleInput0(float2 device) { return regfxSampleInput(s_input0, s_input0_sampler, 0, device); }
float4 sampleInput1(float2 device) { return regfxSampleInput(s_input1, s_input1_sampler, 1, device); }
float4 sampleInput2(float2 device) { return regfxSampleInput(s_input2, s_input2_sampler, 2, device); }
float4 sampleInput3(float2 device) { return regfxSampleInput(s_input3, s_input3_sampler, 3, device); }

#endif
