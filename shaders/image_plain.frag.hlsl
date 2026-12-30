// The plain picture: one sample, whole pixels only -- a layer or a plane put back, a photo at
// its own size. Everything else an image draw can be is image.frag.hlsl.
//
// A program of its own rather than a branch there: a mobile GPU gives a shader registers for the
// worst of its paths, and fewer pixels run at once the more it takes, whichever path they take.
// With the resampling filters in the program, putting one screen of pixels back took an
// Adreno 650 several milliseconds.

#define IMG_CLAMP 16
#define IMG_OPAQUE 512

// The head of the FragmentUBO of image.frag.hlsl.
[[vk::binding(1, 0)]] cbuffer FragmentUBO : register(b0) {
    int u_flags;
    int u_blendMode;
    float u_lodBias;
    float u_ditherScale;
};

[[vk::binding(2, 0), vk::combinedImageSampler]] Texture2D<float4> s_texture : register(t0);
[[vk::binding(2, 0), vk::combinedImageSampler]] SamplerState s_texture_sampler : register(s0);

// What image.vert.hlsl writes, in its order.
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
    nointerpolation float4 pixel_steps : TEXCOORD8;
};

float4 main(PSInput input) : SV_Target0 {
    float2 uv = (u_flags & IMG_CLAMP) ? clamp(input.texuv, input.clamp_rect.xy, input.clamp_rect.zw) : input.texuv;
    float4 texel = s_texture.SampleLevel(s_texture_sampler, uv, 0.0);
    if (u_flags & IMG_OPAQUE) texel.a = 1.0;
    return texel * input.color.a;
}
