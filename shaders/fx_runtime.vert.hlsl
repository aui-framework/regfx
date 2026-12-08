// The quad of a filter pass whose fragment stage is the application's (ImageFilter::Runtime,
// include/regfx/shaders/filter.hlsl). It hands the fragment stage the device position of the
// pixel; clip space, and the bottom-up rows of OpenGL offscreen targets, stay here.
//   device = a_pos.x * u_axes.xy + a_pos.y * u_axes.zw + u_origin.xy
//   clip   = device * u_clip.xy + u_clip.zw
struct VSInput {
    float2 a_pos : TEXCOORD0;
};

[[vk::binding(0, 0)]] cbuffer VertexUBO : register(b0) {
    float4 u_clip;
    float4 u_axes;
    float4 u_origin;
};

struct VSOutput {
    float4 position : SV_Position;
    float2 device : TEXCOORD0;
};

VSOutput main(VSInput input) {
    VSOutput output;
    const float2 device = input.a_pos.x * u_axes.xy + input.a_pos.y * u_axes.zw + u_origin.xy;
    output.position = float4(device * u_clip.xy + u_clip.zw, 0.0, 1.0);
    output.device = device;
    return output;
}
