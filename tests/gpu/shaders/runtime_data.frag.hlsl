// Reads a data image by texel (RuntimeFilter::textures): column k of the 4×1 image under each
// 16-pixel column, red scaled by `scale.x` (the image holds values past 1), green from its size.
struct Params {
    float4 scale;
};
#define REGFX_FILTER_PARAMS Params
#include <regfx/shaders/filter.hlsl>

float4 main(FilterInput input) : SV_Target0 {
    const float4 c = sampleInput0(input.device);
    const int2 size = inputSize(1);
    const float4 v = loadInput1(int2(min((int)(input.device.x / 16.0), size.x - 1), 0));
    return float4(v.r * u_params.scale.x, (float)size.x / 8.0, v.b, 1.0) * c.a;
}
