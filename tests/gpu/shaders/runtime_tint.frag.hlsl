// Pointwise: the input towards `color` (premultiplied by the input's alpha) by `amount.x`.
struct Params {
    float4 color;
    float4 amount;
};
#define REGFX_FILTER_PARAMS Params
#include <regfx/shaders/filter.hlsl>

float4 main(FilterInput input) : SV_Target0 {
    const float4 c = sampleInput0(input.device);
    return lerp(c, u_params.color * c.a, u_params.amount.x);
}
