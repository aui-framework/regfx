// Reads the input `offset` local units away: the picture moves by it.
struct Params {
    float4 offset;
};
#define REGFX_FILTER_PARAMS Params
#include <regfx/shaders/filter.hlsl>

float4 main(FilterInput input) : SV_Target0 {
    return sampleInput0(input.device - u_params.offset.xy * deviceScale());
}
