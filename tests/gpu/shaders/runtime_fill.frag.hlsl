// A generator: `color` wherever it runs, whatever the input.
struct Params {
    float4 color;
};
#define REGFX_FILTER_PARAMS Params
#include <regfx/shaders/filter.hlsl>

float4 main(FilterInput input) : SV_Target0 {
    return u_params.color;
}
