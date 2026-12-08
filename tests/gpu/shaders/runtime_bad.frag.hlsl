// A constant buffer of its own beside the one of the header: createFilterProgram refuses it.
#include <regfx/shaders/filter.hlsl>

[[vk::binding(7, 0)]] cbuffer Other : register(b1) {
    float4 u_other;
};

float4 main(FilterInput input) : SV_Target0 {
    return sampleInput0(input.device) * u_other;
}
