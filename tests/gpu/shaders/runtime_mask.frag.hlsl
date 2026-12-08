// Two inputs, no parameters: the first one where the second one is.
#include <regfx/shaders/filter.hlsl>

float4 main(FilterInput input) : SV_Target0 {
    return sampleInput0(input.device) * sampleInput1(input.device).a;
}
