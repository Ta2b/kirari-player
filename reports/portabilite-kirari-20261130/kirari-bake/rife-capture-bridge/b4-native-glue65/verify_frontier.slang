#include "ncnn_frontier_index.slang"
#include "../b4-native-residual/f16_c32.slang"

StructuredBuffer<float> source;
RWStructuredBuffer<float> output;
uniform uint pixels, channels, pack, cstep;

[shader("compute")]
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x < pixels * channels)
        output[id.x] = round_half(source[frontier_index(id.x / channels, id.x % channels, pack, cstep)]);
}
