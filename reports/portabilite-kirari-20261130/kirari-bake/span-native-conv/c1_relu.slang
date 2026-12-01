// Port de span_native::vertical::convolution<64, false, true>.
// Un groupe traite un pixel en largeur et une paire de lignes.
#ifndef CPU_REPLAY
#define CPU_REPLAY 0
#endif
static const uint Channels = 64;
[[vk::binding(0, 0)]] StructuredBuffer<half> stem;
[[vk::binding(1, 0)]] RWStructuredBuffer<half> output;
[[vk::binding(2, 0)]] StructuredBuffer<uint> packed_weights;
[[vk::binding(3, 0)]] StructuredBuffer<float> bias;
[[vk::binding(4, 0)]] StructuredBuffer<uint> mask;

struct Params {
    uint width;
    uint height;
    uint row_begin;
    uint row_end;
    uint use_mask;
};
[[vk::push_constant]] ConstantBuffer<Params> params;

#include "vertical_math.slang"

void store(uint index, float inverse, uint co) {
    // CUDA fait d'abord to_half2(inverse), puis biais FP32 et ReLU, puis un second to_half2.
    float conv = half_rte(isnan(inverse) ? 65504.0 : clamp(inverse, -65504.0, 65504.0));
    float biased = conv + bias[co];
    float result = isnan(biased) ? 0.0 : clamp(biased, 0.0, 65504.0);
    __target_switch {
    case spirv:
        let destination = &output[index];
        spirv_asm {
            %narrow : $$half = OpFConvert $result;
            OpDecorate %narrow FPRoundingMode 0;
            OpStore $destination %narrow;
        };
        break;
    default:
        output[index] = half(result);
        break;
    }
}

void write_pair(uint x, uint y, uint end, uint co) {
    float a = sum_point(0, co), b = sum_point(1, co), c = sum_point(2, co), d = sum_point(3, co);
    precise float even = (a + b) + c;
    precise float odd = (b - c) - d;
    if (y >= params.row_begin) store(at(x, y, co), even, co);
    if (y + 1 < end) store(at(x, y + 1, co), odd, co);
}

#if CPU_REPLAY
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 group : SV_GroupID) {
    uint x, y, end;
    if (!active(group, x, y, end)) return;
    for (uint ci = 0; ci < Channels; ++ci) transform(x, y, ci);
    for (uint co = 0; co < Channels; ++co) write_pair(x, y, end, co);
}
#else
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint ch : SV_GroupIndex) {
    uint x, y, end;
    if (!active(group, x, y, end)) return;
    transform(x, y, ch);
    GroupMemoryBarrierWithGroupSync();
    write_pair(x, y, end, ch);
}
#endif
