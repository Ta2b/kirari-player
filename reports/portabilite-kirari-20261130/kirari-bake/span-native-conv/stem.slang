// Port de span_native::conv_kernel<16,64,9,1,kImage,kPlain,false,kF16>.
// Le dégroupage 2×2 reste dans le chargement des prises du stem.
[[vk::binding(0, 0)]] StructuredBuffer<half> rgb;
#ifndef CPU_REPLAY
#define CPU_REPLAY 0
#endif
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

#include "packed_half.slang"

float sample_unshuffle(int x, int y, uint ci) {
    if (x < 0 || y < 0 || x >= int(params.width) || y >= int(params.height) || ci >= 12)
        return 0.0;
    uint pitch = 2 * params.width;
    uint plane = 2 * params.height * pitch;
    uint row = uint(2 * y) + ((ci >> 1) & 1);
    uint col = uint(2 * x) + (ci & 1);
    return float(rgb[(ci / 4) * plane + row * pitch + col]);
}

void stem(uint x, uint y, uint co) {
    precise float acc = 0.0;
    for (uint tap = 0; tap < 9; ++tap) {
        int col = int(x) + int(tap % 3) - 1;
        int row = int(y) + int(tap / 3) - 1;
        precise float next = acc;
        for (uint ci = 0; ci < 16; ++ci)
            next += sample_unshuffle(col, row, ci) * weight(tap, co, ci);
        acc = half_rte(next);
    }
    float finite_sum = isnan(acc) ? 0.0 : clamp(acc, -65504.0, 65504.0);
    float biased = finite_sum + bias[co];
    float result = isnan(biased) ? 65504.0 : clamp(biased, -65504.0, 65504.0);
    uint at = (y * params.width + x) * 64 + co;
    __target_switch {
    case spirv:
        let destination = &output[at];
        spirv_asm {
            %narrow : $$half = OpFConvert $result;
            OpDecorate %narrow FPRoundingMode 0;
            OpStore $destination %narrow;
        };
        break;
    default:
        output[at] = half(result);
        break;
    }
}

bool active(uint3 group, out uint y) {
    y = params.row_begin + group.y;
    if (group.z != 0 || group.x >= params.width || y >= params.row_end) return false;
    if (params.use_mask != 0) {
        uint tile = (group.y / 8) * ((params.width + 31) / 32) + group.x / 32;
        return ((mask[tile / 32] >> (tile % 32)) & 1) != 0;
    }
    return true;
}

#if CPU_REPLAY
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 group : SV_GroupID) {
    uint y;
    if (!active(group, y)) return;
    for (uint co = 0; co < 64; ++co) stem(group.x, y, co);
}
#else
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint co : SV_GroupIndex) {
    uint y;
    if (active(group, y)) stem(group.x, y, co);
}
#endif
