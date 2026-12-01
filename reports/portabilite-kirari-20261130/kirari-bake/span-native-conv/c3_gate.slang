// Port de span_native::vertical::convolution<64, true, true, true, false>.
// T2, résidu et poids originaux du bloc en cours. Un groupe traite un pixel et deux lignes.
#ifndef CPU_REPLAY
#define CPU_REPLAY 0
#endif
static const uint Channels = 64;
[[vk::binding(0, 0)]] StructuredBuffer<half> stem;  // T2 pour C3.
[[vk::binding(1, 0)]] RWStructuredBuffer<half> output;
[[vk::binding(2, 0)]] StructuredBuffer<uint> packed_weights;
[[vk::binding(3, 0)]] StructuredBuffer<float> bias;
[[vk::binding(4, 0)]] StructuredBuffer<uint> mask;
[[vk::binding(5, 0)]] StructuredBuffer<half> skip;
[[vk::binding(6, 0)]] StructuredBuffer<uint> attention_weights;
[[vk::binding(7, 0)]] StructuredBuffer<float> attention_bias;

struct Params {
    uint width;
    uint height;
    uint row_begin;
    uint row_end;
    uint use_mask;
};
[[vk::push_constant]] ConstantBuffer<Params> params;

#include "vertical_math.slang"

#if CPU_REPLAY
static float gate_input16[2][Channels];
#else
groupshared float gate_input16[2][Channels];
#endif

float finite_store(float value) {
    return isnan(value) ? 65504.0 : clamp(value, -65504.0, 65504.0);
}

float2 prepare_gate(uint co) {
    float a = sum_point(0, co), b = sum_point(1, co), c = sum_point(2, co), d = sum_point(3, co);
    precise float even = (a + b) + c;
    precise float odd = (b - c) - d;
    float2 v32 = float2(half_rte(finite_store(even)) + bias[co],
                       half_rte(finite_store(odd)) + bias[co]);
    gate_input16[0][co] = half_rte(v32.x);
    gate_input16[1][co] = half_rte(v32.y);
    return v32;
}

float gate_weight(uint kc, uint co, uint k) {
    // Poids de la 1×1 du CUDA, un paquet K16 et deux N8 par tuile.
    uint lane = (co & 7u) * 4 + ((k & 7u) >> 1);
    uint word = ((kc * 4 + co / 16) * 32 + lane) * 4;
    word += ((co & 8u) >> 2) + (k >> 3);
    return decode_half((attention_weights[word] >> ((k & 1u) * 16)) & 0xffffu);
}

float gate_sum(uint row, uint co) {
    precise float acc = 0.0;
    for (uint kc = 0; kc < 4; ++kc) {
        precise float work = acc;
        for (uint k = 0; k < 16; ++k)
            work += gate_input16[row][kc * 16 + k] * gate_weight(kc, co, k);
        acc = half_rte(work);
    }
    return isnan(acc) ? 0.0 : clamp(acc, -65504.0, 65504.0);
}

void store(uint x, uint y, uint co, uint row, float v32) {
    uint index = at(x, y, co);
    precise float residual = v32 + float(skip[index]);
    precise float gated = residual * tanh(gate_sum(row, co) + attention_bias[co]);
    float result = finite_store(gated);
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

void write_pair(uint x, uint y, uint end, uint co, float2 v32) {
    if (y >= params.row_begin) store(x, y, co, 0, v32.x);
    if (y + 1 < end) store(x, y + 1, co, 1, v32.y);
}

#if CPU_REPLAY
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 group : SV_GroupID) {
    uint x, y, end;
    if (!active(group, x, y, end)) return;
    for (uint ci = 0; ci < Channels; ++ci) transform(x, y, ci);
    float2 v32[Channels];
    for (uint co = 0; co < Channels; ++co) v32[co] = prepare_gate(co);
    for (uint co = 0; co < Channels; ++co) write_pair(x, y, end, co, v32[co]);
}
#else
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint ch : SV_GroupIndex) {
    uint x, y, end;
    if (!active(group, x, y, end)) return;
    transform(x, y, ch);
    GroupMemoryBarrierWithGroupSync();
    float2 v32 = prepare_gate(ch);
    GroupMemoryBarrierWithGroupSync();
    write_pair(x, y, end, ch, v32);
}
#endif
