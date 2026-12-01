// Référence scalaire du noeud CUDA span_native::vertical::gate_cat<64>.
// Une paire verticale de pixels par groupe, un canal de sortie par fil.
static const uint Channels = 64;
#ifndef CPU_REPLAY
#define CPU_REPLAY 0
#endif

static const uint C3Size = 3 * 4 * Channels * Channels;
static const uint GateSize = Channels * Channels;

[[vk::binding(0, 0)]] StructuredBuffer<half> c2;
[[vk::binding(1, 0)]] StructuredBuffer<half> skip;
[[vk::binding(2, 0)]] RWStructuredBuffer<half> stem_and_output;
[[vk::binding(3, 0)]] StructuredBuffer<half> first_gate;
[[vk::binding(4, 0)]] StructuredBuffer<half> last_relu;
[[vk::binding(5, 0)]] StructuredBuffer<half> weights;
[[vk::binding(6, 0)]] StructuredBuffer<float> bias;
[[vk::binding(7, 0)]] StructuredBuffer<uint> tile_mask;

struct Params
{
    uint width;
    uint height;
    uint row_begin;
    uint row_end;
    uint use_mask;
};
[[vk::push_constant]] ConstantBuffer<Params> params;

// La porte lira v16 comme opérande de la 1×1 et v32 dans le résidu.
#if CPU_REPLAY
static float gate_input16[2][Channels];
static float gate16[2][Channels];
#else
groupshared float gate_input16[2][Channels];
groupshared float gate16[2][Channels];
#endif

float half_rte(float value)
{
    // Rendre les bits de la réduction de précision observables en entier.
    // PackHalf2x16 suivi de UnpackHalf2x16 perdait l'arrondi K16 sur RTX.
    uint bits = asuint(value);
    uint sign = bits & 0x80000000u;
    uint magnitude = bits & 0x7fffffffu;
    if (magnitude >= 0x7f800000u)
        return value;
    if (magnitude >= 0x477ff000u) // 65 520, milieu entre le dernier fini et le débordement
        return asfloat(sign | 0x7f800000u);
    if (magnitude >= 0x38800000u) // FP16 normal : 13 bits de mantisse à retirer
    {
        uint rounded = (magnitude + 0xfffu + ((magnitude >> 13) & 1u)) & ~0x1fffu;
        return asfloat(sign | rounded);
    }
    if (magnitude < 0x33000000u) // sous le demi-plus-petit sous-normal FP16
        return asfloat(sign);
    uint mantissa = (magnitude & 0x7fffffu) | 0x800000u;
    uint shift = 126u - (magnitude >> 23);
    uint units = (mantissa + ((1u << (shift - 1)) - 1u) + ((mantissa >> shift) & 1u)) >> shift;
    return asfloat(sign | asuint(float(units) * 0x1p-24));
}

float fixed_sum(float value)
{
    return isnan(value) ? 0.0 : clamp(value, -65504.0, 65504.0);
}

float fixed_store(float value)
{
    // CUDA to_half2 utilise fminf(v,+max), puis fmaxf(...,-max).
    return isnan(value) ? 65504.0 : clamp(value, -65504.0, 65504.0);
}

uint at(uint x, uint y, uint ch)
{
    return (y * params.width + x) * Channels + ch;
}

float c2_val(int x, int y, uint ch)
{
    if (x < 0 || y < 0 || x >= int(params.width) || y >= int(params.height))
        return 0.0;
    return float(c2[at(uint(x), uint(y), ch)]);
}

// B^T d pour F(2,3) vertical. Chaque transformation est arrondie en FP16.
float transform_x(int x, int first_y, uint ci, uint point)
{
    float a, b;
    if (point == 0)
    {
        a = c2_val(x, first_y - 1, ci);
        b = c2_val(x, first_y + 1, ci);
    }
    else if (point == 1)
    {
        a = c2_val(x, first_y, ci);
        b = c2_val(x, first_y + 1, ci);
    }
    else if (point == 2)
    {
        a = c2_val(x, first_y + 1, ci);
        b = c2_val(x, first_y, ci);
    }
    else
    {
        a = c2_val(x, first_y, ci);
        b = c2_val(x, first_y + 2, ci);
    }
    return half_rte(point == 1 ? a + b : a - b);
}

float c3_point(uint x, uint y, uint ch, uint point)
{
    precise float acc = 0.0;
    for (uint dx = 0; dx < 3; ++dx)
    {
        uint weight_base = (dx * 4 + point) * Channels * Channels + ch;
        for (uint block = 0; block < 4; ++block)
        {
            // Le vrai produit CUDA est un MMA K16 avec accumulateur FP16.
            // Le groupe K16 est ici réduit en FP32 scalaire puis arrondi.
            precise float sum = acc;
            for (uint k = 0; k < 16; ++k)
            {
                uint ci = block * 16 + k;
                sum += transform_x(int(x) + int(dx) - 1, int(y), ci, point) *
                       float(weights[weight_base + ci * Channels]);
            }
            acc = half_rte(sum);
        }
    }
    return fixed_sum(acc);
}

float gate_sum(uint row, uint ch)
{
    precise float acc = 0.0;
    for (uint block = 0; block < 4; ++block)
    {
        precise float sum = acc;
        for (uint k = 0; k < 16; ++k)
        {
            uint ci = block * 16 + k;
            sum += gate_input16[row][ci] * float(weights[C3Size + ci * Channels + ch]);
        }
        acc = half_rte(sum);
    }
    return fixed_sum(acc);
}

float cat_source(uint source, uint row, uint x, uint y, uint ch)
{
    if (source == 1)
        return gate16[row][ch];
    uint index = at(x, y, ch);
    if (source == 0)
        return float(stem_and_output[index]);
    if (source == 2)
        return float(first_gate[index]);
    return float(last_relu[index]);
}

float cat_sum(uint row, uint x, uint y, uint ch)
{
    precise float acc = 0.0;
    for (uint source = 0; source < 4; ++source)
    {
        uint weight_base = C3Size + GateSize + source * GateSize + ch;
        for (uint block = 0; block < 4; ++block)
        {
            precise float sum = acc;
            for (uint k = 0; k < 16; ++k)
            {
                uint ci = block * 16 + k;
                sum += cat_source(source, row, x, y, ci) * float(weights[weight_base + ci * Channels]);
            }
            acc = half_rte(sum);
        }
    }
    return fixed_store(fixed_sum(acc) + bias[2 * Channels + ch]);
}

void store(uint index, float value)
{
    __target_switch
    {
    case spirv:
        let destination = &stem_and_output[index];
        spirv_asm {
            %converted : $$half = OpFConvert $value;
            OpDecorate %converted FPRoundingMode 0;
            OpStore $destination %converted;
        };
        break;
    default:
        stem_and_output[index] = half(value);
        break;
    }
}

float2 prepare_gate(uint x, uint y, uint ch)
{
    float m0 = c3_point(x, y, ch, 0);
    float m1 = c3_point(x, y, ch, 1);
    float m2 = c3_point(x, y, ch, 2);
    float m3 = c3_point(x, y, ch, 3);
    precise float inverse0 = (m0 + m1) + m2;
    precise float inverse1 = (m1 - m2) - m3;
    float2 v32 = float2(
        half_rte(fixed_store(inverse0)) + bias[ch],
        half_rte(fixed_store(inverse1)) + bias[ch]
    );
    gate_input16[0][ch] = half_rte(v32[0]);
    gate_input16[1][ch] = half_rte(v32[1]);
    return v32;
}

void apply_gate(uint x, uint y, uint ch, float2 v32)
{
    [unroll]
    for (uint row = 0; row < 2; ++row)
    {
        float residual = y + row < params.height ? float(skip[at(x, y + row, ch)]) : 0.0;
        precise float gated = (v32[row] + residual) * tanh(gate_sum(row, ch) + bias[Channels + ch]);
        gate16[row][ch] = half_rte(fixed_store(gated));
    }
}

bool active(uint3 group, out uint x, out uint y, out uint end)
{
    x = group.x;
    y = (params.row_begin & ~1u) + group.y * 2;
    end = params.row_end == 0 ? params.height : min(params.row_end, params.height);
    if (group.z != 0 || x >= params.width || y >= end)
        return false;
    if (params.use_mask != 0)
    {
        uint tile = (y / 8) * ((params.width + 31) / 32) + x / 32;
        return ((tile_mask[tile / 32] >> (tile % 32)) & 1) != 0;
    }
    return true;
}

#if CPU_REPLAY
// Même calcul, phases de groupe sérialisées pour le rejeu C++.
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 group : SV_GroupID)
{
    uint x, y, end;
    if (!active(group, x, y, end))
        return;
    float2 v32[Channels], output[Channels];
    for (uint ch = 0; ch < Channels; ++ch)
        v32[ch] = prepare_gate(x, y, ch);
    for (uint ch = 0; ch < Channels; ++ch)
        apply_gate(x, y, ch, v32[ch]);
    bool valid0 = y >= params.row_begin;
    bool valid1 = y + 1 < end;
    for (uint ch = 0; ch < Channels; ++ch)
        output[ch] = float2(valid0 ? cat_sum(0, x, y, ch) : 0.0,
                            valid1 ? cat_sum(1, x, y + 1, ch) : 0.0);
    for (uint ch = 0; ch < Channels; ++ch)
    {
        if (valid0)
            store(at(x, y, ch), output[ch].x);
        if (valid1)
            store(at(x, y + 1, ch), output[ch].y);
    }
}
#else
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint ch : SV_GroupIndex)
{
    uint x, y, end;
    if (!active(group, x, y, end))
        return;
    float2 v32 = prepare_gate(x, y, ch);
    GroupMemoryBarrierWithGroupSync();
    apply_gate(x, y, ch, v32);
    GroupMemoryBarrierWithGroupSync();
    bool valid0 = y >= params.row_begin;
    bool valid1 = y + 1 < end;
    float out0 = valid0 ? cat_sum(0, x, y, ch) : 0.0;
    float out1 = valid1 ? cat_sum(1, x, y + 1, ch) : 0.0;
    // Les 64 fils doivent avoir terminé la lecture de S0 avant son écrasement.
    AllMemoryBarrierWithGroupSync();
    if (valid0)
        store(at(x, y, ch), out0);
    if (valid1)
        store(at(x, y + 1, ch), out1);
}
#endif
