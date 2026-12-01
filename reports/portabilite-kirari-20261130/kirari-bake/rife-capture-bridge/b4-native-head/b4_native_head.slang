// Port de finish_conv_kernel<32,2,Acc::kF16>, capture CUDA 2, nœud 75.
// Transposée 4×4, première tuile de 32 canaux, entrelacement et fin mouvement sans matérialiser Y.
#ifndef B4_COOP
#define B4_COOP 0
#endif

[[vk::binding(0, 0)]] StructuredBuffer<half> activation;
[[vk::binding(1, 0)]] StructuredBuffer<uint> packed_cuda_weights;
[[vk::binding(2, 0)]] StructuredBuffer<float> bias;
[[vk::binding(3, 0)]] StructuredBuffer<half> accumulated_flow;
[[vk::binding(4, 0)]] RWStructuredBuffer<half> output_flow;
[[vk::binding(5, 0)]] RWStructuredBuffer<half> output_mask;

[[vk::constant_id(0)]] const uint input_width = 480;
[[vk::constant_id(1)]] const uint input_height = 272;
[[vk::constant_id(2)]] const uint input_pitch = 32;
[[vk::constant_id(3)]] const uint x_pitch = 4;
[[vk::constant_id(4)]] const uint x_cstep = 2088960;
[[vk::constant_id(5)]] const uint flow_cstep = 2088960;

static const uint kTileW = 32;
static const uint kTileH = 8;
static const uint kInputC = 32;
static const uint kOutputTileC = 32;
static const uint kPaddedOutputC = 64;
static const uint kThreads = 128;
static const uint kPhaseTaps = 4;
static const uint kGridKSteps = 2;

float widen_half_bits(uint bits)
{
    uint sign = (bits & 0x8000) << 16;
    uint exponent = (bits >> 10) & 31;
    uint fraction = bits & 0x3ff;
    if (exponent == 31)
        return asfloat(sign | 0x7f800000 | (fraction << 13));
    if (exponent != 0)
        return asfloat(sign | ((exponent + 112) << 23) | (fraction << 13));
    return asfloat(sign | asuint(float(fraction) * 0x1p-24));
}

float widen_half_rne(float value)
{
    uint bits = asuint(value);
    uint sign = bits & 0x80000000;
    uint magnitude = bits & 0x7fffffff;
    if (magnitude > 0x7f800000)
        return asfloat(sign | 0x7fc00000);
    if (magnitude >= 0x477ff000)
        return asfloat(sign | 0x7f800000);
    if (magnitude >= 0x38800000)
        return asfloat(sign | ((magnitude + 0xfff + ((magnitude >> 13) & 1)) & 0x7fffe000));
    if (magnitude <= 0x33000000)
        return asfloat(sign);
    uint shift = 126 - (magnitude >> 23);
    uint fraction = (magnitude & 0x7fffff) | 0x800000;
    uint midpoint = 1u << (shift - 1);
    uint rounded = (fraction + midpoint - 1 + ((fraction >> shift) & 1)) >> shift;
    return asfloat(sign | asuint(float(rounded) * 0x1p-24));
}

// Inverse exact de packed_weights(..., 32) pour la première tuile de chaque phase CUDA.
float weight(uint phase, uint tap, uint slice, uint channel, uint k)
{
    uint lane = (channel % 8) * 4 + (k % 8) / 2;
    uint word_in_lane = ((channel / 8) % 2) * 2 + k / 8;
    uint block = phase * (kPaddedOutputC / kOutputTileC);
    uint step = (block * kPhaseTaps + tap) * kGridKSteps + slice;
    uint word = packed_cuda_weights[((step * 2 + channel / 16) * 32 + lane) * 4 + word_in_lane];
    return widen_half_bits((word >> (16 * (k & 1))) & 0xffff);
}

float read_activation(int2 p, uint channel)
{
    if (p.x < 0 || p.y < 0 || p.x >= int(input_width) || p.y >= int(input_height))
        return 0.0;
    return float(activation[(uint(p.y) * input_width + uint(p.x)) * input_pitch + channel]);
}

float read_accumulated(uint pixel, uint channel)
{
    uint index = x_pitch == 0 ? (24 + channel) * x_cstep + pixel
                 : pixel * x_pitch + (x_pitch == 4 ? channel : 24 + channel);
    return float(accumulated_flow[index]);
}

void store_flow(uint index, float value)
{
    let destination = &output_flow[index];
    spirv_asm {
        %converted : $$half = OpFConvert $value;
        OpDecorate %converted FPRoundingMode 0;
        OpStore $destination %converted;
    };
}

void store_mask(uint pixel, float value)
{
    let destination = &output_mask[pixel];
    spirv_asm {
        %converted : $$half = OpFConvert $value;
        OpDecorate %converted FPRoundingMode 0;
        OpStore $destination %converted;
    };
}

void emit_motion(uint pixel, uint channel, float conv_value)
{
    if (channel < 4)
    {
        precise float result = read_accumulated(pixel, channel) + conv_value;
        store_flow(channel * flow_cstep + pixel, result);
    }
    else
        store_mask(pixel, 1.0 / (1.0 + exp(-conv_value)));
}

#if B4_COOP
using namespace linalg;
typealias A = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias B = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias C = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

// Halo 33×9×32. Après la dernière lecture coopérative, réutilisé pour les sommes 32×8×32.
groupshared half tile[(kTileW + 1) * (kTileH + 1) * kInputC];
groupshared half coefficients[kOutputTileC * 16];

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint tid : SV_GroupIndex)
{
    uint phase = group.z;
    uint2 phase_xy = uint2(phase & 1, phase >> 1);
    uint2 base = group.xy * uint2(kTileW, kTileH);
    int2 origin = int2(base) + int2(phase_xy) - 1;
    for (uint i = tid; i < (kTileW + 1) * (kTileH + 1) * kInputC; i += kThreads)
    {
        uint point = i / kInputC;
        int2 delta = int2(point % (kTileW + 1), point / (kTileW + 1));
        tile[i] = half(read_activation(origin + delta, i % kInputC));
    }
    GroupMemoryBarrierWithGroupSync();

    // Deux lignes et deux fragments de 16 pixels par sous-groupe, comme Rows=2 dans CUDA.
    uint warp = WaveGetWaveIndex();
    C sums[8];
    [unroll]
    for (uint i = 0; i < 8; ++i)
        sums[i] = C(half(0));

    for (uint tap = 0; tap < kPhaseTaps; ++tap)
        for (uint slice = 0; slice < kGridKSteps; ++slice)
        {
            for (uint i = tid; i < kOutputTileC * 16; i += kThreads)
                coefficients[i] = half(weight(phase, tap, slice, i / 16, i % 16));
            GroupMemoryBarrierWithGroupSync();
            const B b0 = B.Load<CoopMatMatrixLayout.ColumnMajor>(coefficients, 0, 16);
            const B b1 = B.Load<CoopMatMatrixLayout.ColumnMajor>(coefficients, 16 * 16, 16);
            [unroll]
            for (uint frag = 0; frag < 4; ++frag)
            {
                uint row = 2 * warp + frag / 2 + tap / 2;
                uint col = 16 * (frag % 2) + tap % 2;
                const A a = A.Load<CoopMatMatrixLayout.RowMajor>(tile,
                    (row * (kTileW + 1) + col) * kInputC + slice * 16, kInputC);
                sums[2 * frag] = coopMatMulAdd<half, false>(a, b0, sums[2 * frag]);
                sums[2 * frag + 1] = coopMatMulAdd<half, false>(a, b1, sums[2 * frag + 1]);
            }
            GroupMemoryBarrierWithGroupSync();
        }

    [unroll]
    for (uint frag = 0; frag < 4; ++frag)
    {
        uint out_offset = ((2 * warp + frag / 2) * kTileW + 16 * (frag % 2)) * kOutputTileC;
        sums[2 * frag].Store<CoopMatMatrixLayout.RowMajor>(tile, out_offset, kOutputTileC);
        sums[2 * frag + 1].Store<CoopMatMatrixLayout.RowMajor>(tile, out_offset + 16, kOutputTileC);
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint i = tid; i < kTileW * kTileH * 4; i += kThreads)
    {
        uint sub_x = i & 1;
        uint col = (i >> 1) % kTileW;
        uint tail = (i >> 1) / kTileW;
        uint sub_y = tail & 1;
        uint row = tail >> 1;
        uint2 low = base + uint2(col, row);
        if (low.x >= input_width || low.y >= input_height) continue;
        uint2 output_xy = 4 * low + 2 * phase_xy + uint2(sub_x, sub_y);
        uint pixel = output_xy.y * (4 * input_width) + output_xy.x;
        uint sub = 2 * sub_y + sub_x;
        [unroll]
        for (uint channel = 0; channel < 5; ++channel)
        {
            uint head = 4 * channel + sub;
            float conv = float(tile[(row * kTileW + col) * kOutputTileC + head]);
            emit_motion(pixel, channel, widen_half_rne(conv + bias[phase * kPaddedOutputC + head]));
        }
    }
}
#else
// Témoin portable : même regroupement K16 et frontière FP16, réduction linéaire en FP32 au sein du groupe.
// L'ordre interne de mma.sync n'est pas garanti par ce témoin.
float conv_scalar(uint phase, uint head, int2 origin)
{
    float sum = 0.0;
    for (uint tap = 0; tap < kPhaseTaps; ++tap)
        for (uint slice = 0; slice < kGridKSteps; ++slice)
        {
            precise float product_sum = 0.0;
            int2 at = origin + int2(tap % 2, tap / 2);
            for (uint k = 0; k < 16; ++k)
                product_sum += read_activation(at, slice * 16 + k) * weight(phase, tap, slice, head, k);
            sum = widen_half_rne(sum + product_sum);
        }
    return widen_half_rne(sum + bias[phase * kPaddedOutputC + head]);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint tid : SV_GroupIndex)
{
    uint phase = group.z;
    uint2 phase_xy = uint2(phase & 1, phase >> 1);
    uint2 base = group.xy * uint2(kTileW, kTileH);
    for (uint i = tid; i < kTileW * kTileH * 4; i += kThreads)
    {
        uint sub_x = i & 1;
        uint col = (i >> 1) % kTileW;
        uint tail = (i >> 1) / kTileW;
        uint sub_y = tail & 1;
        uint row = tail >> 1;
        uint2 low = base + uint2(col, row);
        if (low.x >= input_width || low.y >= input_height) continue;
        int2 origin = int2(low) + int2(phase_xy) - 1;
        uint2 output_xy = 4 * low + 2 * phase_xy + uint2(sub_x, sub_y);
        uint pixel = output_xy.y * (4 * input_width) + output_xy.x;
        uint sub = 2 * sub_y + sub_x;
        [unroll]
        for (uint channel = 0; channel < 5; ++channel)
            emit_motion(pixel, channel, conv_scalar(phase, 4 * channel + sub, origin));
    }
}
#endif
