#ifndef STRIDE2_COOP
#define STRIDE2_COOP 0
#endif
#ifndef STRIDE2_CPU
#define STRIDE2_CPU 0
#endif

#include "../b4-native-residual/f16_c32.slang"

[[vk::binding(0, 0)]] StructuredBuffer<half> activation;
[[vk::binding(1, 0)]] StructuredBuffer<uint> packed_cuda_weights;
[[vk::binding(2, 0)]] StructuredBuffer<float> bias;
[[vk::binding(3, 0)]] StructuredBuffer<float> slope;
[[vk::binding(4, 0)]] RWStructuredBuffer<half> output;
[[vk::constant_id(0)]] const uint input_width = 960;
[[vk::constant_id(1)]] const uint input_height = 544;

static const uint kTileW = 32;
static const uint kTileH = 4;
static const uint kHaloW = 65;
static const uint kHaloH = 9;
static const uint kEven = 33;
static const uint kCin = 16;
static const uint kCout = 32;
static const uint kInputPitch = 24;
static const uint kOutputPitch = 40;
static const uint kThreads = 128;
static const uint kScalarsPerThread = kTileW * kTileH * kCout / kThreads;

bool inside(int2 point)
{
    return all(point >= 0) && all(uint2(point) < uint2(input_width, input_height));
}

uint input_index(int2 point, uint channel)
{
    return (uint(point.y) * input_width + uint(point.x)) * kCin + channel;
}

uint2 local_pixel(uint entry)
{
    return uint2((entry / kCout) % kTileW, (entry / kCout) / kTileW);
}

void store_output(uint2 point, uint channel, float sum)
{
    const uint2 extent = (uint2(input_width, input_height) + 1) / 2;
    if (any(point >= extent))
        return;
    const uint index = (point.y * extent.x + point.x) * kCout + channel;
    precise float biased = round_half(sum + bias[channel]);
    // CUDA finish8 ajoute +0 avant la pente. Conserver +0 même si Slang simplifie l'addition.
    const uint bits = asuint(biased);
    precise float value = asfloat(bits == 0x80000000u ? 0u : bits);
    value = value < 0.0 ? value * slope[channel] : value;
#if STRIDE2_CPU
    output[index] = half(value);
#else
    let destination = &output[index];
    spirv_asm {
        %converted : $$half = OpFConvert $value;
        OpDecorate %converted FPRoundingMode 0;
        OpStore $destination %converted;
    };
#endif
}

#if STRIDE2_COOP
using namespace linalg;
typealias A = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias B = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias C = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

groupshared half tile[kHaloW * kHaloH * kInputPitch];
groupshared half coefficients[kCout * kCin];

uint shared_column(uint x)
{
    return x / 2 + ((x & 1) != 0 ? kEven : 0);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint tid : SV_GroupIndex)
{
    const uint2 base = group.xy * uint2(kTileW, kTileH);
    const int2 origin = int2(2 * base) - 1;
    for (uint i = tid; i < kHaloW * kHaloH * kCin; i += kThreads)
    {
        const uint pixel = i / kCin;
        const uint channel = i % kCin;
        const uint2 xy = uint2(pixel % kHaloW, pixel / kHaloW);
        const int2 point = origin + int2(xy);
        tile[(xy.y * kHaloW + shared_column(xy.x)) * kInputPitch + channel] =
            inside(point) ? activation[input_index(point, channel)] : half(0);
    }
    GroupMemoryBarrierWithGroupSync();

    const uint warp = WaveGetWaveIndex();
    C sums[4];
    [unroll]
    for (uint i = 0; i < 4; ++i)
        sums[i] = C(half(0));
    for (uint tap = 0; tap < 9; ++tap)
    {
        for (uint i = tid; i < kCout * kCin; i += kThreads)
            coefficients[i] = half(packed_weight(packed_cuda_weights, 1, tap, 0, i / kCin, i % kCin));
        GroupMemoryBarrierWithGroupSync();
        const B b0 = B.Load<CoopMatMatrixLayout.ColumnMajor>(coefficients, 0, kCin);
        const B b1 = B.Load<CoopMatMatrixLayout.ColumnMajor>(coefficients, 16 * kCin, kCin);
        [unroll]
        for (uint fragment = 0; fragment < 2; ++fragment)
        {
            const uint row = 2 * warp + tap / 3;
            const uint column = 16 * fragment + shared_column(tap % 3);
            const A a = A.Load<CoopMatMatrixLayout.RowMajor>(tile,
                (row * kHaloW + column) * kInputPitch, kInputPitch);
            sums[2 * fragment] = coopMatMulAdd<half, false>(a, b0, sums[2 * fragment]);
            sums[2 * fragment + 1] = coopMatMulAdd<half, false>(a, b1, sums[2 * fragment + 1]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll]
    for (uint fragment = 0; fragment < 2; ++fragment)
    {
        const uint offset = (warp * kTileW + 16 * fragment) * kOutputPitch;
        sums[2 * fragment].Store<CoopMatMatrixLayout.RowMajor>(tile, offset, kOutputPitch);
        sums[2 * fragment + 1].Store<CoopMatMatrixLayout.RowMajor>(tile, offset + 16, kOutputPitch);
    }
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint i = 0; i < kScalarsPerThread; ++i)
    {
        const uint entry = tid + i * kThreads;
        const uint2 xy = local_pixel(entry);
        const uint channel = entry % kCout;
        store_output(base + xy, channel, float(tile[(xy.y * kTileW + xy.x) * kOutputPitch + channel]));
    }
}
#else
[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint tid : SV_GroupIndex)
{
    const uint2 base = group.xy * uint2(kTileW, kTileH);
    const uint2 extent = (uint2(input_width, input_height) + 1) / 2;
    for (uint i = 0; i < kScalarsPerThread; ++i)
    {
        const uint entry = tid + i * kThreads;
        const uint2 point = base + local_pixel(entry);
        if (any(point >= extent))
            continue;
        const uint channel = entry % kCout;
        precise float sum = 0.0;
        for (uint tap = 0; tap < 9; ++tap)
        {
            precise float dot = 0.0;
            const int2 at = int2(2 * point) + int2(tap % 3, tap / 3) - 1;
            if (inside(at))
                for (uint k = 0; k < kCin; ++k)
                    dot += float(activation[input_index(at, k)]) *
                        packed_weight(packed_cuda_weights, 1, tap, 0, channel, k);
            sum = round_half(sum + dot);
        }
        store_output(point, channel, sum);
    }
}
#endif
