#ifndef RESIDENT_COOP
#define RESIDENT_COOP 0
#endif

#ifndef RESIDENT_CPU
#define RESIDENT_CPU 0
#endif

[[vk::binding(0, 0)]] StructuredBuffer<half> activation;
[[vk::binding(1, 0)]] StructuredBuffer<uint> packed_cuda_weights;
[[vk::binding(2, 0)]] StructuredBuffer<float> bias;
[[vk::binding(3, 0)]] StructuredBuffer<float> slope;
[[vk::binding(4, 0)]] RWStructuredBuffer<half> output;
[[vk::constant_id(0)]] const uint input_width = 480;
[[vk::constant_id(1)]] const uint input_height = 272;

static const uint kTileW = 32;
static const uint kTileH = 4;
static const uint kHaloW = 34;
static const uint kHaloH = 6;
static const uint kChannels = 32;
static const uint kSharedPitch = 40;
static const uint kThreads = 128;
static const uint kValuesPerThread = kTileW * kTileH * kChannels / kThreads;

#include "f16_c32.slang"

bool inside(int2 point)
{
    return all(point >= 0) && all(uint2(point) < uint2(input_width, input_height));
}

uint input_index(int2 point, uint channel)
{
    return (uint(point.y) * input_width + uint(point.x)) * kChannels + channel;
}

void store_output(uint index, uint channel, float sum, float skip)
{
    precise float biased = round_half(sum + bias[channel]);
    precise float residual = biased + skip;
    precise float value = residual < 0.0 ? residual * slope[channel] : residual;
#if RESIDENT_CPU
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

uint2 local_pixel(uint entry)
{
    return uint2((entry / kChannels) % kTileW, (entry / kChannels) / kTileW);
}

uint center(uint2 xy, uint channel)
{
    return ((xy.y + 1) * kHaloW + xy.x + 1) * kSharedPitch + channel;
}

#if RESIDENT_COOP
using namespace linalg;
typealias A = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias B = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias C = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

groupshared half tile[kHaloW * kHaloH * kSharedPitch];
groupshared half coefficients[kChannels * 16];

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint tid : SV_GroupIndex)
{
    uint2 base = group.xy * uint2(kTileW, kTileH);
    int2 origin = int2(base) - 1;
    for (uint i = tid; i < kHaloW * kHaloH * kChannels; i += kThreads)
    {
        uint pixel = i / kChannels;
        uint channel = i % kChannels;
        int2 delta = int2(pixel % kHaloW, pixel / kHaloW);
        const int2 point = origin + delta;
        tile[pixel * kSharedPitch + channel] = inside(point) ? activation[input_index(point, channel)] : half(0);
    }
    GroupMemoryBarrierWithGroupSync();

    uint warp = WaveGetWaveIndex();
    C sums[4];
    [unroll]
    for (uint i = 0; i < 4; ++i)
        sums[i] = C(half(0));
    for (uint tap = 0; tap < 9; ++tap)
        for (uint slice = 0; slice < 2; ++slice)
        {
            for (uint i = tid; i < kChannels * 16; i += kThreads)
                coefficients[i] = half(packed_weight(packed_cuda_weights, 2, tap, slice, i / 16, i % 16));
            GroupMemoryBarrierWithGroupSync();
            const B b0 = B.Load<CoopMatMatrixLayout.ColumnMajor>(coefficients, 0, 16);
            const B b1 = B.Load<CoopMatMatrixLayout.ColumnMajor>(coefficients, 16 * 16, 16);
            [unroll]
            for (uint fragment = 0; fragment < 2; ++fragment)
            {
                uint row = warp + tap / 3;
                uint column = 16 * fragment + tap % 3;
                const A a = A.Load<CoopMatMatrixLayout.RowMajor>(tile,
                    (row * kHaloW + column) * kSharedPitch + slice * 16, kSharedPitch);
                sums[2 * fragment] = coopMatMulAdd<half, false>(a, b0, sums[2 * fragment]);
                sums[2 * fragment + 1] = coopMatMulAdd<half, false>(a, b1, sums[2 * fragment + 1]);
            }
            GroupMemoryBarrierWithGroupSync();
        }

    // Le centre de la tuile sert de résiduel. Il est lu avant le dépôt des fragments C.
    half skips[kValuesPerThread];
    [unroll]
    for (uint i = 0; i < kValuesPerThread; ++i)
    {
        uint v = tid + i * kThreads;
        skips[i] = tile[center(local_pixel(v), v % kChannels)];
    }
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint fragment = 0; fragment < 2; ++fragment)
    {
        uint offset = center(uint2(16 * fragment, warp), 0);
        sums[2 * fragment].Store<CoopMatMatrixLayout.RowMajor>(tile, offset, kSharedPitch);
        sums[2 * fragment + 1].Store<CoopMatMatrixLayout.RowMajor>(tile, offset + 16, kSharedPitch);
    }
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint i = 0; i < kValuesPerThread; ++i)
    {
        uint v = tid + i * kThreads;
        uint2 xy = local_pixel(v);
        uint2 point = base + xy;
        uint channel = v % kChannels;
        if (point.x < input_width && point.y < input_height)
        {
            uint index = (point.y * input_width + point.x) * kChannels + channel;
            store_output(index, channel, float(tile[center(xy, channel)]), float(skips[i]));
        }
    }
}
#else
[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint tid : SV_GroupIndex)
{
    uint2 base = group.xy * uint2(kTileW, kTileH);
    for (uint i = 0; i < kValuesPerThread; ++i)
    {
        uint v = tid + i * kThreads;
        uint2 point = base + local_pixel(v);
        if (point.x >= input_width || point.y >= input_height)
            continue;
        uint channel = v % kChannels;
        precise float sum = 0.0;
        for (uint tap = 0; tap < 9; ++tap)
            for (uint slice = 0; slice < 2; ++slice)
            {
                precise float dot = 0.0;
                int2 at = int2(point) + int2(tap % 3, tap / 3) - 1;
                if (inside(at))
                    for (uint k = 0; k < 16; ++k)
                        dot += float(activation[input_index(at, slice * 16 + k)]) * packed_weight(packed_cuda_weights, 2, tap, slice, channel, k);
                sum = round_half(sum + dot);
            }
        uint index = (point.y * input_width + point.x) * kChannels + channel;
        store_output(index, channel, sum, float(activation[index]));
    }
}
#endif
