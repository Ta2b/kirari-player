#include "../b4-native-residual/f16_c32.slang"

#if GLUE65_NCNN_FRONTIER
#include "ncnn_frontier_index.slang"
typedef float NetworkElement;
struct FrontierParams
{
    uint a_pack, a_step, b_pack, b_step;
    uint y0_pack, y0_step, y1_pack, y1_step;
    uint y2_pack, y2_step, y3_pack, y3_step;
};
[[vk::push_constant]] ConstantBuffer<FrontierParams> frontier;
#else
typedef half NetworkElement;
#endif

[[vk::binding(0, 0)]] StructuredBuffer<half> pair_input;
[[vk::binding(1, 0)]] StructuredBuffer<NetworkElement> encode_a;
[[vk::binding(2, 0)]] StructuredBuffer<NetworkElement> encode_b;
[[vk::binding(3, 0)]] StructuredBuffer<NetworkElement> y0;
[[vk::binding(4, 0)]] StructuredBuffer<NetworkElement> y1;
[[vk::binding(5, 0)]] StructuredBuffer<NetworkElement> y2;
[[vk::binding(6, 0)]] StructuredBuffer<NetworkElement> y3;
[[vk::binding(7, 0)]] StructuredBuffer<uint> weights;
[[vk::binding(8, 0)]] StructuredBuffer<float> bias;
[[vk::binding(9, 0)]] StructuredBuffer<float> slope;
[[vk::binding(10, 0)]] RWStructuredBuffer<half> next_activation;
[[vk::binding(11, 0)]] RWStructuredBuffer<half> compact_flow;

[[vk::constant_id(0)]] const uint width = 1920;
[[vk::constant_id(1)]] const uint height = 1088;
static const uint kTileW = 16, kTileH = 4;
static const uint kHaloW = 33, kHaloH = 9, kEven = 17;
static const uint kSharedPitch = 40, kThreads = 128;

struct Axis { uint i0, i1; float w; };
struct Grid { Axis x, y; };

Axis axis(float at, uint n)
{
    float bounded = isnan(at) ? 0.0 : clamp(at, 0.0, float(n - 1));
    uint i0 = uint(bounded);
    return Axis(i0, min(i0 + 1, n - 1), bounded - float(i0));
}

uint scale(uint index)
{
    return index < 2 ? 8u : index == 2 ? 4u : 2u;
}

Grid coarse_grid(uint2 point, uint inv_divisor)
{
    float inv = 1.0 / float(inv_divisor);
    return Grid(axis(fma(float(point.x) + 0.5, inv, -0.5), width / inv_divisor),
                axis(fma(float(point.y) + 0.5, inv, -0.5), height / inv_divisor));
}

// Les trois FMAs et les trois FMULs émis par nvcc 13.5 au nœud 65.
float bilinear(float a, float b, float c, float d, Grid grid)
{
    precise float x0 = 1.0 - grid.x.w;
    precise float y0 = 1.0 - grid.y.w;
    precise float top = fma(a, x0, b * grid.x.w);
    precise float bottom = fma(c, x0, d * grid.x.w);
    return fma(top, y0, bottom * grid.y.w);
}

#if GLUE65_NCNN_FRONTIER
float read_boundary(NetworkElement value)
{
    // Arrondi à la frontière du réseau avant interpolation, comme la colle NCNN.
    return round_half(value);
}

uint phase_index(uint source, uint pixel, uint channel)
{
    switch (source)
    {
        case 0: return frontier_index(pixel, channel, frontier.y0_pack, frontier.y0_step);
        case 1: return frontier_index(pixel, channel, frontier.y1_pack, frontier.y1_step);
        case 2: return frontier_index(pixel, channel, frontier.y2_pack, frontier.y2_step);
        default: return frontier_index(pixel, channel, frontier.y3_pack, frontier.y3_step);
    }
}

float read_phase(uint source, uint channel, uint x, uint y, uint source_width)
{
    uint pixel = (y >> 1) * source_width + (x >> 1);
    uint phase = 4 * channel + 2 * (y & 1) + (x & 1);
    uint index = phase_index(source, pixel, phase);
    switch (source)
    {
        case 0: return read_boundary(y0[index]);
        case 1: return read_boundary(y1[index]);
        case 2: return read_boundary(y2[index]);
        default: return read_boundary(y3[index]);
    }
}
#else
float read_phase(uint source, uint channel, uint x, uint y, uint source_width)
{
    uint index = ((y >> 1) * source_width + (x >> 1)) * 56 + 4 * channel + 2 * (y & 1) + (x & 1);
    switch (source)
    {
        case 0: return float(y0[index]);
        case 1: return float(y1[index]);
        case 2: return float(y2[index]);
        default: return float(y3[index]);
    }
}
#endif

float lift(uint source, uint channel, Grid grid, uint w)
{
    return round_half(bilinear(read_phase(source, channel, grid.x.i0, grid.y.i0, w),
        read_phase(source, channel, grid.x.i1, grid.y.i0, w),
        read_phase(source, channel, grid.x.i0, grid.y.i1, w),
        read_phase(source, channel, grid.x.i1, grid.y.i1, w), grid));
}

float tap_rgb(uint channel, Grid grid)
{
    uint offset = channel * width * height;
    return bilinear(float(pair_input[offset + grid.y.i0 * width + grid.x.i0]),
        float(pair_input[offset + grid.y.i0 * width + grid.x.i1]),
        float(pair_input[offset + grid.y.i1 * width + grid.x.i0]),
        float(pair_input[offset + grid.y.i1 * width + grid.x.i1]), grid);
}

#if GLUE65_NCNN_FRONTIER
uint feature_index(uint frame, uint x, uint y, uint channel)
{
    uint pixel = y * width + x;
    uint pack = frame == 0 ? frontier.a_pack : frontier.b_pack;
    uint step = frame == 0 ? frontier.a_step : frontier.b_step;
    return frontier_index(pixel, channel, pack, step);
}

float tap_feature(StructuredBuffer<NetworkElement> encoded, uint frame, uint channel, Grid grid)
{
    return bilinear(read_boundary(encoded[feature_index(frame, grid.x.i0, grid.y.i0, channel)]),
        read_boundary(encoded[feature_index(frame, grid.x.i1, grid.y.i0, channel)]),
        read_boundary(encoded[feature_index(frame, grid.x.i0, grid.y.i1, channel)]),
        read_boundary(encoded[feature_index(frame, grid.x.i1, grid.y.i1, channel)]), grid);
}
#else
float tap_feature(StructuredBuffer<half> frame, uint channel, Grid grid)
{
    return bilinear(float(frame[(grid.y.i0 * width + grid.x.i0) * 4 + channel]),
        float(frame[(grid.y.i0 * width + grid.x.i1) * 4 + channel]),
        float(frame[(grid.y.i1 * width + grid.x.i0) * 4 + channel]),
        float(frame[(grid.y.i1 * width + grid.x.i1) * 4 + channel]), grid);
}
#endif

groupshared half tile[kHaloW * kHaloH * kSharedPitch];
groupshared half coefficients[16 * 16];

uint shared_column(uint x)
{
    return x / 2 + ((x & 1) == 0 ? 0 : kEven);
}

void fill_pixel(uint2 point, uint offset, bool owns_flow)
{
    float4 flow = float4(0.0);
    Grid fine;
    [loop]
    for (uint j = 0; j < 4; ++j)
    {
        uint ratio = scale(j);
        fine = coarse_grid(point, ratio);
        [unroll]
        for (uint c = 0; c < 4; ++c)
        {
            precise float delta = lift(j, c, fine, width / (2 * ratio)) * float(ratio);
            precise float sum = flow[c] + delta;
            flow[c] = j == 0 ? delta : round_half(sum);
        }
    }

    // StageMotion place déjà le dernier flot et le masque en FP16 avant le warp.
    [unroll]
    for (uint frame = 0; frame < 2; ++frame)
    {
        precise float px = float(point.x) + flow[2 * frame];
        precise float py = float(point.y) + flow[2 * frame + 1];
        Grid positions = Grid(axis(px, width), axis(py, height));
        [unroll]
        for (uint c = 0; c < 3; ++c)
            tile[offset + 3 * frame + c] = half(round_half(tap_rgb(3 * frame + c, positions)));
        [unroll]
        for (uint c = 0; c < 4; ++c)
        {
#if GLUE65_NCNN_FRONTIER
            float warped = frame == 0 ? tap_feature(encode_a, frame, c, positions)
                                      : tap_feature(encode_b, frame, c, positions);
#else
            float warped = frame == 0 ? tap_feature(encode_a, c, positions) : tap_feature(encode_b, c, positions);
#endif
            tile[offset + 6 + 4 * frame + c] = half(round_half(warped));
        }
    }
    tile[offset + 14] = pair_input[6 * width * height];
    tile[offset + 15] = half(lift(3, 4, fine, width / 4));
    [unroll]
    for (uint c = 0; c < 8; ++c)
        tile[offset + 16 + c] = half(lift(3, 5 + c, fine, width / 4));
    [unroll]
    for (uint c = 0; c < 4; ++c)
    {
        half value = half(flow[c]);
        tile[offset + 24 + c] = value;
        tile[offset + 28 + c] = half(0);
        if (owns_flow)
            compact_flow[(point.y * width + point.x) * 4 + c] = value;
    }
}

float weight(uint tap, uint slice, uint channel, uint k)
{
    uint lane = (channel % 8) * 4 + (k % 8) / 2;
    uint word_in_lane = (channel / 8) * 2 + k / 8;
    uint word = weights[((tap * 2 + slice) * 32 + lane) * 4 + word_in_lane];
    return widen_half_bits((word >> (16 * (k & 1))) & 0xffff);
}

void store_output(uint index, uint channel, float sum)
{
    precise float biased = round_half(sum + bias[channel]);
    uint bits = asuint(biased);
    precise float value = asfloat(bits == 0x80000000u ? 0u : bits);
    value = value < 0.0 ? value * slope[channel] : value;
    let destination = &next_activation[index];
    spirv_asm {
        %converted : $$half = OpFConvert $value;
        OpDecorate %converted FPRoundingMode 0;
        OpStore $destination %converted;
    };
}

using namespace linalg;
typealias A = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias B = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias C = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint tid : SV_GroupIndex)
{
    uint2 base = group.xy * uint2(kTileW, kTileH);
    int2 origin = int2(2 * base) - 1;
    for (uint i = tid; i < kHaloW * kHaloH; i += kThreads)
    {
        uint2 xy = uint2(i % kHaloW, i / kHaloW);
        int2 pt = origin + int2(xy);
        uint offset = (xy.y * kHaloW + shared_column(xy.x)) * kSharedPitch;
        if (all(pt >= 0) && all(uint2(pt) < uint2(width, height)))
            fill_pixel(uint2(pt), offset, all(xy > 0));
        else
            [unroll]
            for (uint c = 0; c < 32; ++c)
                tile[offset + c] = half(0);
    }
    GroupMemoryBarrierWithGroupSync();

    uint warp = WaveGetWaveIndex();
    C sum = C(half(0));
    // CUDA exécute les neuf prises de la tranche 0, puis les neuf de la tranche 1.
    [loop]
    for (uint slice = 0; slice < 2; ++slice)
        [loop]
        for (uint tap = 0; tap < 9; ++tap)
        {
            for (uint i = tid; i < 16 * 16; i += kThreads)
                coefficients[i] = half(weight(tap, slice, i / 16, i % 16));
            GroupMemoryBarrierWithGroupSync();
            const B b = B.Load<CoopMatMatrixLayout.ColumnMajor>(coefficients, 0, 16);
            const uint row = 2 * warp + tap / 3;
            const uint col = shared_column(tap % 3);
            const A a = A.Load<CoopMatMatrixLayout.RowMajor>(tile,
                (row * kHaloW + col) * kSharedPitch + 16 * slice, kSharedPitch);
            sum = coopMatMulAdd<half, false>(a, b, sum);
            GroupMemoryBarrierWithGroupSync();
        }
    sum.Store<CoopMatMatrixLayout.RowMajor>(tile, warp * kTileW * kSharedPitch, kSharedPitch);
    GroupMemoryBarrierWithGroupSync();

    uint2 extent = (uint2(width, height) + 1) / 2;
    for (uint i = tid; i < kTileW * kTileH * 16; i += kThreads)
    {
        uint pixel = i / 16, channel = i % 16;
        uint2 point = base + uint2(pixel % kTileW, pixel / kTileW);
        if (all(point < extent))
            store_output((point.y * extent.x + point.x) * 16 + channel, channel,
                         float(tile[pixel * kSharedPitch + channel]));
    }
}
