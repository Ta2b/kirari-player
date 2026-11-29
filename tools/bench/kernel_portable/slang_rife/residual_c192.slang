// Premier résidu B0 du RIFE 4.25, convolution HWC192, bêta replié, skip et LeakyReLU.
using namespace linalg;
static const uint D = 16, Channels = 192, GroupChannels = 96;
static const uint Tile = 16, HaloWidth = Tile + 2, Threads = 64;
static const uint Fragments = GroupChannels / (2 * D);

typealias A = CoopMat<half, MemoryScope.Subgroup, D, D, CoopMatMatrixUse.MatrixA>;
typealias B = CoopMat<half, MemoryScope.Subgroup, D, D, CoopMatMatrixUse.MatrixB>;
typealias C = CoopMat<float, MemoryScope.Subgroup, D, D, CoopMatMatrixUse.MatrixAccumulator>;

[[vk::binding(0, 0)]] StructuredBuffer<half4> x;
[[vk::binding(1, 0)]] StructuredBuffer<half> weights;
[[vk::binding(2, 0)]] StructuredBuffer<float> bias;
[[vk::binding(3, 0)]] StructuredBuffer<float> slope;
[[vk::binding(4, 0)]] RWStructuredBuffer<half4> y;
struct Size { uint width; uint height; };
[[vk::push_constant]] ConstantBuffer<Size> size;

groupshared half halo[HaloWidth * 3 * Channels];
groupshared float result[Tile * GroupChannels];

[shader("compute")]
[numthreads(Threads, 1, 1)]
void main(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    const int2 origin = int2(group.x / 2 * Tile, group.y);
    const uint outputStart = group.x % 2 * GroupChannels;
    const uint waveStart = WaveGetWaveIndex() * Fragments * D;
    for (uint i = thread; i < HaloWidth * 3 * (Channels / 4); i += Threads)
    {
        const uint pixel = i / (Channels / 4), c4 = i % (Channels / 4);
        const int2 xy = origin + int2(pixel % HaloWidth, pixel / HaloWidth) - 1;
        half4 sample = half4(0);
        if (all(xy >= 0) && all(uint2(xy) < uint2(size.width, size.height)))
            sample = x[(uint(xy.y) * size.width + uint(xy.x)) * (Channels / 4) + c4];
        [ForceUnroll] for (uint c = 0; c < 4; ++c)
            halo[4 * i + c] = sample[c];
    }
    GroupMemoryBarrierWithGroupSync();

    C acc[Fragments];
    [ForceUnroll] for (uint n = 0; n < Fragments; ++n)
        acc[n] = C(0.0);
    [loop] for (uint tap = 0; tap < 9; ++tap)
    {
        const uint sample = (tap / 3 * HaloWidth + tap % 3) * Channels;
        [loop] for (uint k = 0; k < Channels; k += D)
        {
            const A a = A.Load<CoopMatMatrixLayout.RowMajor>(halo, sample + k, Channels);
            [ForceUnroll] for (uint n = 0; n < Fragments; ++n)
            {
                const uint output = outputStart + waveStart + n * D;
                const B b = B.Load<CoopMatMatrixLayout.ColumnMajor>(
                    weights, (tap * Channels + output) * Channels + k, Channels);
                acc[n] = coopMatMulAdd<float, false>(a, b, acc[n]);
            }
        }
    }

    [ForceUnroll] for (uint n = 0; n < Fragments; ++n)
        acc[n].Store<CoopMatMatrixLayout.RowMajor>(result, waveStart + n * D, GroupChannels);
    GroupMemoryBarrierWithGroupSync();

    for (uint i = thread; i < Tile * (GroupChannels / 4); i += Threads)
    {
        const uint p = i / (GroupChannels / 4);
        const uint2 xy = uint2(origin) + uint2(p, 0);
        if (xy.x >= size.width || xy.y >= size.height) continue;
        const uint channel = outputStart + i % (GroupChannels / 4) * 4;
        const uint center = (HaloWidth + 1 + p) * Channels + channel;
        half4 value;
        [ForceUnroll] for (uint c = 0; c < 4; ++c)
        {
            const float rounded = float(half(clamp(result[4 * i + c] + bias[channel + c], -65504.0, 65504.0)));
            const float sum = rounded + float(halo[center + c]);
            value[c] = half(clamp(sum < 0.0 ? sum * slope[channel + c] : sum, -65504.0, 65504.0));
        }
        y[(xy.y * size.width + xy.x) * (Channels / 4) + channel / 4] = value;
    }
}
