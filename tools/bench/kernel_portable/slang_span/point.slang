// Projection 4C → C ou porte tanh C → C sur 64 pixels par groupe.
using namespace linalg;
#ifndef CHANNELS
#define CHANNELS 64
#endif
#ifndef MATRIX_DIM
#define MATRIX_DIM 16
#endif
static const uint D = MATRIX_DIM, Channels = CHANNELS, Pixels = 64, Threads = 128;
typealias A = CoopMat<half, MemoryScope.Subgroup, D, D, CoopMatMatrixUse.MatrixA>;
typealias B = CoopMat<half, MemoryScope.Subgroup, D, D, CoopMatMatrixUse.MatrixB>;
typealias C = CoopMat<half, MemoryScope.Subgroup, D, D, CoopMatMatrixUse.MatrixAccumulator>;
struct Size { uint width; uint height; };
[[vk::push_constant]] ConstantBuffer<Size> size;
#if defined(PROJECT)
static const uint Sources = 4;
[[vk::binding(0,0)]] StructuredBuffer<half4> stem;
[[vk::binding(1,0)]] StructuredBuffer<half4> last;
[[vk::binding(2,0)]] StructuredBuffer<half4> first;
[[vk::binding(3,0)]] StructuredBuffer<half4> relu;
[[vk::binding(4,0)]] StructuredBuffer<half> weights;
[[vk::binding(5,0)]] StructuredBuffer<float> bias;
[[vk::binding(6,0)]] RWStructuredBuffer<half4> outputImage;
#else
static const uint Sources = 1;
[[vk::binding(0,0)]] StructuredBuffer<half4> skip;
[[vk::binding(1,0)]] StructuredBuffer<half4> residual;
[[vk::binding(2,0)]] StructuredBuffer<half> weights;
[[vk::binding(3,0)]] StructuredBuffer<float> bias;
[[vk::binding(4,0)]] RWStructuredBuffer<half4> outputImage;
#endif
groupshared half tile[Pixels * Channels];
groupshared half result[Pixels * Channels];

half4 readInput(uint source, uint index)
{
#if defined(PROJECT)
    if (source == 0) return stem[index];
    if (source == 1) return last[index];
    if (source == 2) return first[index];
    return relu[index];
#else
    return residual[index];
#endif
}

[shader("compute")]
[numthreads(Threads, 1, 1)]
void main(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint count = size.width * size.height;
    uint base = group.x * Pixels, row = WaveGetWaveIndex() * (Pixels / 4);
    C acc[Pixels / 4 / D][Channels / D];
    [ForceUnroll] for (uint m = 0; m < Pixels / 4 / D; ++m)
        [ForceUnroll] for (uint n = 0; n < Channels / D; ++n) acc[m][n] = C(half(0));
    [ForceUnroll] for (uint source = 0; source < Sources; ++source)
    {
        for (uint i = thread; i < Pixels * Channels / 4; i += Threads)
        {
            half4 v = half4(0);
            if (base + i / (Channels / 4) < count) v = readInput(source, base * (Channels / 4) + i);
            [ForceUnroll] for (uint j = 0; j < 4; ++j) tile[i * 4 + j] = v[j];
        }
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll] for (uint k = 0; k < Channels; k += D)
        {
            A a[Pixels / 4 / D];
            [ForceUnroll] for (uint m = 0; m < Pixels / 4 / D; ++m)
                a[m] = A.Load<CoopMatMatrixLayout.RowMajor>(tile, (row + m * D) * Channels + k, Channels);
            [ForceUnroll] for (uint n = 0; n < Channels / D; ++n)
            {
                uint offset = n * D * (Sources * Channels) + source * Channels + k;
                B b = B.Load<CoopMatMatrixLayout.ColumnMajor>(weights, offset, Sources * Channels);
                [ForceUnroll] for (uint m = 0; m < Pixels / 4 / D; ++m)
                    acc[m][n] = coopMatMulAdd<half, false>(a[m], b, acc[m][n]);
            }
        }
        if (source + 1 < Sources) GroupMemoryBarrierWithGroupSync();
    }
    [ForceUnroll] for (uint m = 0; m < Pixels / 4 / D; ++m)
        [ForceUnroll] for (uint n = 0; n < Channels / D; ++n)
            acc[m][n].Store<CoopMatMatrixLayout.RowMajor>(result, (row + m * D) * Channels + n * D, Channels);
    GroupMemoryBarrierWithGroupSync();
    for (uint i = thread; i < Pixels * Channels / 4; i += Threads)
    {
        if (base + i / (Channels / 4) >= count) continue;
        uint dest = base * (Channels / 4) + i;
#if !defined(PROJECT)
        half4 original = skip[dest];
#endif
        half4 v;
        [ForceUnroll] for (uint j = 0; j < 4; ++j)
        {
            float value = float(result[4 * i + j]) + bias[(4 * i + j) % Channels];
#if !defined(PROJECT)
            value = (float(original[j]) + float(tile[4 * i + j])) * tanh(value);
#endif
            v[j] = half(value);
        }
        outputImage[dest] = v;
    }
}
