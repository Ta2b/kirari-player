// Entrée et sortie SPAN. Le lecteur transmet les dimensions de l'espace HWC interne.
using namespace linalg;
#ifndef CHANNELS
#define CHANNELS 64
#endif
struct Size { uint width; uint height; };
[[vk::push_constant]] ConstantBuffer<Size> size;

#if defined(UNSHUFFLE)
[[vk::binding(0,0)]] StructuredBuffer<half2> rgb;
[[vk::binding(1,0)]] RWStructuredBuffer<half4> packed;

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint p = id.x;
    if (p >= size.width * size.height) return;
    uint row = p / size.width, x = p % size.width;
    [ForceUnroll] for (uint c = 0; c < 3; ++c)
    {
        uint top = (c * 2 * size.height + 2 * row) * size.width + x;
        packed[p * 4 + c] = half4(rgb[top], rgb[top + size.width]);
    }
    packed[p * 4 + 3] = half4(0);
}
#else
#if defined(PIXEL)
static const uint IC = CHANNELS, OC = 48;
#else
static const uint IC = 16, OC = CHANNELS;
#endif
#ifndef MATRIX_DIM
#define MATRIX_DIM 16
#endif
static const uint D = MATRIX_DIM;
static const uint TileWidth = 16, TileHeight = 4, HaloWidth = TileWidth + 2;
static const uint Threads = 32 * TileHeight;
typealias A = CoopMat<half, MemoryScope.Subgroup, D, D, CoopMatMatrixUse.MatrixA>;
typealias B = CoopMat<half, MemoryScope.Subgroup, D, D, CoopMatMatrixUse.MatrixB>;
typealias C = CoopMat<half, MemoryScope.Subgroup, D, D, CoopMatMatrixUse.MatrixAccumulator>;
[[vk::binding(0,0)]] StructuredBuffer<half4> image;
[[vk::binding(1,0)]] StructuredBuffer<half> weights;
[[vk::binding(2,0)]] StructuredBuffer<float> bias;
[[vk::binding(3,0)]] RWStructuredBuffer<half4> outputImage;
groupshared half halo[(TileHeight + 2) * HaloWidth * IC];
groupshared half result[TileWidth * TileHeight * OC];

[shader("compute")]
[numthreads(Threads, 1, 1)]
void main(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint2 origin = uint2(group.x * TileWidth, group.y * TileHeight);
    uint row = WaveGetWaveIndex();
    for (uint i = thread; i < (TileHeight + 2) * HaloWidth * IC / 4; i += Threads)
    {
        uint p = i / (IC / 4);
        int2 xy = int2(origin) + int2(p % HaloWidth, p / HaloWidth) - 1;
        half4 v = half4(0);
        if (all(xy >= 0) && all(uint2(xy) < uint2(size.width, size.height)))
            v = image[(uint(xy.y) * size.width + uint(xy.x)) * (IC / 4) + i % (IC / 4)];
        [ForceUnroll] for (int j = 0; j < 4; ++j) halo[i * 4 + j] = v[j];
    }
    GroupMemoryBarrierWithGroupSync();
    C acc[TileWidth / D][OC / D];
    [ForceUnroll] for (uint m = 0; m < TileWidth / D; ++m)
        [ForceUnroll] for (uint n = 0; n < OC / D; ++n) acc[m][n] = C(half(0));
    for (uint tap = 0; tap < 9; ++tap)
    {
        uint pos = ((row + tap / 3) * HaloWidth + tap % 3) * IC;
        [ForceUnroll] for (uint k = 0; k < IC; k += D)
        {
            A a[TileWidth / D];
            [ForceUnroll] for (uint m = 0; m < TileWidth / D; ++m)
                a[m] = A.Load<CoopMatMatrixLayout.RowMajor>(halo, pos + m * D * IC + k, IC);
            [ForceUnroll] for (uint n = 0; n < OC / D; ++n)
            {
                B b = B.Load<CoopMatMatrixLayout.ColumnMajor>(weights, (n * D * 9 + tap) * IC + k, 9 * IC);
                [ForceUnroll] for (uint m = 0; m < TileWidth / D; ++m)
                    acc[m][n] = coopMatMulAdd<half, false>(a[m], b, acc[m][n]);
            }
        }
    }
    [ForceUnroll] for (uint m = 0; m < TileWidth / D; ++m)
        [ForceUnroll] for (uint n = 0; n < OC / D; ++n)
            acc[m][n].Store<CoopMatMatrixLayout.RowMajor>(result, (row * TileWidth + m * D) * OC + n * D, OC);
    GroupMemoryBarrierWithGroupSync();
    for (uint i = thread; i < TileHeight * TileWidth * OC / 4; i += Threads)
    {
        uint p = i / (OC / 4), c4 = i % (OC / 4);
        uint2 xy = origin + uint2(p % TileWidth, p / TileWidth);
        if (xy.x >= size.width || xy.y >= size.height) continue;
        half4 v;
        [ForceUnroll] for (uint j = 0; j < 4; ++j)
        {
            float value = float(result[4 * i + j]);
            value = isnan(value) ? 0.0 : clamp(value, -65504.0, 65504.0);
            v[j] = half(clamp(value + bias[c4 * 4 + j], -65504.0, 65504.0));
        }
#if defined(PIXEL)
        uint dest = ((c4 / 4) * 4 * size.height + xy.y * 4 + c4 % 4) * size.width + xy.x;
#else
        uint dest = (xy.y * size.width + xy.x) * (OC / 4) + c4;
#endif
        outputImage[dest] = v;
    }
}
#endif
