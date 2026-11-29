// Première convolution du corps de SPAN Balanced sur une entrée HWC à 64 canaux.
// Les matrices sont locales au sous-groupe. Le biais et la saturation utilisent FP32.
using namespace linalg;

#ifndef REUSE_HALO
#define REUSE_HALO 0
#endif
#ifndef BODY_RELU
#define BODY_RELU 1
#endif
#ifndef MATRIX_M
#define MATRIX_M 16
#endif
#ifndef MATRIX_N
#define MATRIX_N 16
#endif
#ifndef MATRIX_K
#define MATRIX_K 16
#endif
#ifndef LANES
#define LANES 32
#endif
#ifndef CHANNEL_PAD
#define CHANNEL_PAD 0
#endif
#ifndef STAGE_FILTER
#define STAGE_FILTER 0
#endif
#ifndef PACKED_FILTER
#define PACKED_FILTER 0
#endif
static const uint Channels = 64;
static const uint SharedPitch = Channels + CHANNEL_PAD;
#ifndef TILE_WIDTH
#define TILE_WIDTH 16
#endif
#ifndef TILE_HEIGHT
#define TILE_HEIGHT 4
#endif
static const uint TileWidth = TILE_WIDTH;
static const uint TileHeight = TILE_HEIGHT;
static const uint HaloStride = TileWidth + 2;
static const int FragmentsM = TileWidth / MATRIX_M;
static const int FragmentsN = Channels / MATRIX_N;

typealias A = CoopMat<half, MemoryScope.Subgroup, MATRIX_M, MATRIX_K, CoopMatMatrixUse.MatrixA>;
typealias B = CoopMat<half, MemoryScope.Subgroup, MATRIX_K, MATRIX_N, CoopMatMatrixUse.MatrixB>;
typealias C = CoopMat<half, MemoryScope.Subgroup, MATRIX_M, MATRIX_N, CoopMatMatrixUse.MatrixAccumulator>;

[[vk::binding(0,0)]] StructuredBuffer<half4> image;
[[vk::binding(1,0)]] StructuredBuffer<half> weights;
[[vk::binding(2,0)]] StructuredBuffer<float> bias;
[[vk::binding(3,0)]] RWStructuredBuffer<half4> outputImage;
struct Size { uint width; uint height; };
[[vk::push_constant]] ConstantBuffer<Size> size;

groupshared half halo[(TileHeight + 2) * HaloStride * SharedPitch];
#if STAGE_FILTER
groupshared half filterTile[Channels * SharedPitch];
#endif
#if REUSE_HALO
#define values halo
#else
groupshared half values[TileHeight * TileWidth * Channels];
#endif

[shader("compute")]
[numthreads(LANES * TILE_HEIGHT, 1, 1)]
void main(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    const uint row = WaveGetWaveIndex();
    const uint2 origin = uint2(group.x * TileWidth, group.y * TileHeight);
    for (uint i = thread; i < (TileHeight + 2) * HaloStride * (Channels / 4); i += LANES * TILE_HEIGHT)
    {
        const uint p = i / (Channels / 4);
        const int2 pos = int2(origin) + int2(p % HaloStride, p / HaloStride) - 1;
        half4 v = half4(0);
        if (all(pos >= 0) && all(uint2(pos) < uint2(size.width, size.height)))
            v = image[(uint(pos.y) * size.width + uint(pos.x)) * (Channels / 4) + i % (Channels / 4)];
        [ForceUnroll] for (int c = 0; c < 4; ++c) halo[p * SharedPitch + 4 * (i % (Channels / 4)) + c] = v[c];
    }
    GroupMemoryBarrierWithGroupSync();

    C acc[FragmentsM][FragmentsN];
    [ForceUnroll] for (int m = 0; m < FragmentsM; ++m)
        [ForceUnroll] for (int n = 0; n < FragmentsN; ++n) acc[m][n] = C(half(0));
    for (uint tap = 0; tap < 9; ++tap)
    {
        const uint source = ((row + tap / 3) * HaloStride + tap % 3) * SharedPitch;
#if STAGE_FILTER
        for (uint j = thread; j < Channels * Channels; j += LANES * TILE_HEIGHT)
        {
            const uint oc = j / Channels, ic = j % Channels;
            filterTile[oc * SharedPitch + ic] = weights[(oc * 9 + tap) * Channels + ic];
        }
        GroupMemoryBarrierWithGroupSync();
#endif
        [ForceUnroll] for (uint k = 0; k < Channels; k += MATRIX_K)
        {
            A a[FragmentsM];
            [ForceUnroll] for (int m = 0; m < FragmentsM; ++m)
                a[m] = A.Load<CoopMatMatrixLayout.RowMajor>(halo, source + m * MATRIX_M * SharedPitch + k, SharedPitch);
            [ForceUnroll] for (int n = 0; n < FragmentsN; ++n)
            {
#if STAGE_FILTER
                B b = B.Load<CoopMatMatrixLayout.ColumnMajor>(filterTile, n * MATRIX_N * SharedPitch + k, SharedPitch);
#elif PACKED_FILTER
                const uint tile = (tap * (Channels / MATRIX_K) + k / MATRIX_K) * FragmentsN + n;
                B b = B.Load<CoopMatMatrixLayout.RowMajor>(weights, tile * MATRIX_K * MATRIX_N, MATRIX_N);
#else
                const uint offset = n * MATRIX_N * 9 * Channels + tap * Channels + k;
                B b = B.Load<CoopMatMatrixLayout.ColumnMajor>(weights, offset, 9 * Channels);
#endif
                [ForceUnroll] for (int m = 0; m < FragmentsM; ++m)
                    acc[m][n] = coopMatMulAdd<half, false>(a[m], b, acc[m][n]);
            }
        }
#if STAGE_FILTER
        GroupMemoryBarrierWithGroupSync();
#endif
    }

#if REUSE_HALO
    GroupMemoryBarrierWithGroupSync();
#endif
    [ForceUnroll] for (int m = 0; m < FragmentsM; ++m)
        [ForceUnroll] for (int n = 0; n < FragmentsN; ++n)
            acc[m][n].Store<CoopMatMatrixLayout.RowMajor>(
                values, (row * TileWidth + m * MATRIX_M) * Channels + n * MATRIX_N, Channels);
    GroupMemoryBarrierWithGroupSync();
    for (uint i = thread; i < TileHeight * TileWidth * (Channels / 4); i += LANES * TILE_HEIGHT)
    {
        const uint pixel = i / (Channels / 4);
        uint2 pos = origin + uint2(pixel % TileWidth, pixel / TileWidth);
        if (pos.x < size.width && pos.y < size.height)
        {
            half4 packed;
            [ForceUnroll] for (int j = 0; j < 4; ++j)
            {
                float value = float(values[4 * i + j]);
                value = isnan(value) ? 0.0 : clamp(value, -65504.0, 65504.0);
                packed[j] = half(clamp(value + bias[(i * 4 + j) % Channels], (BODY_RELU != 0) ? 0.0 : -65504.0, 65504.0));
            }
            outputImage[(pos.y * size.width + pos.x) * (Channels / 4) + i % (Channels / 4)] = packed;
        }
    }
}
