// Première convolution du corps de SPAN Balanced sur une entrée HWC à 64 canaux.
// Les matrices sont locales au sous-groupe. Le biais et la saturation utilisent FP32.
using namespace linalg;

#ifndef BODY_RELU
#define BODY_RELU 1
#endif
#ifndef MATRIX_N
#define MATRIX_N 16
#endif
#define MATRIX_M 16
#define MATRIX_K 16
#define LANES 32
#ifndef CHANNEL_PAD
#define CHANNEL_PAD 8
#endif
#ifndef VECTOR_HALO
#define VECTOR_HALO 0
#endif
#ifndef VEC_OUT
#define VEC_OUT 0
#endif
#ifndef PAD_OUT
#define PAD_OUT 0
#endif
#ifndef UNROLL_TAP
#define UNROLL_TAP 0
#endif
#ifndef PREFETCH
#define PREFETCH 0
#endif
#ifndef PIPELINE
#define PIPELINE 0
#endif
#ifndef REUSE_HALO
#define REUSE_HALO 0
#endif
#ifndef COL_MAJOR_FILTER
#define COL_MAJOR_FILTER 0
#endif
static const uint Channels = 64;
static const uint SharedPitch = Channels + CHANNEL_PAD;
#ifndef TILE_WIDTH
#define TILE_WIDTH 16
#endif
#ifndef TILE_HEIGHT
#define TILE_HEIGHT 4
#endif
#ifndef ROWS_PER_WAVE
#define ROWS_PER_WAVE 1
#endif
static const uint TileWidth = TILE_WIDTH;
static const uint TileHeight = TILE_HEIGHT;
static const uint OutputPitch = Channels + PAD_OUT;
static const uint HaloStride = TileWidth + 2;
static const uint Threads = LANES * (TileHeight / ROWS_PER_WAVE);
static const int FragmentsPerRow = TileWidth / MATRIX_M;
static const int FragmentsM = ROWS_PER_WAVE * FragmentsPerRow;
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

#if VECTOR_HALO
groupshared half4 halo[(TileHeight + 2) * HaloStride * (SharedPitch / 4)];
#else
groupshared half halo[(TileHeight + 2) * HaloStride * SharedPitch];
#endif
#if REUSE_HALO
#define values halo
#else
#if VEC_OUT
groupshared half4 values[TileHeight * TileWidth * (OutputPitch / 4)];
#else
groupshared half values[TileHeight * TileWidth * OutputPitch];
#endif
#endif

B loadWeight(uint slice, uint fragment)
{
    const uint tile = (slice * FragmentsN + fragment) * MATRIX_K * MATRIX_N;
#if COL_MAJOR_FILTER
    return B.Load<CoopMatMatrixLayout.ColumnMajor>(weights, tile, MATRIX_K);
#else
    return B.Load<CoopMatMatrixLayout.RowMajor>(weights, tile, MATRIX_N);
#endif
}

[shader("compute")]
[numthreads(Threads, 1, 1)]
void main(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    const uint row = ROWS_PER_WAVE * WaveGetWaveIndex();
    const uint2 origin = uint2(group.x * TileWidth, group.y * TileHeight);
    for (uint i = thread; i < (TileHeight + 2) * HaloStride * (Channels / 4); i += Threads)
    {
        const uint p = i / (Channels / 4);
        const int2 pos = int2(origin) + int2(p % HaloStride, p / HaloStride) - 1;
        half4 v = half4(0);
        if (all(pos >= 0) && all(uint2(pos) < uint2(size.width, size.height)))
            v = image[(uint(pos.y) * size.width + uint(pos.x)) * (Channels / 4) + i % (Channels / 4)];
#if VECTOR_HALO
        halo[p * (SharedPitch / 4) + i % (Channels / 4)] = v;
#else
        [ForceUnroll] for (int c = 0; c < 4; ++c) halo[p * SharedPitch + 4 * (i % (Channels / 4)) + c] = v[c];
#endif
    }
    GroupMemoryBarrierWithGroupSync();

    C acc[FragmentsM][FragmentsN];
    [ForceUnroll] for (int m = 0; m < FragmentsM; ++m)
        [ForceUnroll] for (int n = 0; n < FragmentsN; ++n) acc[m][n] = C(half(0));
#if PIPELINE
    B current[FragmentsN];
    [ForceUnroll] for (uint n = 0; n < FragmentsN; ++n)
        current[n] = loadWeight(0, n);
#endif
#if UNROLL_TAP
    [ForceUnroll]
#endif
    for (uint tap = 0; tap < 9; ++tap)
    {
        const uint source = ((row + tap / 3) * HaloStride + tap % 3) * SharedPitch;
        [ForceUnroll] for (uint k = 0; k < Channels; k += MATRIX_K)
        {
            const uint slice = tap * (Channels / MATRIX_K) + k / MATRIX_K;
#if PIPELINE
            B next[FragmentsN];
            const uint following = min(slice + 1, 9 * (Channels / MATRIX_K) - 1);
            [ForceUnroll] for (uint n = 0; n < FragmentsN; ++n)
                next[n] = loadWeight(following, n);
#endif
            A a[FragmentsM];
            [ForceUnroll] for (int m = 0; m < FragmentsM; ++m)
            {
                const uint position = (m / FragmentsPerRow) * HaloStride +
                                      (m % FragmentsPerRow) * MATRIX_M;
                const uint offset = source + position * SharedPitch + k;
#if VECTOR_HALO
                a[m] = A.Load<CoopMatMatrixLayout.RowMajor>(halo, offset / 4, SharedPitch / 4);
#else
                a[m] = A.Load<CoopMatMatrixLayout.RowMajor>(halo, offset, SharedPitch);
#endif
            }
#if PREFETCH
            B prefetched[FragmentsN];
            [ForceUnroll] for (uint n = 0; n < FragmentsN; ++n)
                prefetched[n] = loadWeight(slice, n);
#endif
            [ForceUnroll] for (uint n = 0; n < FragmentsN; ++n)
            {
#if PIPELINE
                B b = current[n];
#elif PREFETCH
                B b = prefetched[n];
#else
                B b = loadWeight(slice, n);
#endif
                [ForceUnroll] for (int m = 0; m < FragmentsM; ++m)
                    acc[m][n] = coopMatMulAdd<half, false>(a[m], b, acc[m][n]);
#if PIPELINE
                current[n] = next[n];
#endif
            }
        }
    }

#if REUSE_HALO
    GroupMemoryBarrierWithGroupSync();
#endif
    [ForceUnroll] for (int m = 0; m < FragmentsM; ++m)
        [ForceUnroll] for (int n = 0; n < FragmentsN; ++n)
        {
            const uint position = (row + m / FragmentsPerRow) * TileWidth +
                                  (m % FragmentsPerRow) * MATRIX_M;
            const uint offset = position * OutputPitch + n * MATRIX_N;
#if VEC_OUT
            acc[m][n].Store<CoopMatMatrixLayout.RowMajor>(values, offset / 4, OutputPitch / 4);
#else
            acc[m][n].Store<CoopMatMatrixLayout.RowMajor>(values, offset, OutputPitch);
#endif
        }
    GroupMemoryBarrierWithGroupSync();
    for (uint i = thread; i < TileHeight * TileWidth * (Channels / 4); i += Threads)
    {
        const uint pixel = i / (Channels / 4);
        uint2 pos = origin + uint2(pixel % TileWidth, pixel / TileWidth);
        if (pos.x < size.width && pos.y < size.height)
        {
            const uint offset = pixel * OutputPitch + 4 * (i % (Channels / 4));
#if VEC_OUT
            const half4 sum = values[offset / 4];
#endif
            half4 packed;
            [ForceUnroll] for (int j = 0; j < 4; ++j)
            {
#if VEC_OUT
                float value = float(sum[j]);
#else
                float value = float(values[offset + j]);
#endif
                value = isnan(value) ? 0.0 : clamp(value, -65504.0, 65504.0);
                packed[j] = half(clamp(value + bias[(i * 4 + j) % Channels], BODY_RELU != 0 ? 0.0 : -65504.0, 65504.0));
            }
            outputImage[(pos.y * size.width + pos.x) * (Channels / 4) + i % (Channels / 4)] = packed;
        }
    }
}
