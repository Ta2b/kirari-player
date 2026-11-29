// Encodeur RIFE 4.25. Taille push à demi-résolution, même ABI pour les trois opérations.
using namespace linalg;
#ifndef MATRIX_DIM
#define MATRIX_DIM 16
#endif
#ifndef ENCODER_STAGE
#define ENCODER_STAGE 1
#endif
#ifndef RGB_K32
#define RGB_K32 0
#endif
#if RGB_K32 && ENCODER_STAGE != 0
#error RGB_K32 requiert l’étage RGB
#endif
static const uint D = MATRIX_DIM, Channels = 16;
static const uint TileWidth = 32, TileHeight = 4, Threads = 32 * TileHeight;
static const uint Step = ENCODER_STAGE == 0 ? 2 : 1;
static const uint HaloWidth = (TileWidth - 1) * Step + 3;
static const uint HaloHeight = (TileHeight - 1) * Step + 3;
static const uint GroupsM = TileWidth / D, GroupsN = Channels / D;

typealias A = CoopMat<half, MemoryScope.Subgroup, D, D, CoopMatMatrixUse.MatrixA>;
typealias B = CoopMat<half, MemoryScope.Subgroup, D, D, CoopMatMatrixUse.MatrixB>;
typealias C = CoopMat<float, MemoryScope.Subgroup, D, D, CoopMatMatrixUse.MatrixAccumulator>;

#if ENCODER_STAGE == 0
[[vk::binding(0, 0)]] StructuredBuffer<half> image;
#else
[[vk::binding(0, 0)]] StructuredBuffer<half4> image;
#endif
[[vk::binding(1, 0)]] StructuredBuffer<half> weights;
[[vk::binding(2, 0)]] StructuredBuffer<float> bias;
[[vk::binding(3, 0)]] RWStructuredBuffer<half4> outputImage;
struct Size { uint width; uint height; };
[[vk::push_constant]] ConstantBuffer<Size> size;

#if RGB_K32
static const uint InputK = 32, Positions = TileWidth * TileHeight;
groupshared half halo[InputK * Positions];
#else
groupshared half halo[HaloWidth * HaloHeight * Channels];
#endif
groupshared float result[TileWidth * TileHeight * Channels];

[shader("compute")]
[numthreads(Threads, 1, 1)]
void main(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    const uint2 origin = group.xy * uint2(TileWidth, TileHeight);
    const uint2 inputSize = Step * uint2(size.width, size.height);
#if RGB_K32
    // Une colonne par position et 27 lignes (tap, canal), puis cinq zéros.
    // Les fils voisins écrivent des positions voisines sans pas de 32 demi-flottants dans la LDS.
    const uint2 local = uint2(thread % TileWidth, thread / TileWidth);
    const int2 corner = int2(2 * (origin + local)) - 1;
    const uint plane = inputSize.x * inputSize.y;
    [ForceUnroll] for (uint tap = 0; tap < 9; ++tap)
    {
        const int2 xy = corner + int2(tap % 3, tap / 3);
        half3 rgb = half3(0);
        if (all(xy >= 0) && all(uint2(xy) < inputSize))
        {
            const uint pos = uint(xy.y) * inputSize.x + uint(xy.x);
            rgb = half3(image[pos], image[plane + pos], image[2 * plane + pos]);
        }
        [ForceUnroll] for (uint c = 0; c < 3; ++c)
            halo[(3 * tap + c) * Positions + thread] = rgb[c];
    }
    [ForceUnroll] for (uint k = 27; k < InputK; ++k)
        halo[k * Positions + thread] = half(0);
#else
    for (uint i = thread; i < HaloWidth * HaloHeight * (Channels / 4); i += Threads)
    {
        const uint pixel = i / (Channels / 4), c4 = i % (Channels / 4);
        const int2 xy = int2(Step * origin) + int2(pixel % HaloWidth, pixel / HaloWidth) - 1;
        half4 value = half4(0);
        if (all(xy >= 0) && all(uint2(xy) < inputSize))
        {
            const uint pos = uint(xy.y) * inputSize.x + uint(xy.x);
#if ENCODER_STAGE == 0
            if (c4 == 0)
            {
                const uint plane = inputSize.x * inputSize.y;
                value.xyz = half3(image[pos], image[plane + pos], image[2 * plane + pos]);
            }
#else
            value = image[pos * (Channels / 4) + c4];
#endif
        }
        [ForceUnroll] for (uint c = 0; c < 4; ++c)
            halo[4 * i + c] = value[c];
    }
#endif
    GroupMemoryBarrierWithGroupSync();

    const uint row = WaveGetWaveIndex();
    C acc[GroupsM][GroupsN];
    [ForceUnroll] for (uint m = 0; m < GroupsM; ++m)
        [ForceUnroll] for (uint n = 0; n < GroupsN; ++n)
            acc[m][n] = C(0.0);

#if RGB_K32
    [ForceUnroll] for (uint k = 0; k < InputK; k += D)
    {
        A a[GroupsM];
        [ForceUnroll] for (uint m = 0; m < GroupsM; ++m)
            a[m] = A.Load<CoopMatMatrixLayout.ColumnMajor>(
                halo, k * Positions + row * TileWidth + m * D, Positions);
        [ForceUnroll] for (uint n = 0; n < GroupsN; ++n)
        {
            const B b = B.Load<CoopMatMatrixLayout.ColumnMajor>(weights, n * D * InputK + k, InputK);
            [ForceUnroll] for (uint m = 0; m < GroupsM; ++m)
                acc[m][n] = coopMatMulAdd<float, false>(a[m], b, acc[m][n]);
        }
    }
#else
    [loop] for (uint tap = 0; tap < 9; ++tap)
    {
        const uint pos = (row * Step + tap / 3) * HaloWidth + tap % 3;
        [ForceUnroll] for (uint k = 0; k < Channels; k += D)
        {
            A a[GroupsM];
            [ForceUnroll] for (uint m = 0; m < GroupsM; ++m)
                a[m] = A.Load<CoopMatMatrixLayout.RowMajor>(
                    halo, (pos + m * D * Step) * Channels + k, Step * Channels);
            [ForceUnroll] for (uint n = 0; n < GroupsN; ++n)
            {
                const B b = B.Load<CoopMatMatrixLayout.ColumnMajor>(
                    weights, (tap * Channels + n * D) * Channels + k, Channels);
                [ForceUnroll] for (uint m = 0; m < GroupsM; ++m)
                    acc[m][n] = coopMatMulAdd<float, false>(a[m], b, acc[m][n]);
            }
        }
    }
#endif

    [ForceUnroll] for (uint m = 0; m < GroupsM; ++m)
        [ForceUnroll] for (uint n = 0; n < GroupsN; ++n)
            acc[m][n].Store<CoopMatMatrixLayout.RowMajor>(
                result, (row * TileWidth + m * D) * Channels + n * D, Channels);
    GroupMemoryBarrierWithGroupSync();

    for (uint i = thread; i < TileWidth * TileHeight * (Channels / 4); i += Threads)
    {
        const uint pixel = i / (Channels / 4), c4 = i % (Channels / 4);
        const uint2 xy = origin + uint2(pixel % TileWidth, pixel / TileWidth);
        if (xy.x >= size.width || xy.y >= size.height) continue;
        half4 value;
        [ForceUnroll] for (uint c = 0; c < 4; ++c)
        {
            const half rounded = half(clamp(result[4 * i + c] + bias[4 * c4 + c], -65504.0, 65504.0));
#if ENCODER_STAGE == 2
            value[c] = rounded;
#else
            value[c] = rounded < half(0) ? half(float(rounded) * 0.20000000298023224) : rounded;
#endif
        }
#if ENCODER_STAGE == 2
        const uint2 coord = 2 * xy + uint2(c4 % 2, c4 / 2);
        outputImage[coord.y * (2 * size.width) + coord.x] = value;
#else
        outputImage[(xy.y * size.width + xy.x) * (Channels / 4) + c4] = value;
#endif
    }
}
