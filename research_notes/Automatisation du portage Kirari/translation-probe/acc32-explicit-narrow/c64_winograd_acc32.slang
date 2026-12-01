// F(2,3) vertical. Une tuile de sortie contient des paires de lignes et un halo.
using namespace linalg;
#ifndef BODY_RELU
#define BODY_RELU 1
#endif
#ifndef BODY_GATE
#define BODY_GATE 0
#endif
#ifndef BODY_PROJECT
#define BODY_PROJECT 0
#endif
#ifndef WIDTH
#define WIDTH 32
#endif
#ifndef HEIGHT
#define HEIGHT 4
#endif
#ifndef CHANNEL_GROUPS
#define CHANNEL_GROUPS 2
#endif
#ifndef CHANNELS
#define CHANNELS 64
#endif
#ifndef N_TILE
#define N_TILE 16
#endif
#ifndef K_TILE
#define K_TILE 16
#endif
#ifndef UNROLL_X
#define UNROLL_X 0
#endif
#ifndef COLUMN_MAJOR
#define COLUMN_MAJOR 0
#endif
#ifndef PRETRANSFORM_HALO
#define PRETRANSFORM_HALO 0
#endif
#ifndef STREAM_HALO
#define STREAM_HALO 0
#endif

static const uint TileWidth = WIDTH;
static const uint TileHeight = HEIGHT;
static const uint CM = 16, CN = N_TILE, CK = K_TILE, Channels = CHANNELS, Pitch = CHANNELS + 8;
static const uint Pairs = TileHeight / 2;
static const uint HaloWidth = TileWidth + 2;
static const uint Threads = 32 * Pairs * CHANNEL_GROUPS;
static const uint FragmentM = TileWidth / CM, FragmentN = Channels / (CN * CHANNEL_GROUPS);
static const uint Plane = Pairs * TileWidth * Channels;
static const uint HaloCount = (TileHeight + 2) * HaloWidth * Pitch;
static const uint TransformedPlane = Pairs * HaloWidth * Pitch;
#if STREAM_HALO
static const uint SavedRow = HaloWidth * Channels;
static const uint SavedBase = 2 * TransformedPlane;
static const uint InputCount = SavedBase + (TileHeight - 1) * SavedRow;
#else
static const uint InputCount = PRETRANSFORM_HALO != 0 ? 4 * TransformedPlane : HaloCount;
#endif

typealias A = CoopMat<half, MemoryScope.Subgroup, CM, CK, CoopMatMatrixUse.MatrixA>;
typealias B = CoopMat<half, MemoryScope.Subgroup, CK, CN, CoopMatMatrixUse.MatrixB>;
typealias C16 = CoopMat<half, MemoryScope.Subgroup, CM, CN, CoopMatMatrixUse.MatrixAccumulator>;
typealias C = CoopMat<float, MemoryScope.Subgroup, CM, CN, CoopMatMatrixUse.MatrixAccumulator>;
[[vk::binding(0,0)]] StructuredBuffer<half4> image;
[[vk::binding(1,0)]] StructuredBuffer<half> weights;
[[vk::binding(2,0)]] StructuredBuffer<float> bias;
#if BODY_PROJECT
[[vk::binding(3,0)]] StructuredBuffer<half4> skip;
[[vk::binding(4,0)]] StructuredBuffer<half4> stem;
[[vk::binding(5,0)]] StructuredBuffer<half4> firstBlock;
[[vk::binding(6,0)]] StructuredBuffer<half4> relu;
[[vk::binding(7,0)]] RWStructuredBuffer<half4> outputImage;
static const uint PointWeightOffset = 12 * Channels * Channels;
static const uint ProjectWeightOffset = PointWeightOffset + Channels * Channels;
#elif BODY_GATE
[[vk::binding(3,0)]] StructuredBuffer<half4> skip;
[[vk::binding(4,0)]] StructuredBuffer<half> pointWeights;
[[vk::binding(5,0)]] StructuredBuffer<float> pointBias;
[[vk::binding(6,0)]] RWStructuredBuffer<half4> outputImage;
#else
[[vk::binding(3,0)]] RWStructuredBuffer<half4> outputImage;
#endif
struct Size { uint width; uint height; };
[[vk::push_constant]] ConstantBuffer<Size> size;

groupshared half scratch[InputCount > 4 * Plane ? InputCount : 4 * Plane];

#if PRETRANSFORM_HALO || STREAM_HALO
half4 haloValue(int x, int y, uint channel)
{
    if (x < 0 || y < 0 || uint(x) >= size.width || uint(y) >= size.height) return half4(0);
    return image[(uint(y) * size.width + uint(x)) * (Channels / 4) + channel];
}

void prepareHalo(uint2 origin, uint thread)
{
    for (uint i = thread; i < HaloWidth * (Channels / 4); i += Threads)
    {
        const uint col = i / (Channels / 4);
        const uint channel = i % (Channels / 4);
        const int x = int(origin.x + col) - 1;
        const int row = int(origin.y);
        half4 d0 = haloValue(x, row - 1, channel);
        half4 d1 = haloValue(x, row, channel);
        half4 d2 = haloValue(x, row + 1, channel);
        [ForceUnroll] for (uint pair = 0; pair < Pairs; ++pair)
        {
            const half4 d3 = haloValue(x, row + int(2 * pair) + 2, channel);
            const half4 v0 = d0 - d2;
            const half4 v3 = d1 - d3;
            const uint base = (pair * HaloWidth + col) * Pitch + 4 * channel;
#if STREAM_HALO
            const uint saved = SavedBase + 2 * pair * SavedRow + col * Channels + 4 * channel;
            [ForceUnroll] for (uint c = 0; c < 4; ++c)
            {
                scratch[base + c] = v0[c];
                scratch[base + c + TransformedPlane] = v3[c];
                scratch[saved + c] = d1[c];
                if (pair + 1 < Pairs) scratch[saved + c + SavedRow] = d2[c];
            }
#else
            const half4 v1 = d1 + d2;
            const half4 v2 = d2 - d1;
            [ForceUnroll] for (uint c = 0; c < 4; ++c)
            {
                scratch[base + c] = v0[c];
                scratch[base + c + TransformedPlane] = v1[c];
                scratch[base + c + 2 * TransformedPlane] = v2[c];
                scratch[base + c + 3 * TransformedPlane] = v3[c];
            }
#endif
            if (pair + 1 < Pairs)
            {
                // Les deux lignes communes servent à la paire suivante sans autre lecture globale.
                d0 = d2;
                d1 = d3;
                d2 = haloValue(x, row + int(2 * pair) + 3, channel);
            }
        }
    }
}
#endif

#if STREAM_HALO
void prepareMiddleHalo(uint2 origin, uint thread)
{
    for (uint i = thread; i < HaloWidth * (Channels / 4); i += Threads)
    {
        const uint col = i / (Channels / 4);
        const uint channel = i % (Channels / 4);
        [ForceUnroll] for (uint pair = 0; pair < Pairs; ++pair)
        {
            const uint base = (pair * HaloWidth + col) * Pitch + 4 * channel;
            const uint saved = SavedBase + 2 * pair * SavedRow + col * Channels + 4 * channel;
            half4 d1, d2;
            [ForceUnroll] for (uint c = 0; c < 4; ++c) d1[c] = scratch[saved + c];
            if (pair + 1 < Pairs)
            {
                [ForceUnroll] for (uint c = 0; c < 4; ++c) d2[c] = scratch[saved + c + SavedRow];
            }
            else
                d2 = haloValue(int(origin.x + col) - 1, int(origin.y + 2 * pair + 1), channel);
            const half4 v1 = d1 + d2;
            const half4 v2 = d2 - d1;
            [ForceUnroll] for (uint c = 0; c < 4; ++c)
            {
                scratch[base + c] = v1[c];
                scratch[base + c + TransformedPlane] = v2[c];
            }
        }
    }
}

void accumulateStreamed<let Middle : bool>(uint pair, uint nc, inout C sums[4][FragmentM][FragmentN])
{
#if UNROLL_X
    [ForceUnroll]
#else
    [loop]
#endif
    for (uint dx = 0; dx < 3; ++dx)
    {
        [ForceUnroll] for (uint k = 0; k < Channels; k += CK)
        {
            [ForceUnroll] for (uint localPhase = 0; localPhase < 2; ++localPhase)
            {
                const uint phase = Middle ? localPhase + 1 : localPhase * 3;
                A transformed[FragmentM];
                [ForceUnroll] for (uint m = 0; m < FragmentM; ++m)
                {
                    const uint offset = localPhase * TransformedPlane + (pair * HaloWidth + dx + m * CM) * Pitch + k;
                    transformed[m] = A.Load<CoopMatMatrixLayout.RowMajor>(scratch, offset, Pitch);
                }
                [ForceUnroll] for (uint n = 0; n < FragmentN; ++n)
                {
                    const uint tile = ((dx * 4 + phase) * (Channels / CK) + k / CK) * (Channels / CN) + nc + n;
#if COLUMN_MAJOR
                    const B b = B.Load<CoopMatMatrixLayout.ColumnMajor>(weights, tile * CK * CN, CK);
#else
                    const B b = B.Load<CoopMatMatrixLayout.RowMajor>(weights, tile * CK * CN, CN);
#endif
                    [ForceUnroll] for (uint m = 0; m < FragmentM; ++m)
                        sums[phase][m][n] = coopMatMulAdd<float, false>(transformed[m], b, sums[phase][m][n]);
                }
            }
        }
    }
}
#endif

half finish(float x, uint channel)
{
    // Même point d'arrondi que la transformée inverse CUDA.
    const float rounded = float(half(clamp(x, -65504.0, 65504.0)));
    return half(clamp(rounded + bias[channel], BODY_RELU != 0 ? 0.0 : -65504.0, 65504.0));
}

#if BODY_PROJECT
half4 projectionSource(uint source, uint index)
{
    if (source == 0) return stem[index];
    if (source == 2) return firstBlock[index];
    return relu[index];
}

void projectTile(uint2 origin, uint thread, uint pair, uint nc)
{
    C projection[2][FragmentM][FragmentN];
    [ForceUnroll] for (uint line = 0; line < 2; ++line)
        [ForceUnroll] for (uint m = 0; m < FragmentM; ++m)
            [ForceUnroll] for (uint n = 0; n < FragmentN; ++n)
                projection[line][m][n] = C(float(0));
    // Même ordre d'accumulation FP16 que la projection séparée.
    [ForceUnroll] for (uint source = 0; source < 4; ++source)
    {
        const uint base = source == 1 ? 0 : 2 * Plane;
        if (source != 1)
        {
            if (source != 0) GroupMemoryBarrierWithGroupSync();
            for (uint i = thread; i < 2 * Plane / 4; i += Threads)
            {
                const uint line = i / (Plane / 4);
                const uint q = i % (Plane / 4) / (Channels / 4);
                const uint2 pos = origin + uint2(q % TileWidth, (q / TileWidth) * 2 + line);
                half4 value = half4(0);
                if (pos.x < size.width && pos.y < size.height)
                {
                    const uint index = (pos.y * size.width + pos.x) * (Channels / 4) + i % (Channels / 4);
                    value = projectionSource(source, index);
                }
                [ForceUnroll] for (uint c = 0; c < 4; ++c)
                    scratch[base + 4 * i + c] = value[c];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        [ForceUnroll] for (uint k = 0; k < Channels; k += CK)
        {
            [ForceUnroll] for (uint n = 0; n < FragmentN; ++n)
            {
                const uint weight = ProjectWeightOffset + (nc + n) * CN * 4 * Channels + source * Channels + k;
                const B b = B.Load<CoopMatMatrixLayout.ColumnMajor>(weights, weight, 4 * Channels);
                [ForceUnroll] for (uint line = 0; line < 2; ++line)
                    [ForceUnroll] for (uint m = 0; m < FragmentM; ++m)
                    {
                        const uint offset = base + line * Plane + (pair * TileWidth + m * CM) * Channels + k;
                        const A a = A.Load<CoopMatMatrixLayout.RowMajor>(scratch, offset, Channels);
                        projection[line][m][n] = coopMatMulAdd<float, false>(a, b, projection[line][m][n]);
                    }
            }
        }
    }
    [ForceUnroll] for (uint line = 0; line < 2; ++line)
        [ForceUnroll] for (uint m = 0; m < FragmentM; ++m)
            [ForceUnroll] for (uint n = 0; n < FragmentN; ++n)
                C16(projection[line][m][n]).Store<CoopMatMatrixLayout.RowMajor>(
                    scratch, line * Plane + (pair * TileWidth + m * CM) * Channels + (nc + n) * CN, Channels);
    GroupMemoryBarrierWithGroupSync();
    for (uint i = thread; i < 2 * Plane / 4; i += Threads)
    {
        const uint line = i / (Plane / 4);
        const uint q = i % (Plane / 4) / (Channels / 4);
        const uint2 pos = origin + uint2(q % TileWidth, (q / TileWidth) * 2 + line);
        if (pos.x >= size.width || pos.y >= size.height) continue;
        const uint channel = i % (Channels / 4);
        half4 value;
        [ForceUnroll] for (uint c = 0; c < 4; ++c)
            value[c] = half(float(scratch[4 * i + c]) + bias[2 * Channels + channel * 4 + c]);
        const uint index = (pos.y * size.width + pos.x) * (Channels / 4) + channel;
        outputImage[index] = value;
    }
}
#endif

[shader("compute")]
[numthreads(Threads, 1, 1)]
void main(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    const uint wave = WaveGetWaveIndex();
    const uint pair = wave / CHANNEL_GROUPS;
    const uint nc = wave % CHANNEL_GROUPS * FragmentN;
    const uint2 origin = uint2(group.x * TileWidth, group.y * TileHeight);
#if PRETRANSFORM_HALO || STREAM_HALO
    prepareHalo(origin, thread);
#else
    for (uint i = thread; i < (TileHeight + 2) * HaloWidth * (Channels / 4); i += Threads)
    {
        const uint p = i / (Channels / 4);
        const uint channel = i % (Channels / 4);
        const int2 pos = int2(origin) + int2(p % HaloWidth, p / HaloWidth) - 1;
        half4 v = half4(0);
        if (all(pos >= 0) && all(uint2(pos) < uint2(size.width, size.height)))
            v = image[(uint(pos.y) * size.width + uint(pos.x)) * (Channels / 4) + channel];
        [ForceUnroll] for (uint c = 0; c < 4; ++c)
            scratch[p * Pitch + 4 * channel + c] = v[c];
    }
#endif
    GroupMemoryBarrierWithGroupSync();

    C sums[4][FragmentM][FragmentN];
    [ForceUnroll] for (uint p = 0; p < 4; ++p)
        [ForceUnroll] for (uint m = 0; m < FragmentM; ++m)
            [ForceUnroll] for (uint n = 0; n < FragmentN; ++n)
                sums[p][m][n] = C(float(0));

#if STREAM_HALO
    // Les quatre sommes ne partagent aucune accumulation, même quand leurs halos partagent la LDS.
    accumulateStreamed<false>(pair, nc, sums);
    GroupMemoryBarrierWithGroupSync();
    prepareMiddleHalo(origin, thread);
    GroupMemoryBarrierWithGroupSync();
    accumulateStreamed<true>(pair, nc, sums);
#else
#if UNROLL_X
    [ForceUnroll]
#endif
    for (uint dx = 0; dx < 3; ++dx)
    {
        [ForceUnroll] for (uint k = 0; k < Channels; k += CK)
        {
            A transformed[4][FragmentM];
            [ForceUnroll] for (uint m = 0; m < FragmentM; ++m)
            {
#if PRETRANSFORM_HALO
                const uint base = (pair * HaloWidth + dx + m * CM) * Pitch + k;
                [ForceUnroll] for (uint p = 0; p < 4; ++p)
                    transformed[p][m] = A.Load<CoopMatMatrixLayout.RowMajor>(scratch, base + p * TransformedPlane, Pitch);
#else
                const uint base = (pair * 2 * HaloWidth + dx + m * CM) * Pitch + k;
                A d0 = A.Load<CoopMatMatrixLayout.RowMajor>(scratch, base, Pitch);
                A d1 = A.Load<CoopMatMatrixLayout.RowMajor>(scratch, base + HaloWidth * Pitch, Pitch);
                A d2 = A.Load<CoopMatMatrixLayout.RowMajor>(scratch, base + 2 * HaloWidth * Pitch, Pitch);
                A d3 = A.Load<CoopMatMatrixLayout.RowMajor>(scratch, base + 3 * HaloWidth * Pitch, Pitch);
                transformed[0][m] = d0 - d2;
                transformed[1][m] = d1 + d2;
                transformed[2][m] = d2 - d1;
                transformed[3][m] = d1 - d3;
#endif
            }
            [ForceUnroll] for (uint p = 0; p < 4; ++p)
            {
                [ForceUnroll] for (uint n = 0; n < FragmentN; ++n)
                {
                    uint tile = ((dx * 4 + p) * (Channels / CK) + k / CK) * (Channels / CN) + nc + n;
#if COLUMN_MAJOR
                    B b = B.Load<CoopMatMatrixLayout.ColumnMajor>(weights, tile * CK * CN, CK);
#else
                    B b = B.Load<CoopMatMatrixLayout.RowMajor>(weights, tile * CK * CN, CN);
#endif
                    [ForceUnroll] for (uint m = 0; m < FragmentM; ++m)
                        sums[p][m][n] = coopMatMulAdd<float, false>(transformed[p][m], b, sums[p][m][n]);
                }
            }
        }
    }
#endif
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll] for (uint p = 0; p < 4; ++p)
        [ForceUnroll] for (uint m = 0; m < FragmentM; ++m)
            [ForceUnroll] for (uint n = 0; n < FragmentN; ++n)
                C16(sums[p][m][n]).Store<CoopMatMatrixLayout.RowMajor>(
                    scratch, p * Plane + (pair * TileWidth + m * CM) * Channels + (nc + n) * CN, Channels);
    GroupMemoryBarrierWithGroupSync();
    for (uint i = thread; i < Plane / 4; i += Threads)
    {
#if !BODY_GATE
        const uint q = i / (Channels / 4);
        const uint2 pos = origin + uint2(q % TileWidth, (q / TileWidth) * 2);
        if (pos.x >= size.width || pos.y >= size.height)
            continue;
#endif
        const uint channels = i % (Channels / 4);
        half4 first, second;
        [ForceUnroll] for (uint c = 0; c < 4; ++c)
        {
            const uint j = 4 * i + c, channel = channels * 4 + c;
            const float s0 = float(scratch[j]), s1 = float(scratch[j + Plane]);
            const float s2 = float(scratch[j + 2 * Plane]), s3 = float(scratch[j + 3 * Plane]);
            first[c] = finish(s0 + s1 + s2, channel);
            second[c] = finish(s1 - s2 - s3, channel);
        }
#if BODY_GATE
        [ForceUnroll] for (uint c = 0; c < 4; ++c)
        {
            scratch[4 * i + c] = first[c];
            scratch[Plane + 4 * i + c] = second[c];
        }
#else
        uint idx = (pos.y * size.width + pos.x) * (Channels / 4) + channels;
        outputImage[idx] = first;
        if (pos.y + 1 < size.height)
            outputImage[idx + size.width * (Channels / 4)] = second;
#endif
    }
#if BODY_GATE
    // Chaque demi-tuile conserve le même point d'arrondi FP16 qu'avec le tampon intermédiaire.
    GroupMemoryBarrierWithGroupSync();
    C point[2][FragmentM][FragmentN];
    [ForceUnroll] for (uint line = 0; line < 2; ++line)
        [ForceUnroll] for (uint m = 0; m < FragmentM; ++m)
            [ForceUnroll] for (uint n = 0; n < FragmentN; ++n)
                point[line][m][n] = C(float(0));
    [ForceUnroll] for (uint k = 0; k < Channels; k += CK)
    {
        [ForceUnroll] for (uint n = 0; n < FragmentN; ++n)
        {
#if BODY_PROJECT
            const uint offsetB = PointWeightOffset + (nc + n) * CN * Channels + k;
            const B b = B.Load<CoopMatMatrixLayout.ColumnMajor>(weights, offsetB, Channels);
#else
            const B b = B.Load<CoopMatMatrixLayout.ColumnMajor>(
                pointWeights, (nc + n) * CN * Channels + k, Channels);
#endif
            [ForceUnroll] for (uint line = 0; line < 2; ++line)
                [ForceUnroll] for (uint m = 0; m < FragmentM; ++m)
                {
                    const uint offset = line * Plane + (pair * TileWidth + m * CM) * Channels + k;
                    const A a = A.Load<CoopMatMatrixLayout.RowMajor>(scratch, offset, Channels);
                    point[line][m][n] = coopMatMulAdd<float, false>(a, b, point[line][m][n]);
                }
        }
    }
    [ForceUnroll] for (uint line = 0; line < 2; ++line)
        [ForceUnroll] for (uint m = 0; m < FragmentM; ++m)
            [ForceUnroll] for (uint n = 0; n < FragmentN; ++n)
                C16(point[line][m][n]).Store<CoopMatMatrixLayout.RowMajor>(
                    scratch, (line + 2) * Plane + (pair * TileWidth + m * CM) * Channels + (nc + n) * CN,
                    Channels);
    GroupMemoryBarrierWithGroupSync();
    for (uint i = thread; i < Plane / 4; i += Threads)
    {
        const uint q = i / (Channels / 4);
        const uint2 pos = origin + uint2(q % TileWidth, (q / TileWidth) * 2);
        const uint channels = i % (Channels / 4);
        [ForceUnroll] for (uint line = 0; line < 2; ++line)
        {
#if BODY_PROJECT
            half4 outputValue = half4(0);
#endif
            if (pos.x < size.width && pos.y + line < size.height)
            {
                const uint index = ((pos.y + line) * size.width + pos.x) * (Channels / 4) + channels;
                const half4 original = skip[index];
#if !BODY_PROJECT
                half4 outputValue;
#endif
                [ForceUnroll] for (uint c = 0; c < 4; ++c)
                {
                    const uint j = 4 * i + c;
#if BODY_PROJECT
                    const float value = float(scratch[(line + 2) * Plane + j]) + bias[Channels + channels * 4 + c];
#else
                    const float value = float(scratch[(line + 2) * Plane + j]) + pointBias[channels * 4 + c];
#endif
                    outputValue[c] = half((float(original[c]) + float(scratch[line * Plane + j])) * tanh(value));
                }
#if !BODY_PROJECT
                outputImage[index] = outputValue;
#endif
            }
#if BODY_PROJECT
            [ForceUnroll] for (uint c = 0; c < 4; ++c)
                scratch[line * Plane + 4 * i + c] = outputValue[c];
#endif
        }
    }
#if BODY_PROJECT
    GroupMemoryBarrierWithGroupSync();
    projectTile(origin, thread, pair, nc);
#endif
#endif
}
