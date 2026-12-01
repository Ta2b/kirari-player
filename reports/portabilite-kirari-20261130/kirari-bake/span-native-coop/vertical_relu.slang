// Port du coeur vertical CUDA C64 C1/C2, même suite de fragments K16.
#ifndef CPU_REPLAY
#define CPU_REPLAY 0
#endif
#ifndef OUTPUT_TILE
#define OUTPUT_TILE 8
#endif
static const uint Channels = 64;
static const uint RowsM = 16;
static const uint ColsN = OUTPUT_TILE;
static const uint ChunkK = 16;
static const uint Threads = 32;
static const uint Planes = 4;
static const uint SpanA = RowsM * Channels;
static const uint SpanB = ColsN * ChunkK;
static const uint SpanC = RowsM * ColsN;

[[vk::binding(0, 0)]] StructuredBuffer<half> stem;
[[vk::binding(1, 0)]] RWStructuredBuffer<half> output;
[[vk::binding(2, 0)]] StructuredBuffer<uint> packed_weights;
[[vk::binding(3, 0)]] StructuredBuffer<float> bias;
[[vk::binding(4, 0)]] StructuredBuffer<uint> mask;

struct Params {
    uint width;
    uint height;
    uint row_begin;
    uint row_end;
    uint use_mask;
};
[[vk::push_constant]] ConstantBuffer<Params> params;

#include "../span-native-conv/packed_half.slang"

#if CPU_REPLAY
static half transformed[3 * Planes * SpanA];
static half coefficients[Planes * SpanB];
static half moments[Planes * SpanC];
#else
using namespace linalg;
typealias A = CoopMat<half, MemoryScope.Subgroup, RowsM, ChunkK, CoopMatMatrixUse.MatrixA>;
typealias B = CoopMat<half, MemoryScope.Subgroup, ChunkK, ColsN, CoopMatMatrixUse.MatrixB>;
typealias C = CoopMat<half, MemoryScope.Subgroup, RowsM, ColsN, CoopMatMatrixUse.MatrixAccumulator>;
groupshared half transformed[3 * Planes * SpanA];
groupshared half coefficients[Planes * SpanB];
groupshared half moments[Planes * SpanC];
#endif

uint nhwc(uint x, uint y, uint co) {
    return (y * params.width + x) * Channels + co;
}

float source(int x, int y, uint ci) {
    if (x < 0 || y < 0 || x >= int(params.width) || y >= int(params.height)) return 0.0;
    return float(stem[nhwc(uint(x), uint(y), ci)]);
}

void transform_lane(uint dense, uint x0, uint y) {
    uint dx = dense / SpanA;
    uint pixel = (dense % SpanA) / Channels;
    uint ci = dense % Channels;
    int x = int(x0 + pixel) + int(dx) - 1;
    float a = source(x, int(y) - 1, ci);
    float b = source(x, int(y), ci);
    float c = source(x, int(y) + 1, ci);
    float d = source(x, int(y) + 2, ci);
    uint base = dx * Planes * SpanA + dense % SpanA;
    transformed[base] = half(half_rte(a - c));
    transformed[base + SpanA] = half(half_rte(b + c));
    transformed[base + 2u * SpanA] = half(half_rte(c - b));
    transformed[base + 3u * SpanA] = half(half_rte(b - d));
}

void load_weight(uint index, uint tap, uint slice, uint first_co) {
    uint point = index / SpanB;
    uint co = first_co + (index % SpanB) / ChunkK;
    uint k = index % ChunkK;
    coefficients[index] = half(weight((tap * Planes + point) * (Channels / ChunkK) + slice, co, k));
}

float finite_sum(float x) { return isnan(x) ? 0.0 : clamp(x, -65504.0, 65504.0); }

void store(uint x, uint y, uint co, float value) {
    float rounded = half_rte(isnan(value) ? 65504.0 : clamp(value, -65504.0, 65504.0));
    float biased = rounded + bias[co];
    float result = isnan(biased) ? 0.0 : clamp(biased, 0.0, 65504.0);
    uint index = nhwc(x, y, co);
    __target_switch {
    case spirv:
        let destination = &output[index];
        spirv_asm {
            %narrow : $$half = OpFConvert $result;
            OpDecorate %narrow FPRoundingMode 0;
            OpStore $destination %narrow;
        };
        break;
    default:
        output[index] = half(result);
        break;
    }
}

void write_lane(uint dense, uint x0, uint y, uint first_co) {
    uint x = x0 + dense / ColsN;
    if (x >= params.width) return;
    uint co = first_co + dense % ColsN;
    float a = finite_sum(float(moments[dense]));
    float b = finite_sum(float(moments[SpanC + dense]));
    float c = finite_sum(float(moments[2u * SpanC + dense]));
    float d = finite_sum(float(moments[3u * SpanC + dense]));
    precise float even = (a + b) + c;
    precise float odd = (b - c) - d;
    if (y >= params.row_begin) store(x, y, co, even);
    if (y + 1u < params.row_end) store(x, y + 1u, co, odd);
}

bool tile(uint3 group, out uint x0, out uint y, out uint co) {
    x0 = group.x * RowsM;
    y = (params.row_begin & ~1u) + group.y * 2u;
    co = group.z * ColsN;
    if (x0 >= params.width || y >= params.row_end || co >= Channels) return false;
    // Un groupe de 16 colonnes et deux lignes ne traverse pas de tuile 32×8.
    if (params.use_mask != 0) {
        uint index = (y / 8u) * ((params.width + 31u) / 32u) + x0 / 32u;
        return ((mask[index / 32u] >> (index % 32u)) & 1u) != 0;
    }
    return true;
}

#if CPU_REPLAY
// Même indices et mêmes formats de fragments. Le produit K16 est ici réduit en FP32 scalaire
// puis arrondi en FP16. Ce chemin ne modélise pas l'implémentation matérielle de la MMA.
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 group : SV_GroupID) {
    uint x0, y, co;
    if (!tile(group, x0, y, co)) return;
    for (uint i = 0; i < 3u * SpanA; ++i) transform_lane(i, x0, y);
    for (uint i = 0; i < Planes * SpanC; ++i) moments[i] = half(0);
    for (uint dx = 0; dx < 3; ++dx)
        for (uint slice = 0; slice < Channels / ChunkK; ++slice) {
            for (uint i = 0; i < Planes * SpanB; ++i) load_weight(i, dx, slice, co);
            for (uint point = 0; point < Planes; ++point)
                for (uint i = 0; i < SpanC; ++i) {
                    const uint ap = (dx * Planes + point) * SpanA + i / ColsN * Channels + slice * ChunkK;
                    const uint bp = point * SpanB + (i % ColsN) * ChunkK;
                    const uint cp = point * SpanC + i;
                    precise float acc = float(moments[cp]);
                    for (uint k = 0; k < ChunkK; ++k)
                        acc += float(transformed[ap + k]) * float(coefficients[bp + k]);
                    moments[cp] = half(half_rte(acc));
                }
        }
    for (uint i = 0; i < SpanC; ++i) write_lane(i, x0, y, co);
}
#else
[shader("compute")]
[numthreads(32, 1, 1)]
void main(uint3 group : SV_GroupID, uint thread : SV_GroupIndex) {
    uint x0, y, co;
    if (!tile(group, x0, y, co)) return;
    for (uint i = thread; i < 3u * SpanA; i += Threads) transform_lane(i, x0, y);
    GroupMemoryBarrierWithGroupSync();
    C accum[Planes];
    [unroll]
    for (uint point = 0; point < Planes; ++point) accum[point] = C(half(0));
    for (uint dx = 0; dx < 3; ++dx)
        for (uint slice = 0; slice < Channels / ChunkK; ++slice) {
            for (uint i = thread; i < Planes * SpanB; i += Threads) load_weight(i, dx, slice, co);
            GroupMemoryBarrierWithGroupSync();
            [unroll]
            for (uint point = 0; point < Planes; ++point) {
                const A a = A.Load<CoopMatMatrixLayout.RowMajor>(transformed,
                    (dx * Planes + point) * SpanA + slice * ChunkK, Channels);
                const B b = B.Load<CoopMatMatrixLayout.ColumnMajor>(coefficients, point * SpanB, ChunkK);
                accum[point] = coopMatMulAdd<half, false>(a, b, accum[point]);
            }
            GroupMemoryBarrierWithGroupSync();
        }
    [unroll]
    for (uint point = 0; point < Planes; ++point)
        accum[point].Store<CoopMatMatrixLayout.RowMajor>(moments, point * SpanC, ColsN);
    GroupMemoryBarrierWithGroupSync();
    for (uint i = thread; i < SpanC; i += Threads) write_lane(i, x0, y, co);
}
#endif
