// Port des tuiles KHR 16×16×16 de RC11. Les 40 constantes proviennent du dispatch authentifié.
using namespace linalg;

typealias A = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias B = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias C = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;
[[vk::binding(0, 0)]] StructuredBuffer<half> src;
[[vk::binding(1, 0)]] StructuredBuffer<half> weights;
[[vk::binding(2, 0)]] StructuredBuffer<float> bias;
[[vk::binding(4, 0)]] StructuredBuffer<half> residual;
[[vk::binding(5, 0)]] RWStructuredBuffer<half> dst;

static const uint SG = WG / SGS;
static const uint ROWS = SG * TM;
static const uint BM = ROWS * 16;
static const uint HWID = 16 + (KW - 1) * DW;
static const uint HPIX = (ROWS + (KH - 1) * DH) * HWID;
static const uint AP = (HALO ? HPIX : BM) * KC;
static const uint CKP = (CIN + 15) / 16 * 16;
static const uint CSTEPS = CKP / KC;
static const uint TAPS = KH * KW;
static const uint NT = (COUT + 15) / 16;
static const uint NP = NT * 16;
static const uint BP = SHARED_B ? KC * NP : 1;

groupshared half tile_a[2 * AP];
groupshared half tile_b[2 * BP];
groupshared float tile_c[SG * 256];

uint offset(uint c, uint y, uint x, uint channels, uint h, uint w, uint order, uint stride) {
    return order == 0 ? (c * h + y) * w + x : (y * w + x) * stride + c;
}

float activate(float v) {
    if (ACT == 1) return v > 0.0f ? v : 0.0f;
    if (ACT == 2) return v < 0.0f ? v * asfloat(ALPHA_BITS) : v;
    if (ACT == 5) return tanh(clamp(v, -15.0f, 15.0f));
    return v;
}

void stage(uint tid, uint3 group, uint buf, uint chunk, uint tap) {
    for (uint i = tid; i < AP; i += WG) {
        uint row = i / KC;
        uint c = chunk * KC + i % KC;
        uint pixel = group.x * BM + row;
        int y = HALO ? int(group.y * ROWS + row / HWID) - int(PT)
                     : int((pixel / WOUT) * SH + (tap / KW) * DH) - int(PT);
        int x = HALO ? int(group.x * 16 + row % HWID) - int(PL)
                     : int((pixel % WOUT) * SW + (tap % KW) * DW) - int(PL);
        half v = half(0);
        if ((HALO || pixel < HOUT * WOUT) && c < CIN && y >= 0 && y < int(HIN) && x >= 0 && x < int(WIN))
            v = src[(uint(y) * WIN + uint(x)) * CXP + c];
        tile_a[buf * AP + i] = v;
    }
    if (SHARED_B) {
        uint k = tap * CKP + chunk * KC;
        for (uint i = tid; i < BP; i += WG) tile_b[buf * BP + i] = weights[k * NP + i];
    }
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void main(uint3 group : SV_GroupID, uint tid : SV_GroupIndex) {
    uint lane = WaveGetLaneIndex();
    uint sg = WaveReadLaneFirst(tid) / SGS;
    C acc[TM * NT];
    [unroll] for (uint i = 0; i < TM * NT; ++i) {
        acc[i] = C(0.0f);
        if (DIRECT) acc[i] = C.Load<CoopMatMatrixLayout.RowMajor>(bias, (i % NT) * 16, NP);
    }

    uint stages = HALO ? CSTEPS : CSTEPS * TAPS;
    stage(tid, group, 0, 0, 0);
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 0; s < stages; ++s) {
        uint buf = s & 1;
        uint chunk = HALO ? s : s % CSTEPS;
        if (s + 1 < stages) {
            uint next = s + 1;
            stage(tid, group, buf ^ 1, HALO ? next : next % CSTEPS, HALO ? 0 : next / CSTEPS);
        }
        uint tap_begin = HALO ? 0 : s / CSTEPS;
        uint tap_end = HALO ? TAPS : tap_begin + 1;
        for (uint tap = tap_begin; tap < tap_end; ++tap) {
            uint k0 = tap * CKP + chunk * KC;
            [unroll] for (uint k = 0; k < KC; k += 16) {
                A a[TM];
                [unroll] for (uint t = 0; t < TM; ++t) {
                    uint row = sg * TM + t;
                    uint p = HALO ? (row + (tap / KW) * DH) * HWID + (tap % KW) * DW : row * 16;
                    a[t] = A.Load<CoopMatMatrixLayout.RowMajor>(tile_a, buf * AP + p * KC + k, KC);
                }
                [unroll] for (uint j = 0; j < NT; ++j) {
                    B b;
                    if (SHARED_B) b = B.Load<CoopMatMatrixLayout.RowMajor>(tile_b, buf * BP + k * NP + j * 16, NP);
                    else b = B.Load<CoopMatMatrixLayout.RowMajor>(weights, (k0 + k) * NP + j * 16, NP);
                    [unroll] for (uint t = 0; t < TM; ++t)
                        acc[t * NT + j] = coopMatMulAdd<float, false>(a[t], b, acc[t * NT + j]);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll] for (uint t = 0; t < TM; ++t) {
        [unroll] for (uint j = 0; j < NT; ++j) {
            acc[t * NT + j].Store<CoopMatMatrixLayout.RowMajor>(tile_c, sg * 256, 16);
            GroupMemoryBarrierWithGroupSync();
            for (uint i = lane; i < 256; i += SGS) {
                uint row = sg * TM + t;
                uint pix = group.x * BM + row * 16 + i / 16;
                uint y = HALO ? group.y * ROWS + row : pix / WOUT;
                uint x = HALO ? group.x * 16 + i / 16 : pix % WOUT;
                uint co = j * 16 + i % 16;
                if (y >= HOUT || x >= WOUT || co >= COUT) continue;
                float v = tile_c[sg * 256 + i];
                if (!DIRECT) v += bias[co];
                if (RESIDUAL == 1) v += float(residual[offset(co, y, x, COUT, HOUT, WOUT, LR, CRP)]);
                v = activate(v);
                if (RESIDUAL == 2) {
                    float input_value = float(src[(y * WIN + x) * CXP + co]);
                    v *= input_value + float(residual[offset(co, y, x, COUT, HOUT, WOUT, LR, CRP)]);
                }
                uint scale = max(1, SPACE);
                uint channels = COUT / (scale * scale);
                uint cell = SPACE_CRD ? co % (scale * scale) : co / channels;
                uint ch = SPACE_CRD ? co / (scale * scale) : co % channels;
                uint output_index = offset(ch, y * scale + cell / scale, x * scale + cell % scale,
                                           channels, HOUT * scale, WOUT * scale, LY, CYP);
                dst[output_index] = half(isnan(v) ? v : clamp(v, -65504.0f, 65504.0f));
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
}
