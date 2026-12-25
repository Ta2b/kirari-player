// 3 × 3 Conv with stride 1 through Winograd F(4×W, 3×3) and cooperative matrices: the tiles and their points
// are those of net_wino_tiles.glsl.
//
// A group covers BATCH rows of 16 tiles and every output channel: one subgroup of 32 per 16 of them. It works
// in three stages, one pair of row points each. The invocations transform the input of these two row points by
// every column point, in float16, into shared memory: matrices of 16 tiles by 16 input channels, whose rows
// follow each other. Then each subgroup multiplies them by its 16 × 16 tiles of weights, read in the order of
// use, and adds the result to its output pixels, which stay in registers until the activation. A matrix of 16
// tiles by 16 channels is written with one store; at the right-hand edge, after a DepthToSpace or in another
// layout, it goes through shared memory, value by value.
//
// With GATE, the outputs v of the Conv stay in shared memory, rounded to float16 like the tensor they replace,
// and the group goes on with the 1 × 1 Conv that ends a block of SPAN: output = activation(W1·v + b1) × (v +
// r), one output row of the tiles at a time. Reference: lower/op_window.cpp (eval_conv).
#include "net_tensor.glsl"
#include "net_activation.glsl"
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#ifndef KIRARI_MATRIX_EMULATED
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#endif

layout(local_size_x_id = 31) in;

#include "net_conv_shape.glsl"
#define KIRARI_ENTRY_HALVES
#include "net_conv_entry.glsl"
layout(constant_id = 30) const uint TILE_W = 2;     // output columns of a tile, 2 or 4
layout(constant_id = 32) const uint BATCH = 1;      // rows of 16 tiles per group
layout(constant_id = 33) const uint SPACE = 0;      // fused DepthToSpace: blocks of SPACE × SPACE
layout(constant_id = 34) const uint SPACE_CRD = 0;  // 1: CRD order, 0: DCR
layout(constant_id = 35) const uint B_COLS = 0;     // 1: weight tiles stored in columns
#include "net_conv_gate.glsl"
#include "net_wino_tiles.glsl"

const uint TILES = 16u;                    // tiles of a matrix, side by side
const uint WIDTH = TILES * TILE_W;         // output columns of a group
const uint KT = (CIN + 15u) / 16u;         // tiles of 16 input channels
const uint CQ = 2u * KT;                   // packs of eight input channels
const uint NT = (COUT + 15u) / 16u;        // tiles of 16 output channels: subgroups of the group
const uint UNITS = BATCH * TILES * CQ;     // packs to transform per stage
const uint TURNS = (UNITS + gl_WorkGroupSize.x - 1u) / gl_WorkGroupSize.x;
const uint MATRIX_Q = 32u;                 // uvec4 of a float16 matrix
const uint OWN_Q = 64u;                    // uvec4 of a float matrix, one per subgroup
const uint STAGE_Q = BATCH * KT * POINTS * MATRIX_Q;
const uint OUTPUT_Q = GATE == 1u ? BATCH * TILE_H * TILE_W * NT * MATRIX_Q : NT * OWN_Q;
const uint BIAS_ROW = (1u + GATE) * NT * 16u;

// The transformed weights, then the tiles of W1: [input channels / 16][output channels / 16].
layout(std430, binding = 1) readonly buffer Weights { float16_t v[]; } weights;
// 16 identical rows: the bias of the Conv, padded to NT × 16, then b1.
layout(std430, binding = 2) readonly buffer Bias { float v[]; } bias;
layout(std430, binding = 3) readonly buffer Slope { float v[]; } slope;
KIRARI_NET_BUFFER(4, res, readonly)
KIRARI_NET_BUFFER(5, dst, writeonly)
// The same by eight channels (GATE).
layout(std430, binding = 4) readonly buffer Res4 { uvec4 v[]; } res4;
layout(std430, binding = 5) writeonly buffer Dst4 { uvec4 v[]; } dst4;

// The transformed input of a stage, then v (GATE) or the outputs that no matrix store writes, in float.
shared uvec4 scratch[STAGE_Q > OUTPUT_Q ? STAGE_Q : OUTPUT_Q];

#include "net_matrix.glsl"

// --- Input ---

// One turn of a stage: eight channels q of tile t of the tile row b, its points written to scratch.
void transform(const bool ends, uint stage, uint n, uint b, uint t, uint q, const bool inside) {
  const uint x0 = min(gl_WorkGroupID.x, WOUT) * WIDTH + t * TILE_W - PL;
  const uint y0 = (min(gl_WorkGroupID.y, HOUT) * BATCH + b) * TILE_H - PT;
  transform_tile(ends, stage, n, x0, y0, q, inside);
  [[unroll]] for (uint u = 0u; u < 2u; ++u) {
    [[unroll]] for (uint p = 0u; p < COLUMN_POINTS; ++p) {
      const uint matrix = (b * KT + q / 2u) * POINTS + u * COLUMN_POINTS + p;
      scratch[matrix * MATRIX_Q + t * 2u + q % 2u] = transformed[u][p];
    }
  }
}

void transform_all(const bool ends, uint stage, uint n, const bool inside) {
  [[unroll]] for (uint turn = 0u; turn < TURNS; ++turn) {
    const uint i = turn * gl_WorkGroupSize.x + gl_LocalInvocationIndex;
    // As many units as invocations in a tile row: b is then the turn, the same for all.
    const uint b = gl_WorkGroupSize.x == TILES * CQ ? turn : i / (TILES * CQ);
    if (i < UNITS) transform(ends, stage, n, b, i / CQ % TILES, i % CQ, inside);
  }
}

// --- Products ---

// The products of a point (row point u of the stage, column point p), over every input channel.
void point_products(uint stage, uint u, uint p, out MatrixSums s[BATCH]) {
  const uint point = u * COLUMN_POINTS + p;
  [[unroll]] for (uint b = 0u; b < BATCH; ++b) s[b] = matrix_sums(0.0);
  KIRARI_PRODUCTS_LOOP for (uint k = 0u; k < KT; ++k) {
    const MatrixWeights w = matrix_weights(((stage * POINTS + point) * KT + k) * NT + MATRIX_GROUP);
    [[unroll]] for (uint b = 0u; b < BATCH; ++b) {
      const MatrixInput a = matrix_input(((b * KT + k) * POINTS + point) * MATRIX_Q);
      s[b] = matrix_multiply_add(a, w, s[b]);
    }
  }
}

// The part of a pair of points in the four values that they rebuild, from their products first and second: the
// sum over the points of the k-th power of the point times its products. ends: the points 0 and ∞, pair 0, give
// the first and the last value and set the others to zero.
void rebuild_pair(const bool ends, uint pair, MatrixSums first, MatrixSums second, inout MatrixSums y0,
                  inout MatrixSums y1, inout MatrixSums y2, inout MatrixSums y3) {
  if (ends) {
    y0 = first;
    y1 = y2 = matrix_sums(0.0);
    y3 = second;
    return;
  }
  const float a = pair_point(pair);
  const MatrixSums even = matrix_plus(first, second);
  const MatrixSums odd = matrix_minus(first, second);
  y0 = matrix_plus(y0, even);
  y1 = matrix_plus(y1, matrix_scaled(odd, a));
  y2 = matrix_plus(y2, matrix_scaled(even, pair_square(pair)));
  y3 = matrix_plus(y3, matrix_scaled(odd, a * pair_square(pair)));
}

// The output columns of row point u.
void row_columns(uint stage, uint u, out MatrixSums z[MAX_W][BATCH]) {
  [[unroll]] for (uint pair = 0u; pair < COLUMN_POINTS / 2u; ++pair) {
    MatrixSums m[2][BATCH];
    [[unroll]] for (uint i = 0u; i < 2u; ++i) point_products(stage, u, 2u * pair + i, m[i]);
    [[unroll]] for (uint b = 0u; b < BATCH; ++b) {
      if (TILE_W == 4u) {
        rebuild_pair(pair == 0u, pair, m[0][b], m[1][b], z[0][b], z[1][b], z[2][b], z[3][b]);
      } else if (pair == 0u) {
        z[0][b] = m[0][b];
        z[1][b] = m[1][b];
      } else {
        z[0][b] = matrix_plus(z[0][b], matrix_plus(m[0][b], m[1][b]));
        z[1][b] = matrix_plus(z[1][b], matrix_minus(m[0][b], m[1][b]));
      }
    }
  }
}

// --- Epilogue ---

// Can a matrix of outputs be written whole: 16 defined channels, without anything that depends on the channel
// or on another tensor.
const bool WHOLE = TY == 1u && LY == 1u && SPACE <= 1u && RESIDUAL == 0u && ACT != kActPrelu &&
                   COUT % 16u == 0u;

// The outputs of the Conv, bias added, activated; ReLU is a lower bound.
MatrixHalves conv_outputs(MatrixSums sums) {
  const MatrixFloats f = matrix_floats(sums);
  MatrixFloats base;
  MATRIX_LOAD(base, bias.v, MATRIX_GROUP * 16u, BIAS_ROW)
  const bool simple = ACT == kActNone || ACT == kActRelu;
  MatrixHalves h;
  [[unroll]] for (uint e = 0u; e < MATRIX_VALUES(h); e += 2u) {
    vec2 v = vec2(MATRIX_VALUE(f, e) + MATRIX_VALUE(base, e), MATRIX_VALUE(f, e + 1u) + MATRIX_VALUE(base, e + 1u));
    if (!simple) v = vec2(net_activate(ACT, v.x, ALPHA, LO, HI, 0.0), net_activate(ACT, v.y, ALPHA, LO, HI, 0.0));
    const f16vec2 pair = saturated_pair(v, ACT == kActRelu ? 0.0 : -65504.0);
    MATRIX_VALUE(h, e) = pair.x;
    MATRIX_VALUE(h, e + 1u) = pair.y;
  }
  return h;
}

// The outputs y of a group that ends before the right-hand edge, a matrix at a time.
void store_whole(uint n, uint x0, uint y0, MatrixSums y[TILE_H][MAX_W][BATCH]) {
  [[unroll]] for (uint b = 0u; b < BATCH; ++b) {
    [[unroll]] for (uint r = 0u; r < TILE_H; ++r) {
      const uint row = y0 + b * TILE_H + r;
      if (row >= HOUT) continue;
      [[unroll]] for (uint c = 0u; c < TILE_W; ++c) {
        const MatrixHalves h = conv_outputs(y[r][c][b]);
        const uint place = (n * HOUT + row) * WOUT + x0 + c;
        MATRIX_STORE(h, dst_h.v, place * CYP + MATRIX_GROUP * 16u, TILE_W * CYP)
      }
    }
  }
}

// The outputs value by value, through the subgroup's part of scratch: row y, columns x, x + TILE_W….
void store_values(MatrixSums sums, uint n, uint y, uint x) {
  const uint own = MATRIX_GROUP * OWN_Q;
  matrix_floats_to_scratch(matrix_floats(sums), own);
  matrix_barrier();
  const uint sb = SPACE > 1u ? SPACE : 1u;
  const TDesc yd = TDesc(N, COUT / (sb * sb), HOUT * sb, WOUT * sb, LY, CYP);
  const TDesc rd = TDesc(N, COUT, HOUT, WOUT, LR, CRP);
  for (uint e = MATRIX_LANE; e < 256u; e += MATRIX_LANES) {
    const uint ox = x + e / 16u * TILE_W;
    const uint co = MATRIX_GROUP * 16u + e % 16u;
    if (ox < WOUT && co < COUT) {
      float v = uintBitsToFloat(scratch[own + e / 4u][e % 4u]) + bias.v[co];
      if (RESIDUAL == 1u) v += KIRARI_LOAD(res, TR, t_index(rd, n, co, y, ox));
      v = net_activate(ACT, v, ALPHA, LO, HI, ACT == kActPrelu ? slope.v[co] : 0.0);
      KIRARI_STORE(dst, TY, t_index_space(yd, sb, SPACE_CRD == 1u, n, co, y, ox), v)
    }
  }
  matrix_barrier();
}

// --- Gate ---

// The matrix of 16 output channels g for a pixel of the tiles: its place in scratch.
uint gate_input(uint pixel, uint g) { return (pixel * NT + g) * MATRIX_Q; }

// W1·v + b1, rounded to float16 like the tensor that it replaces.
MatrixHalves gate_sums(MatrixSums sums) {
  const MatrixFloats f = matrix_floats(sums);
  MatrixFloats base;
  MATRIX_LOAD(base, bias.v, (NT + MATRIX_GROUP) * 16u, BIAS_ROW)
  MatrixHalves h;
  [[unroll]] for (uint e = 0u; e < MATRIX_VALUES(h); ++e)
    MATRIX_VALUE(h, e) = float16_t(MATRIX_VALUE(f, e) + MATRIX_VALUE(base, e));
  return h;
}

// The gated outputs of row r of the tiles, whose v every subgroup finds in scratch. An invocation takes half a
// row of a matrix: eight channels that follow each other in the tensors too.
void store_gated(uint n, uint row, uint r, uint x0, MatrixWeights w[NT]) {
  MatrixSums s[MAX_W];
  uvec4 v[MAX_W];
  [[unroll]] for (uint c = 0u; c < TILE_W; ++c) {
    const uint pixel = r * TILE_W + c;
    s[c] = matrix_sums(0.0);
    KIRARI_PRODUCTS_LOOP for (uint k = 0u; k < NT; ++k)
      s[c] = matrix_multiply_add(matrix_input(gate_input(pixel, k)), w[k], s[c]);
    v[c] = scratch[gate_input(pixel, MATRIX_GROUP) + MATRIX_LANE];
  }
  // Every subgroup has read the v of this row: the sums take their place.
  barrier();
  [[unroll]] for (uint c = 0u; c < TILE_W; ++c) {
    const MatrixHalves h = gate_sums(s[c]);
    matrix_to_scratch(h, gate_input(r * TILE_W + c, MATRIX_GROUP));
  }
  matrix_barrier();
  [[unroll]] for (uint c = 0u; c < TILE_W; ++c) {
    const uint x = x0 + MATRIX_LANE / 2u * TILE_W + c;
    if (row >= HOUT || x >= WOUT) continue;
    const uvec4 sums = scratch[gate_input(r * TILE_W + c, MATRIX_GROUP) + MATRIX_LANE];
    // A tensor written in place in a channel Concat has the pixel stride of the Concat.
    const uint pixel = (n * HOUT + row) * WOUT + x;
    const uint pack = MATRIX_GROUP * 2u + MATRIX_LANE % 2u;
    const uvec4 other = res4.v[pixel * (CRP / 8u) + pack];
    uvec4 gated;
    [[unroll]] for (uint k = 0u; k < 4u; ++k) {
      const vec2 inputs = vec2(unpackFloat2x16(v[c][k])) + vec2(unpackFloat2x16(other[k]));
      gated[k] = packFloat2x16(saturated_pair(gate_factors(unpackFloat2x16(sums[k])) * inputs, -65504.0));
    }
    dst4.v[pixel * (CYP / 8u) + pack] = gated;
  }
}

// --- Stages ---

// A stage: its transform, its products, their part of the output pixels y[row][column][tile row]. ends: stage 0.
void run_stage(const bool ends, uint stage, uint n, bool inside, inout MatrixSums y[TILE_H][MAX_W][BATCH]) {
  // Each case with its own transform: values that both would hand over cost a register move each.
  if (inside) {
    transform_all(ends, stage, n, true);
  } else {
    transform_all(ends, stage, n, false);
  }
  barrier();
  MatrixSums z[2][MAX_W][BATCH];
  [[dont_unroll]] for (uint u = 0u; u < 2u; ++u) {
    z[0] = z[1];
    row_columns(stage, u, z[1]);
  }
  [[unroll]] for (uint c = 0u; c < TILE_W; ++c) {
    [[unroll]] for (uint b = 0u; b < BATCH; ++b)
      rebuild_pair(ends, stage, z[0][c][b], z[1][c][b], y[0][c][b], y[1][c][b], y[2][c][b], y[3][c][b]);
  }
}

void main() {
  const uint n = min(gl_WorkGroupID.z, N - 1u);
  const uint x0 = min(gl_WorkGroupID.x, WOUT) * WIDTH;
  const uint y0 = min(gl_WorkGroupID.y, HOUT) * BATCH * TILE_H;
  const bool inside =
      x0 >= PL && x0 + WIDTH + 2u - PL <= WIN && y0 >= PT && y0 + BATCH * TILE_H + 2u - PT <= HIN;
  MatrixSums y[TILE_H][MAX_W][BATCH];
  run_stage(true, 0u, n, inside, y);
  [[dont_unroll]] for (uint stage = 1u; stage < 3u; ++stage) {
    barrier();
    run_stage(false, stage, n, inside, y);
  }
  const bool whole = WHOLE && x0 + WIDTH <= WOUT;
  // Every subgroup has read the last stage: scratch serves again.
  if (GATE == 1u || !whole) barrier();
  if (GATE == 0u) {
    if (whole) {
      store_whole(n, x0, y0, y);
    } else {
      [[unroll]] for (uint i = 0u; i < BATCH * TILE_H * TILE_W; ++i) {
        const uint row = y0 + i / TILE_W;
        if (row < HOUT) store_values(y[i / TILE_W % TILE_H][i % TILE_W][i / TILE_W / TILE_H], n, row, x0 + i % TILE_W);
      }
    }
    return;
  }
  [[unroll]] for (uint r = 0u; r < BATCH * TILE_H; ++r) {
    [[unroll]] for (uint c = 0u; c < TILE_W; ++c) {
      const MatrixHalves h = conv_outputs(y[r % TILE_H][c][r / TILE_H]);
      matrix_to_scratch(h, gate_input(r * TILE_W + c, MATRIX_GROUP));
    }
  }
  barrier();
  MatrixWeights w[NT];
  [[unroll]] for (uint k = 0u; k < NT; ++k) w[k] = matrix_weights((3u * POINTS * KT + k) * NT + MATRIX_GROUP);
  [[dont_unroll]] for (uint r = 0u; r < BATCH * TILE_H; ++r) store_gated(n, y0 + r, r, x0, w);
}
