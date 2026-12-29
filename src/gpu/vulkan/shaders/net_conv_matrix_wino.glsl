// 3 × 3 Conv with stride 1 through Winograd F(4×W, 3×3) and cooperative matrices: the tiles and their points
// are those of net_wino_tiles.glsl.
//
// A group covers BATCH rows of 16 tiles and every output channel, or its share of them where TEAMS groups cover the
// same tiles: one subgroup of 32 per 16 of them. It works in three stages, one pair of row points each. The invocations transform the input of these two row points by
// every column point, in float16, into shared memory: matrices of 16 input channels by 16 tiles, tile after
// tile. Then each subgroup multiplies its 16 × 16 tiles of weights by them, read in the order of use, and adds
// the result to its output pixels, which stay in registers until the activation. Each lane then has eight
// channels of a tile (net_matrix_columns.glsl), which it writes to the tensor at once; on a layout without packs,
// after a DepthToSpace or with something else of its own for each channel, value by value.
//
// With GATE, the outputs v of the Conv go through shared memory by two rows, rounded to float16 like the tensor
// they replace, and the group goes on with the 1 × 1 Conv that ends a block of SPAN: output =
// activation(W1·v + b1) × (v + r), one output row of the tiles at a time. Reference: lower/op_window.cpp (eval_conv).
//
// A dispatch computes the rows of net_band.glsl, from the first of which its tiles start: those of an image, or
// those of a wave (net/waves.h), whose tensors may keep their rows in rings.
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
layout(constant_id = 35) const uint COLUMNS_HELD = 0;  // 1: net_matrix_columns.glsl
// 1: every invocation has one pack, and shared memory holds one row point at a time. Half as much of it lets a
// Radeon compute unit run twice as many groups.
layout(constant_id = 41) const uint SPLIT = 0;
// Under SPLIT, the parts of the input channels, that take the three stages in turn: a layer that reads more channels
// than it writes has the shared memory and the lanes of one that reads as many.
layout(constant_id = 42) const uint PARTS = 1;
layout(constant_id = 43) const uint TEAMS = 1;  // groups that share the output channels of the same tiles
#include "net_conv_gate.glsl"
#include "net_band.glsl"
// The first row that the group reads, and its place in the input.
uint first_read, first_place;
uint source_row(uint n, uint row) {
  // Beyond the image, any row of the ring.
  const uint place = band_place(first_place + min(row, HIN - 1u) - first_read, band.src[0].rows);
  return n * HIN + min(min(place, band.src[0].rows - 1u), HIN - 1u);
}
#define KIRARI_SOURCE_ROW(n, row) source_row(n, row)
// The rows below those that the last output row reads: a wave has not written them yet, and what is there would only
// cancel out if it were as small as an image.
#define KIRARI_SOURCE_END min(HIN, band.to + 2u - PT)
#include "net_wino_tiles.glsl"

const uint TILES = 16u;                    // tiles of a matrix, side by side
const uint WIDTH = TILES * TILE_W;         // output columns of a group
const uint KT = (CIN + 15u) / 16u;         // tiles of 16 input channels
const uint PART_KT = KT / PARTS;           // of a part
const uint CQ = 2u * PART_KT;              // packs of eight input channels of a part
const uint NT = (COUT + 15u) / 16u;        // tiles of 16 output channels
const uint GROUP_NT = NT / TEAMS;          // of the group, one for each of its subgroups
const uint UNITS = BATCH * TILES * CQ;     // packs to transform per stage
const uint TURNS = (UNITS + gl_WorkGroupSize.x - 1u) / gl_WorkGroupSize.x;
const uint MATRIX_Q = 64u;                 // uvec2 of a float16 matrix
const uint STAGE_Q = BATCH * PART_KT * POINTS / (1u + SPLIT) * MATRIX_Q;
const uint GATE_ROWS = 2u;                 // output rows of v in shared memory at a time
const uint OUTPUT_Q = (GATE == 1u ? GATE_ROWS * TILE_W : 1u) * GROUP_NT * MATRIX_Q;
const uint BIAS_ROW = (1u + GATE) * NT * 16u;

// Under SPLIT, the last two stages read the same rows of the input once: the first one keeps in registers what the other
// takes from them. Sums in float, or more channels, leave no room for it.
#ifdef KIRARI_MATRIX_ACC16
const bool ONCE = SPLIT == 1u && PARTS == 1u && CIN <= 128u;
#else
const bool ONCE = false;
#endif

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
// And by four neighbours of a row of a plane (PLANES).
layout(std430, binding = 5) writeonly buffer Dst2 { uvec2 v[]; } dst2;

// The transformed input of a stage, then v (GATE) or the outputs on their way to the lanes.
shared uvec2 scratch[STAGE_Q > OUTPUT_Q ? STAGE_Q : OUTPUT_Q];

#define MATRIX_SCRATCH
#include "net_matrix_columns.glsl"

// The first tile of output channels of the group, and that of the subgroup.
uint first_tile() { return gl_WorkGroupID.z % TEAMS * GROUP_NT; }
uint own_tile() { return first_tile() + MATRIX_GROUP; }
// The first output row of the group.
uint first_row() { return band.from + min(gl_WorkGroupID.y, HOUT) * BATCH * TILE_H; }

// --- Input ---

// One turn of a stage: eight channels q of tile t of the tile row b, its points written to scratch.
void transform(const bool ends, uint stage, uint n, uint b, uint t, uint q, const bool inside) {
  const uint x0 = min(gl_WorkGroupID.x, WOUT) * WIDTH + t * TILE_W - PL;
  const uint y0 = first_row() + b * TILE_H - PT;
  transform_tile(ends, stage, n, x0, y0, q, inside);
  [[unroll]] for (uint u = 0u; u < 2u; ++u) {
    [[unroll]] for (uint p = 0u; p < COLUMN_POINTS; ++p) {
      const uint matrix = (b * KT + q / 2u) * POINTS + u * COLUMN_POINTS + p;
      put_line(matrix * MATRIX_Q, t * 2u + q % 2u, transformed[u][p]);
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

// SPLIT: the row point u of the stage, from transformed to scratch.
void store_split(uint u) {
  const uint i = gl_LocalInvocationIndex, t = i / CQ % TILES, q = i % CQ;
  if (i >= UNITS) return;
  [[unroll]] for (uint p = 0u; p < COLUMN_POINTS; ++p)
    put_line(((q / 2u) * COLUMN_POINTS + p) * MATRIX_Q, t * 2u + q % 2u, transformed[u][p]);
}
void transform_split(const bool ends, uint stage, uint n, uint part, const bool inside) {
  const uint i = gl_LocalInvocationIndex;
  transform_rows(ends, stage, n, min(gl_WorkGroupID.x, WOUT) * WIDTH + i / CQ % TILES * TILE_W - PL, first_row() - PT,
                 part * CQ + i % CQ, inside, ONCE && !ends);
}

// --- Products ---

// The products of a point (row point u of the stage, column point p), over the input channels of a part.
void point_products(uint stage, uint u, uint p, uint part, out MatrixSums s[BATCH]) {
  const uint point = u * COLUMN_POINTS + p;
  [[unroll]] for (uint b = 0u; b < BATCH; ++b) s[b] = matrix_sums(0.0);
  KIRARI_PRODUCTS_LOOP for (uint k = 0u; k < PART_KT; ++k) {
    const MatrixWeights w =
        matrix_weights(((stage * POINTS + point) * KT + part * PART_KT + k) * NT + own_tile());
    [[unroll]] for (uint b = 0u; b < BATCH; ++b) {
      const MatrixValues x = matrix_values((SPLIT == 1u ? k * COLUMN_POINTS + p : (b * KT + k) * POINTS + point) * MATRIX_Q);
      s[b] = matrix_multiply_add(w, x, s[b]);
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
void row_columns(uint stage, uint u, uint part, out MatrixSums z[MAX_W][BATCH]) {
  [[unroll]] for (uint pair = 0u; pair < COLUMN_POINTS / 2u; ++pair) {
    MatrixSums m[2][BATCH];
    [[unroll]] for (uint i = 0u; i < 2u; ++i) point_products(stage, u, 2u * pair + i, part, m[i]);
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

// The channels of the tensor: those of a phase, where a DepthToSpace of 2 in DCR order takes them for a pixel.
const uint PHASES = SPACE == 2u && SPACE_CRD == 0u ? 4u : 1u;
const uint PHASE_PACKS = COUT / PHASES / 8u;

// Are the outputs of a lane a pack of the tensor: sixteen defined channels that follow each other in it, without
// anything that depends on the channel, and with those of the residual, if there is one, side by side as well.
// Each condition is a constant of its own: glslang takes a longer one for a branch, which no constant may hold.
const uint SPACE_LEFT = PHASES > 1u ? 1u : SPACE;
const uint CHANNELS_LEFT = COUT % (16u * PHASES);
const uint RESIDUAL_PACKED = RESIDUAL == 0u ? 1u : (PHASES == 1u ? TR * LR : 0u);
const bool PACKED = TY == 1u && LY == 1u && SPACE_LEFT <= 1u && ACT != kActPrelu && CHANNELS_LEFT == 0u &&
                    RESIDUAL_PACKED == 1u;

// Are the outputs the 4 × 4 values of each pixel in the three planes of an image: a subgroup has a plane, and a lane
// two of its rows.
const bool PLANES = TY == 1u && LY == 0u && SPACE == 4u && SPACE_CRD == 1u && RESIDUAL == 0u && ACT == kActNone &&
                    COUT == 48u && N == 1u;

// The matrix of 16 output channels g for a pixel of the tiles: its place in scratch, where v stays (GATE).
uint gate_values(uint pixel, uint g) { return (pixel * NT + g) * MATRIX_Q; }

// Activated and saturated; ReLU is a lower bound.
uint activated(f16vec2 v) {
  if (ACT == kActNone || ACT == kActRelu)
    return packFloat2x16(clamp(v, f16vec2(ACT == kActRelu ? 0.0 : -65504.0), f16vec2(65504.0)));
  return packFloat2x16(saturated_pair(vec2(net_activate(ACT, float(v.x), ALPHA, LO, HI, 0.0),
                                           net_activate(ACT, float(v.y), ALPHA, LO, HI, 0.0)), -65504.0));
}
uvec4 activated(f16vec2 v[4]) {
  return uvec4(activated(v[0]), activated(v[1]), activated(v[2]), activated(v[3]));
}

// The eight outputs v of a lane value by value: row y, column x.
void store_values(f16vec2 v[4], uint n, uint y, uint x) {
  const uint sb = SPACE > 1u ? SPACE : 1u;
  const TDesc yd = TDesc(N, COUT / (sb * sb), HOUT * sb, WOUT * sb, LY, CYP);
  const TDesc rd = TDesc(N, COUT, HOUT, WOUT, LR, CRP);
  for (uint e = 0u; e < 8u; ++e) {
    const uint co = (own_tile() * 2u + MATRIX_HALF) * 8u + e;
    if (co >= COUT) return;
    float value = float(v[e / 2u][e % 2u]);
    if (RESIDUAL == 1u) value += KIRARI_LOAD(res, TR, t_index(rd, n, co, y, x));
    value = net_activate(ACT, value, ALPHA, LO, HI, ACT == kActPrelu ? slope.v[co] : 0.0);
    KIRARI_STORE(dst, TY, t_index_space(yd, sb, SPACE_CRD == 1u, n, co, y, x), value)
  }
}

// The place of a row of the group in a tensor of the output's size.
uint output_row(uint n, uint row, const Rows tensor, uint group_place) {
  return n * HOUT + min(band_place(group_place + row - first_row(), tensor.rows), HOUT - 1u);
}

// The pack v of the lane, for the pixel (row, x) of the image n; line: the place of its row in the output.
void store_pack(f16vec2 v[4], uint n, uint row, uint x, uint line) {
  const uint pack = own_tile() * 2u + MATRIX_HALF;
  if (PHASES > 1u) {
    const uint phase = pack / PHASE_PACKS;
    const uint pixel = ((n * HOUT + row) * 2u + phase / 2u) * 2u * WOUT + 2u * x + phase % 2u;
    dst4.v[pixel * (CYP / 8u) + pack % PHASE_PACKS] = activated(v);
    return;
  }
  if (RESIDUAL == 1u) {
    const uvec4 other = res4.v[((n * HOUT + row) * WOUT + x) * (CRP / 8u) + pack];
    [[unroll]] for (uint k = 0u; k < 4u; ++k) v[k] += unpackFloat2x16(other[k]);
  }
  dst4.v[(line + x) * (CYP / 8u) + pack] = activated(v);
}

void store_outputs(uint n, uint x0, MatrixSums y[TILE_H][MAX_W][BATCH]) {
  const uint own_first = first_tile() * 16u;
  vec2 own_bias[4];
  lane_bias(own_first, own_bias);
  const uint place = band_row(first_row(), band.dst);
  [[unroll]] for (uint r = 0u; r < BATCH * TILE_H; ++r) {
    const uint row = first_row() + r;
    if (row >= band.to) continue;
    const uint line = output_row(n, row, band.dst, place) * WOUT;
    [[unroll]] for (uint c = 0u; c < TILE_W; ++c) {
      f16vec2 v[4];
      lane_outputs(y[r % TILE_H][c][r / TILE_H], own_bias, own_first, BIAS_ROW, MATRIX_GROUP * MATRIX_Q, v);
      const uint x = x0 + MATRIX_PIXEL * TILE_W + c;
      if (x < WOUT) {
        if (PACKED) {
          store_pack(v, n, row, x, line);
        } else if (PLANES) {
          const uint first = (own_tile() * HOUT + row) * 4u + MATRIX_HALF * 2u;
          const uvec4 two = activated(v);
          dst2.v[first * WOUT + x] = two.xy;
          dst2.v[(first + 1u) * WOUT + x] = two.zw;
        } else {
          store_values(v, n, row, x);
        }
      }
#ifndef KIRARI_MATRIX_EMULATED
      // Every lane has read its own: the next matrix takes their place.
      if (COLUMNS_HELD == 0u) subgroupBarrier();
#endif
    }
  }
}

// --- Gate ---

// The gated outputs of row r of the tiles, whose v every subgroup finds in scratch. A lane reads r and writes the
// output at the same place: they may be the same rows of the same tensor.
void store_gated(uint n, uint r, uint x0, uint res_place, uint dst_place, vec2 own_bias[4], MatrixWeights w[NT]) {
  MatrixSums s[MAX_W];
  uvec4 v[MAX_W];
  [[unroll]] for (uint c = 0u; c < TILE_W; ++c) {
    const uint pixel = r % GATE_ROWS * TILE_W + c;
    s[c] = matrix_sums(0.0);
    KIRARI_PRODUCTS_LOOP for (uint k = 0u; k < NT; ++k)
      s[c] = matrix_multiply_add(w[k], matrix_values(gate_values(pixel, k)), s[c]);
    v[c] = get_line(gate_values(pixel, MATRIX_GROUP), MATRIX_LINE);
  }
  // Every subgroup has read the v of this row: the sums take their place.
  if (COLUMNS_HELD == 0u) barrier();
  const uint row = first_row() + r;
  [[unroll]] for (uint c = 0u; c < TILE_W; ++c) {
    f16vec2 sums[4];
    lane_outputs(s[c], own_bias, NT * 16u, BIAS_ROW, gate_values(r % GATE_ROWS * TILE_W + c, MATRIX_GROUP), sums);
    const uint x = x0 + MATRIX_PIXEL * TILE_W + c;
    if (row >= band.to || x >= WOUT) continue;
    // A tensor written in place in a channel Concat has the pixel stride of the Concat.
    const uint pack = MATRIX_GROUP * 2u + MATRIX_HALF;
    const uvec4 other = res4.v[(output_row(n, row, band.src[1], res_place) * WOUT + x) * (CRP / 8u) + pack];
    uvec4 gated;
    [[unroll]] for (uint k = 0u; k < 4u; ++k) {
      const vec2 inputs = vec2(unpackFloat2x16(v[c][k])) + vec2(unpackFloat2x16(other[k]));
      gated[k] = packFloat2x16(saturated_pair(gate_factors(sums[k]) * inputs, -65504.0));
    }
    dst4.v[(output_row(n, row, band.dst, dst_place) * WOUT + x) * (CYP / 8u) + pack] = gated;
  }
}

void store_block(uint n, uint x0, MatrixSums y[TILE_H][MAX_W][BATCH]) {
  vec2 own_bias[4], gate_bias[4];
  lane_bias(0u, own_bias);
  lane_bias(NT * 16u, gate_bias);
  MatrixWeights w[NT];
  [[unroll]] for (uint k = 0u; k < NT; ++k) w[k] = matrix_weights((3u * POINTS * KT + k) * NT + MATRIX_GROUP);
  const uint res_place = band_row(first_row(), band.src[1]);
  const uint dst_place = band_row(first_row(), band.dst);
  [[unroll]] for (uint part = 0u; part < BATCH * TILE_H / GATE_ROWS; ++part) {
    if (part > 0u) barrier();
    [[unroll]] for (uint i = 0u; i < GATE_ROWS; ++i) {
      const uint r = part * GATE_ROWS + i;
      [[unroll]] for (uint c = 0u; c < TILE_W; ++c) {
        const uint at = gate_values(r % GATE_ROWS * TILE_W + c, MATRIX_GROUP);
        f16vec2 v[4];
        lane_outputs(y[r % TILE_H][c][r / TILE_H], own_bias, 0u, BIAS_ROW, at, v);
        put_line(at, MATRIX_LINE, activated(v));
      }
    }
    barrier();
    [[dont_unroll]] for (uint i = 0u; i < GATE_ROWS; ++i)
      store_gated(n, part * GATE_ROWS + i, x0, res_place, dst_place, gate_bias, w);
  }
}

// --- Stages ---

// A stage of a part of the input channels: its transform, its products, their share of the output pixels
// y[row][column][tile row]. ends: stage 0.
void run_stage(const bool ends, uint stage, uint n, uint part, bool inside, inout MatrixSums y[TILE_H][MAX_W][BATCH]) {
  // Each case with its own transform: values that both would hand over cost a register move each.
  if (SPLIT == 1u) {
    if (ONCE && stage == 2u) risen = later;
    else if (inside) transform_split(ends, stage, n, part, true);
    else transform_split(ends, stage, n, part, false);
    transform_columns();
    store_split(0u);
  } else if (inside) {
    transform_all(ends, stage, n, true);
  } else {
    transform_all(ends, stage, n, false);
  }
  barrier();
  MatrixSums z[2][MAX_W][BATCH];
  if (SPLIT == 1u) {
    row_columns(stage, 0u, part, z[0]);
    barrier();
    store_split(1u);
    barrier();
    row_columns(stage, 1u, part, z[1]);
  } else [[dont_unroll]] for (uint u = 0u; u < 2u; ++u) {
    z[0] = z[1];
    row_columns(stage, u, part, z[1]);
  }
  [[unroll]] for (uint c = 0u; c < TILE_W; ++c) {
    [[unroll]] for (uint b = 0u; b < BATCH; ++b) {
      if (ends && PARTS > 1u) {
        // On top of the parts before.
        y[0][c][b] = matrix_plus(y[0][c][b], z[0][c][b]);
        y[3][c][b] = matrix_plus(y[3][c][b], z[1][c][b]);
      } else {
        rebuild_pair(ends, stage, z[0][c][b], z[1][c][b], y[0][c][b], y[1][c][b], y[2][c][b], y[3][c][b]);
      }
    }
  }
}

void run_part(uint n, uint part, bool inside, inout MatrixSums y[TILE_H][MAX_W][BATCH]) {
  run_stage(true, 0u, n, part, inside, y);
  if (ONCE) {
    barrier();
    run_stage(false, 1u, n, part, inside, y);
    barrier();
    run_stage(false, 2u, n, part, inside, y);
    return;
  }
  [[dont_unroll]] for (uint stage = 1u; stage < 3u; ++stage) {
    barrier();
    run_stage(false, stage, n, part, inside, y);
  }
}

void main() {
  const uint n = min(gl_WorkGroupID.z / TEAMS, N - 1u);
  const uint x0 = min(gl_WorkGroupID.x, WOUT) * WIDTH;
  const uint y0 = first_row();
  first_read = max(y0, PT) - PT;
  first_place = band_row(first_read, band.src[0]);
  const bool inside =
      x0 >= PL && x0 + WIDTH + 2u - PL <= WIN && y0 >= PT && y0 + BATCH * TILE_H + 2u - PT <= KIRARI_SOURCE_END;
  MatrixSums y[TILE_H][MAX_W][BATCH];
  if (PARTS == 1u) {
    run_part(n, 0u, inside, y);
  } else {
    [[unroll]] for (uint r = 0u; r < TILE_H; ++r)
      [[unroll]] for (uint c = 0u; c < TILE_W; ++c)
        [[unroll]] for (uint b = 0u; b < BATCH; ++b) y[r][c][b] = matrix_sums(0.0);
    [[dont_unroll]] for (uint part = 0u; part < PARTS; ++part) {
      if (part > 0u) barrier();
      run_part(n, part, inside, y);
    }
  }
  // Every subgroup has read the last stage: scratch serves again.
  if (GATE == 1u || COLUMNS_HELD == 0u) barrier();
  if (GATE == 1u) {
    store_block(n, x0, y);
  } else {
    store_outputs(n, x0, y);
  }
}
