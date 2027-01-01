// 3 × 3 Conv with stride 1 through Winograd F(4×W, 3×3), one tile per lane, for cards without cooperative
// matrices: the tiles and their points are those of net_wino_tiles.glsl. A subgroup computes LANES tiles, in
// rows of 16, for OUTS output channels. All its lanes then need the same weights, each for its own inputs: an
// AMD or an Intel card reads them once per subgroup, into the registers that all lanes share, and takes them
// from there within the product itself. A group has a subgroup for every OUTS output channels.
//
// It works in three stages, one pair of row points each. The invocations transform the input of these two row
// points by every column point, in float16, into shared memory. Then each lane multiplies those of its tile by
// the weights, read in the order of use, and adds the result to its output pixels, which stay in registers
// until the activation. PARTS: the input channels taken in as many parts, one after the other, where shared
// memory cannot hold them all.
//
// Products of float16 pairs in float sums (KIRARI_LANE_DOT2, through Valve's extension or, with
// KIRARI_DOT2_GLSL, in ordinary GLSL), or packed float16 products, two output channels at a time
// (KIRARI_LANE_PACKED): these go into float16 sums of a short run of input channels, added up in float. A
// float16 sum of all the channels would lose 3 dB more on SPAN.
//
// With GATE, the group goes on with the 1 × 1 Conv that ends a block of SPAN, one output row of the tiles at a
// time, whose outputs v go through shared memory (net_conv_gate.glsl). Reference: lower/op_window.cpp
// (eval_conv).
#include "net_tensor.glsl"
#include "net_activation.glsl"
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#ifndef KIRARI_LANE_EMULATED
#extension GL_KHR_shader_subgroup_basic : require
#endif
#if defined(KIRARI_LANE_DOT2) && !defined(KIRARI_DOT2_GLSL)
#define KIRARI_LANE_VALVE
#extension GL_EXT_spirv_intrinsics : require
// OpFDot2MixAcc32VALVE, as in net_conv.glsl.
spirv_instruction(extensions = ["SPV_VALVE_mixed_float_dot_product"], capabilities = [6912], id = 6916)
float fdot2_mix(f16vec2 a, f16vec2 b, float acc);
#endif

layout(local_size_x_id = 31) in;

#include "net_conv_shape.glsl"
#define KIRARI_ENTRY_HALVES
#include "net_conv_entry.glsl"
layout(constant_id = 30) const uint TILE_W = 4;     // output columns of a tile, 2 or 4
layout(constant_id = 32) const uint LANES = 32;     // lanes of a subgroup, 16, 32 or 64
layout(constant_id = 33) const uint SPACE = 0;      // fused DepthToSpace: blocks of SPACE × SPACE
layout(constant_id = 34) const uint SPACE_CRD = 0;  // 1: CRD order, 0: DCR
layout(constant_id = 35) const uint PARTS = 1;      // parts of the input channels, a divisor of IN_PACKS / 2
layout(constant_id = 41) const uint OUTS = 8;       // output channels of a lane, 4, 8 or 16
#include "net_conv_gate.glsl"
#include "net_wino_tiles.glsl"

const uint ACROSS = 16u;                    // tiles of a group side by side
const uint DOWN = LANES / ACROSS;           // and one above the other
const uint IN_PACKS = (CIN + 15u) / 16u * 2u;     // packs of eight input channels
const uint PART_PACKS = IN_PACKS / PARTS;         // those of a part
const uint OUT_PACKS = (COUT + 15u) / 16u * 2u;   // packs of eight output channels
const uint SUBGROUPS = OUT_PACKS * 8u / OUTS;     // subgroups of the group
const uint UNITS = LANES * PART_PACKS;            // packs to transform per stage and part
const uint TURNS = (UNITS + gl_WorkGroupSize.x - 1u) / gl_WorkGroupSize.x;
const uint W1 = 3u * POINTS * IN_PACKS * SUBGROUPS;  // place of the gate's weights, in packs
const uint STAGE_Q = POINTS * PART_PACKS * LANES;
const uint GATE_Q = GATE == 1u ? TILE_W * OUT_PACKS * LANES : 1u;

// The transformed weights, then W1: [pack of input channels][subgroup], then those of a lane, OUTS uvec4 of
// float16 pairs.
layout(std430, binding = 1) readonly restrict buffer Weights { uvec4 v[]; } weights;
layout(std430, binding = 2) readonly restrict buffer Bias { float v[]; } bias;  // of the Conv, by OUT_PACKS, then b1
layout(std430, binding = 3) readonly restrict buffer Slope { float v[]; } slope;
KIRARI_NET_BUFFER(4, res, readonly)
KIRARI_NET_BUFFER(5, dst, writeonly)
// The same by eight channels, or by four.
layout(std430, binding = 4) readonly buffer Res4 { uvec4 v[]; } res4;
layout(std430, binding = 5) writeonly buffer Dst4 { uvec4 v[]; } dst4;
layout(std430, binding = 5) writeonly buffer Dst2 { uvec2 v[]; } dst2;

// The transformed input of a stage, then v (GATE): eight channels per uvec4.
shared uvec4 scratch[STAGE_Q > GATE_Q ? STAGE_Q : GATE_Q];

#ifdef KIRARI_LANE_EMULATED
// The same lanes whatever the subgroups of the device: the parity tests on a CPU driver, which would take
// minutes to compile the products written out.
#define KIRARI_LANE (gl_LocalInvocationIndex % LANES)
#define KIRARI_SUBGROUP (gl_LocalInvocationIndex / LANES)
#define KIRARI_WRITTEN_OUT [[dont_unroll]]
#else
#define KIRARI_LANE gl_SubgroupInvocationID
#define KIRARI_SUBGROUP gl_SubgroupID
#define KIRARI_WRITTEN_OUT [[unroll]]
#endif

// --- Sums ---

const uint MAX_OUTS = 16u;
#ifdef KIRARI_LANE_PACKED
#define KIRARI_SUM vec2  // two output channels
const uint SUM_OUTS = 2u;
const uint INPUTS = 8u;  // of a pack, a channel each: weights of [input channel][pair of outputs]
#else
#define KIRARI_SUM float
const uint SUM_OUTS = 1u;
const uint INPUTS = 4u;  // of a pack, a pair of channels each: weights of [pair of input channels][output]
#endif
const uint SUMS = OUTS / SUM_OUTS;  // of an output pixel, for the outputs of a lane
const uint MAX_SUMS = MAX_OUTS / SUM_OUTS;

KIRARI_SUM sums[MAX_W][MAX_SUMS];               // of products: a pair of points, or the gate's columns
KIRARI_SUM point_columns[2][MAX_W][MAX_SUMS];   // the output columns of the two row points of a stage
KIRARI_SUM pixels[TILE_H][MAX_W][MAX_SUMS];     // the output pixels of the lane's tile

// Packs of eight input channels per turn of a loop over the products.
#ifdef KIRARI_LANE_PACKED
const uint TURN_PACKS = 2u;     // a run: 16 products in each float16 sum
const uint GATE_TURN_PACKS = TURN_PACKS;
f16vec2 runs[MAX_W][MAX_SUMS];  // those sums, one for each of sums
#else
const uint TURN_PACKS = OUTS == 16u ? 1u : 2u;
const uint GATE_TURN_PACKS = 1u;
#endif

// Before and after the products of a turn into sums[r].
void open_run(uint r) {
#ifdef KIRARI_LANE_PACKED
  [[unroll]] for (uint e = 0u; e < SUMS; ++e) runs[r][e] = f16vec2(0.0);
#endif
}
void close_run(uint r) {
#ifdef KIRARI_LANE_PACKED
  [[unroll]] for (uint e = 0u; e < SUMS; ++e) sums[r][e] += vec2(runs[r][e]);
#endif
}

// Adds to sums[r] the products of input i of the pack x by the weights of the pack w.
void add_products(uint i, uvec4 x, uint w, uint r) {
#ifdef KIRARI_LANE_PACKED
  const f16vec2 pair = unpackFloat2x16(x[i / 2u]);
  const f16vec2 twice = i % 2u == 0u ? pair.xx : pair.yy;
#else
  const f16vec2 pair = unpackFloat2x16(x[i]);
#endif
  KIRARI_WRITTEN_OUT for (uint e = 0u; e < SUMS; ++e) {
    const uint at = i * SUMS + e;
    const f16vec2 y = unpackFloat2x16(weights.v[w * OUTS + at / 4u][at % 4u]);
#if defined(KIRARI_LANE_PACKED)
    runs[r][e] = fma(twice, y, runs[r][e]);
#elif defined(KIRARI_LANE_VALVE)
    sums[r][e] = fdot2_mix(pair, y, sums[r][e]);
#else
    sums[r][e] = fma(float(pair.x), float(y.x), fma(float(pair.y), float(y.y), sums[r][e]));
#endif
  }
}

// The output channels 2k and 2k + 1 of a lane, in its sums s.
#ifdef KIRARI_LANE_PACKED
#define KIRARI_OUTPUT_PAIR(s, k) s[k]
#else
#define KIRARI_OUTPUT_PAIR(s, k) vec2(s[2u * (k)], s[2u * (k) + 1u])
#endif

// The part of a pair of points in the four values that they rebuild, from their products first and second: the
// sum over the points of the k-th power of the point times its products. ends: the points 0 and ∞, pair 0, give
// the first and the last value; fresh: and set the others to zero, nothing having been added before them.
void rebuild_pair(const bool ends, uint pair, const bool fresh, KIRARI_SUM first, KIRARI_SUM second,
                  inout KIRARI_SUM y0, inout KIRARI_SUM y1, inout KIRARI_SUM y2, inout KIRARI_SUM y3) {
  if (ends) {
    y0 = fresh ? first : y0 + first;
    y3 = fresh ? second : y3 + second;
    if (fresh) y1 = y2 = KIRARI_SUM(0.0);
    return;
  }
  const KIRARI_SUM even = first + second;
  const KIRARI_SUM odd = first - second;
  y0 += even;
  y1 = fma(odd, KIRARI_SUM(pair_point(pair)), y1);
  y2 = fma(even, KIRARI_SUM(pair_square(pair)), y2);
  y3 = fma(odd, KIRARI_SUM(pair_point(pair) * pair_square(pair)), y3);
}

// --- Input ---

// The place in scratch of the pack q of tile t at a point of the stage.
uint stage_place(uint point, uint q, uint t) { return (point * PART_PACKS + q) * LANES + t; }

void transform(const bool ends, uint stage, uint part, uint n, uint t, uint q, const bool inside) {
  const uint x0 = (min(gl_WorkGroupID.x, WOUT) * ACROSS + t % ACROSS) * TILE_W - PL;
  // The last term is zero, which a compiler does not know: the window would otherwise stay in registers from
  // one stage to the next, 27 too many on RDNA 2 (ACO, Mesa 26.3).
  const uint y0 = (min(gl_WorkGroupID.y, HOUT) * DOWN + t / ACROSS) * TILE_H - PT +
                  (3u * part + stage) * (gl_WorkGroupID.z - n);
  transform_tile(ends, stage, n, x0, y0, part * PART_PACKS + q, inside);
  [[unroll]] for (uint u = 0u; u < 2u; ++u) {
    [[unroll]] for (uint p = 0u; p < COLUMN_POINTS; ++p)
      scratch[stage_place(u * COLUMN_POINTS + p, q, t)] = transformed[u][p];
  }
}

void transform_all(const bool ends, uint stage, uint part, uint n, const bool inside) {
  [[unroll]] for (uint turn = 0u; turn < TURNS; ++turn) {
    const uint i = turn * gl_WorkGroupSize.x + gl_LocalInvocationIndex;
    if (i < UNITS) transform(ends, stage, part, n, i / PART_PACKS, i % PART_PACKS, inside);
  }
}

// --- Products ---

// Sets sums[r] to the products of a point (row point u of the stage, column point p), over the input channels
// of a part.
void point_products(uint stage, uint part, uint u, uint p, uint r) {
  const uint point = u * COLUMN_POINTS + p;
  [[unroll]] for (uint e = 0u; e < SUMS; ++e) sums[r][e] = KIRARI_SUM(0.0);
  [[dont_unroll]] for (uint turn = 0u; turn < PART_PACKS; turn += TURN_PACKS) {
    open_run(r);
    [[unroll]] for (uint h = 0u; h < TURN_PACKS; ++h) {
      const uint q = turn + h;
      const uvec4 x = scratch[stage_place(point, q, KIRARI_LANE)];
      const uint w = ((stage * POINTS + point) * IN_PACKS + part * PART_PACKS + q) * SUBGROUPS + KIRARI_SUBGROUP;
      KIRARI_WRITTEN_OUT for (uint i = 0u; i < INPUTS; ++i) add_products(i, x, w, r);
    }
    close_run(r);
  }
}

// Adds the pair of column points to the four output columns of row point u.
void column_pair(uint stage, uint part, uint u, uint pair) {
  point_products(stage, part, u, 2u * pair, 0u);
  point_products(stage, part, u, 2u * pair + 1u, 1u);
  [[unroll]] for (uint e = 0u; e < SUMS; ++e)
    rebuild_pair(pair == 0u, pair, true, sums[0][e], sums[1][e], point_columns[1][0][e],
                 point_columns[1][1][e], point_columns[1][2][e], point_columns[1][3][e]);
}

// Adds column point p, of 0, ∞, 1 and −1, to the two output columns of row point u.
void column_point(uint stage, uint part, uint u, uint p) {
  point_products(stage, part, u, p, 0u);
  [[unroll]] for (uint e = 0u; e < SUMS; ++e) {
    const KIRARI_SUM sum = sums[0][e];
    if (p < 2u) {
      point_columns[1][p][e] = sum;
    } else {
      point_columns[1][0][e] += sum;
      point_columns[1][1][e] += p == 2u ? sum : -sum;
    }
  }
}

// Sets the last output columns to those of row point u. Its column points written out: a loop would read
// registers by an index.
void row_columns(uint stage, uint part, uint u) {
  if (TILE_W == 4u) {
    column_pair(stage, part, u, 0u);
    column_pair(stage, part, u, 1u);
    column_pair(stage, part, u, 2u);
  } else {
    column_point(stage, part, u, 0u);
    column_point(stage, part, u, 1u);
    column_point(stage, part, u, 2u);
    column_point(stage, part, u, 3u);
  }
}

// A stage: its transform, its products, their part of the output pixels. ends: stage 0.
void run_stage(const bool ends, uint stage, uint part, uint n, bool inside) {
  // Each case with its own transform: values that both would hand over cost a register move each.
  if (inside) {
    transform_all(ends, stage, part, n, true);
  } else {
    transform_all(ends, stage, part, n, false);
  }
  barrier();
  [[dont_unroll]] for (uint u = 0u; u < 2u; ++u) {
    [[unroll]] for (uint c = 0u; c < TILE_W; ++c) {
      [[unroll]] for (uint e = 0u; e < SUMS; ++e) point_columns[0][c][e] = point_columns[1][c][e];
    }
    row_columns(stage, part, u);
  }
  [[unroll]] for (uint c = 0u; c < TILE_W; ++c) {
    [[unroll]] for (uint e = 0u; e < SUMS; ++e)
      rebuild_pair(ends, stage, PARTS == 1u, point_columns[0][c][e], point_columns[1][c][e],
                   pixels[0][c][e], pixels[1][c][e], pixels[2][c][e], pixels[3][c][e]);
  }
}

// The three stages for a part of the input channels.
void run_part(uint part, uint n, bool inside) {
  run_stage(true, 0u, part, n, inside);
  [[dont_unroll]] for (uint stage = 1u; stage < 3u; ++stage) {
    barrier();
    run_stage(false, stage, part, n, inside);
  }
}

// --- Epilogue ---

// Are the outputs of a lane written whole: defined channels that follow each other, without anything that
// depends on the channel or on another tensor.
const bool WHOLE =
    TY == 1u && LY == 1u && SPACE <= 1u && RESIDUAL == 0u && ACT != kActPrelu && COUT % OUTS == 0u;

// The outputs 2k and 2k + 1 of a lane at a pixel of its tile, bias added, activated, in float16; ReLU is a
// lower bound.
uint conv_output(uint r, uint c, uint k) {
  const uint co = KIRARI_SUBGROUP * OUTS + 2u * k;
  vec2 v = KIRARI_OUTPUT_PAIR(pixels[r][c], k) + vec2(bias.v[co], bias.v[co + 1u]);
  if (ACT != kActNone && ACT != kActRelu)
    v = vec2(net_activate(ACT, v.x, ALPHA, LO, HI, 0.0), net_activate(ACT, v.y, ALPHA, LO, HI, 0.0));
  return packFloat2x16(saturated_pair(v, ACT == kActRelu ? 0.0 : -65504.0));
}

uint stored[MAX_OUTS / 2u];  // the outputs of a lane at a pixel, for store_whole

// Writes them; whole: every channel of a pack that starts below COUT.
void store_whole(uint pixel) {
  const uint place = pixel * CYP + KIRARI_SUBGROUP * OUTS;
  if (OUTS == 4u) {
    if (KIRARI_SUBGROUP * OUTS < COUT) dst2.v[place / 4u] = uvec2(stored[0], stored[1]);
    return;
  }
  [[unroll]] for (uint g = 0u; g < OUTS / 8u; ++g) {
    if (KIRARI_SUBGROUP * OUTS + g * 8u < COUT)
      dst4.v[place / 8u + g] =
          uvec4(stored[4u * g], stored[4u * g + 1u], stored[4u * g + 2u], stored[4u * g + 3u]);
  }
}

// The outputs of a pixel of the tile value by value: a residual, a DepthToSpace, another layout or type.
void store_values(uint n, uint row, uint x, uint r, uint c) {
  const uint sb = SPACE > 1u ? SPACE : 1u;
  const TDesc yd = TDesc(N, COUT / (sb * sb), HOUT * sb, WOUT * sb, LY, CYP);
  const TDesc rd = TDesc(N, COUT, HOUT, WOUT, LR, CRP);
  [[unroll]] for (uint e = 0u; e < OUTS; ++e) {
    const uint co = KIRARI_SUBGROUP * OUTS + e;
    if (co < COUT) {
      float v = KIRARI_OUTPUT_PAIR(pixels[r][c], e / 2u)[e % 2u] + bias.v[co];
      if (RESIDUAL == 1u) v += KIRARI_LOAD(res, TR, t_index(rd, n, co, row, x));
      v = net_activate(ACT, v, ALPHA, LO, HI, ACT == kActPrelu ? slope.v[co] : 0.0);
      KIRARI_STORE(dst, TY, t_index_space(yd, sb, SPACE_CRD == 1u, n, co, row, x), v)
    }
  }
}

// --- Gate ---

// The place in scratch of the pack q of v at column c of tile t.
uint gate_place(uint c, uint q, uint t) { return (c * OUT_PACKS + q) * LANES + t; }

uint outputs[TILE_H][MAX_W][MAX_OUTS / 2u];  // v for the lane's tile, the next row to gate first

// The gated outputs of the first row of outputs. A tensor written in place in a channel Concat has the pixel
// stride of the Concat: CRP and CYP.
void store_gated(uint n, uint row, uint x) {
  [[unroll]] for (uint c = 0u; c < TILE_W; ++c) {
    [[unroll]] for (uint k = 0u; k < OUTS / 2u; ++k) {
      const uint pair = KIRARI_SUBGROUP * (OUTS / 2u) + k;
      scratch[gate_place(c, pair / 4u, KIRARI_LANE)][pair % 4u] = outputs[0][c][k];
    }
  }
  barrier();
  [[unroll]] for (uint c = 0u; c < TILE_W; ++c) {
    [[unroll]] for (uint e = 0u; e < SUMS; ++e) sums[c][e] = KIRARI_SUM(0.0);
  }
  [[dont_unroll]] for (uint turn = 0u; turn < OUT_PACKS; turn += GATE_TURN_PACKS) {
    [[unroll]] for (uint c = 0u; c < TILE_W; ++c) open_run(c);
    [[unroll]] for (uint h = 0u; h < GATE_TURN_PACKS; ++h) {
      const uint q = turn + h;
      uvec4 x[MAX_W];
      [[unroll]] for (uint c = 0u; c < TILE_W; ++c) x[c] = scratch[gate_place(c, q, KIRARI_LANE)];
      // The columns inside: the weights of an input serve them all before those of the next one are needed.
      KIRARI_WRITTEN_OUT for (uint i = 0u; i < INPUTS; ++i) {
        [[unroll]] for (uint c = 0u; c < TILE_W; ++c)
          add_products(i, x[c], W1 + q * SUBGROUPS + KIRARI_SUBGROUP, c);
      }
    }
    [[unroll]] for (uint c = 0u; c < TILE_W; ++c) close_run(c);
  }
  [[unroll]] for (uint c = 0u; c < TILE_W; ++c) {
    if (row >= HOUT || x + c >= WOUT) continue;
    const uint pixel = (n * HOUT + row) * WOUT + x + c;
    [[unroll]] for (uint k = 0u; k < OUTS / 2u; ++k) {
      const uint co = KIRARI_SUBGROUP * OUTS + 2u * k;
      const uint b1 = OUT_PACKS * 8u + co;
      const f16vec2 gate = f16vec2(KIRARI_OUTPUT_PAIR(sums[c], k) + vec2(bias.v[b1], bias.v[b1 + 1u]));
      const uint other = res4.v[(pixel * CRP + co) / 8u][co / 2u % 4u];
      const vec2 inputs = vec2(unpackFloat2x16(outputs[0][c][k])) + vec2(unpackFloat2x16(other));
      stored[k] = packFloat2x16(saturated_pair(gate_factors(gate) * inputs, -65504.0));
    }
    store_whole(pixel);
  }
}

void main() {
  const uint n = min(gl_WorkGroupID.z, N - 1u);
  const uint x0 = min(gl_WorkGroupID.x, WOUT) * ACROSS * TILE_W;
  const uint y0 = min(gl_WorkGroupID.y, HOUT) * DOWN * TILE_H;
  const bool inside = x0 >= PL && x0 + ACROSS * TILE_W + 2u - PL <= WIN && y0 >= PT &&
                      y0 + DOWN * TILE_H + 2u - PT <= HIN;
  if (PARTS == 1u) {
    run_part(0u, n, inside);
  } else {
    [[unroll]] for (uint i = 0u; i < TILE_H * MAX_W; ++i) {
      [[unroll]] for (uint e = 0u; e < SUMS; ++e) pixels[i / MAX_W][i % MAX_W][e] = KIRARI_SUM(0.0);
    }
    [[dont_unroll]] for (uint part = 0u; part < PARTS; ++part) {
      if (part > 0u) barrier();
      run_part(part, n, inside);
    }
  }
  const uint x = x0 + KIRARI_LANE % ACROSS * TILE_W;
  const uint top = y0 + KIRARI_LANE / ACROSS * TILE_H;
  if (GATE == 1u) {
    [[unroll]] for (uint r = 0u; r < TILE_H; ++r) {
      [[unroll]] for (uint c = 0u; c < TILE_W; ++c) {
        [[unroll]] for (uint k = 0u; k < OUTS / 2u; ++k) outputs[r][c][k] = conv_output(r, c, k);
      }
    }
    // The rows move up from one turn to the next: an index would not reach registers.
    [[dont_unroll]] for (uint r = 0u; r < TILE_H; ++r) {
      // Until every lane has read the last stage, or the v of the row before.
      barrier();
      store_gated(n, top + r, x);
      [[unroll]] for (uint k = 0u; k < TILE_W * OUTS / 2u; ++k) {
        [[unroll]] for (uint i = 0u; i + 1u < TILE_H; ++i)
          outputs[i][k * 2u / OUTS][k % (OUTS / 2u)] = outputs[i + 1u][k * 2u / OUTS][k % (OUTS / 2u)];
      }
    }
    return;
  }
  [[unroll]] for (uint r = 0u; r < TILE_H; ++r) {
    [[unroll]] for (uint c = 0u; c < TILE_W; ++c) {
      if (top + r >= HOUT || x + c >= WOUT) continue;
      if (WHOLE) {
        [[unroll]] for (uint k = 0u; k < OUTS / 2u; ++k) stored[k] = conv_output(r, c, k);
        store_whole((n * HOUT + top + r) * WOUT + x + c);
      } else {
        store_values(n, top + r, x + c, r, c);
      }
    }
  }
}
