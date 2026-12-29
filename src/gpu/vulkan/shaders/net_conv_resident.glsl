// Conv with stride 1 whose weights stay in the registers of one subgroup, for cards without cooperative
// matrices. A group is one subgroup of 32 lanes: two rows of 16, one output channel per lane, each row holding
// half of the input channels. It walks a strip of STRIP output columns by two output rows, keeps its weights
// from the first column to the last, and neither shares memory nor waits at a barrier. Each lane loads one pair
// of input channels per input row and column; the 16 lanes of a row pass the pairs around, so that each output
// meets each pair: an AMD card reads the neighbour's register within the product itself (DPP). Reference:
// lower/op_window.cpp (eval_conv).
//
// WINO: F(2,3) on the rows of a 3 × 3, 12 products for two pixels instead of 18; the points and the weights
// are those of cN_wino (net/conv_cn_wino.h, cn_wino_weights). Products of float16 pairs in float sums
// (KIRARI_RESIDENT_DOT2, through Valve's extension or, with KIRARI_DOT2_GLSL, in ordinary GLSL), or packed
// float16 products and sums (KIRARI_RESIDENT_PACKED), added in float once per output column and half of the
// input channels.
//
// The second row of lanes sees the two output rows upside down: both then compute the same thing, "their" row
// and "the other's", exchange the second and each finish one output row. When the packs of 16 input channels
// are odd in number, the rows of lanes share the last one: each computes only the terms of its own row
// (direct), or two of the four points (WINO, points 0 and 1 against 3 and 2, by the sign of one sum).
// Subgroups of 64: two such halves of 32 lanes, each with half of the input channels.
//
// Each loop to unroll has constant bounds, and a test inside where it would need those of the loop around: Mesa 25.2
// leaves the others, then moves the arrays that they read to memory.
#include "net_tensor.glsl"
#include "net_activation.glsl"
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#ifndef KIRARI_RESIDENT_EMULATED
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#endif
#if defined(KIRARI_RESIDENT_DOT2) && !defined(KIRARI_DOT2_GLSL)
#define KIRARI_RESIDENT_VALVE
#extension GL_EXT_spirv_intrinsics : require
// OpFDot2MixAcc32VALVE, as in net_conv.glsl.
spirv_instruction(extensions = ["SPV_VALVE_mixed_float_dot_product"], capabilities = [6912], id = 6916)
float fdot2_mix(f16vec2 a, f16vec2 b, float acc);
#endif

layout(local_size_x_id = 31) in;

#include "net_conv_shape.glsl"
#define KIRARI_ENTRY_HALVES
#include "net_conv_entry.glsl"
layout(constant_id = 30) const uint WINO = 0;
layout(constant_id = 32) const uint OUTS = 1;       // packs of 16 output channels per group
layout(constant_id = 33) const uint SPACE = 0;      // fused DepthToSpace: blocks of SPACE × SPACE
layout(constant_id = 34) const uint SPACE_CRD = 0;  // 1: CRD order, 0: DCR
layout(constant_id = 35) const uint STRIP = 1;      // output columns per group

const uint LANES = gl_WorkGroupSize.x;
const uint HALVES = LANES / 32u;
const uint PACKS = ((CIN + 15u) / 16u + HALVES - 1u) / HALVES;  // packs of 16 input channels of 32 lanes
const uint OWN = PACKS / 2u;                                    // those of one row of lanes
const uint ODD = PACKS % 2u;                                    // the one the two rows share
const uint WIDE = OWN / 2u;                 // chunks of two packs: one pair of channels per lane, 16 turns
const uint CHUNKS = WIDE + OWN % 2u + ODD;  // then chunks of one pack: eight pairs, held twice, 8 turns
const uint RAWS = KH + 1u;                  // input rows of two output rows
const uint SUMS = WINO == 1u ? 4u : 2u;     // sums of an output column: the points, or the two rows
// Bounds of the loops of products, no larger than need be: past some number of turns, NVIDIA's compiler no longer
// unrolls them and leaves the weights in memory (48 channels on a T4: eight times slower).
const uint TURNS = WIDE == 0u ? 8u : 16u;
const uint SERVED = WINO == 1u ? 1u : 2u;  // output rows of an input row, or of a point
const uint ROWS_W = WINO == 1u ? 4u : KH;   // weights of an output and an input channel, per kernel column
const uint ROWS_ODD = WINO == 1u ? 2u : KH;
const uint OWN_WORDS = ROWS_W * KW * 8u * OWN;
const uint OUT_WORDS = OWN_WORDS + ROWS_ODD * KW * 8u * ODD;  // weight pairs of a lane, per output pack
const uint WORDS = OUTS * OUT_WORDS;
const bool PADDED = PACKS * HALVES * 16u != CIN;

KIRARI_NET_BUFFER(0, src, readonly)
layout(std430, binding = 0) readonly buffer SourceP { uint v[]; } src_p;  // two float16 channels
layout(std430, binding = 1) readonly buffer Weights { uvec4 v[]; } weights;
layout(std430, binding = 2) readonly buffer Bias { float v[]; } bias;
layout(std430, binding = 3) readonly buffer Slope { float v[]; } slope;
KIRARI_NET_BUFFER(4, res, readonly)
KIRARI_NET_BUFFER(5, dst, writeonly)
layout(std430, binding = 5) writeonly buffer DestinationP { uint v[]; } dst_p;

// --- Lanes ---

#ifdef KIRARI_RESIDENT_EMULATED
// The same lanes on any device, through shared memory: the parity tests on a CPU driver.
shared uint lane_word[LANES];
#define KIRARI_LANE gl_LocalInvocationIndex
uint from_lane(uint v, uint lane) {
  lane_word[KIRARI_LANE] = v;
  barrier();
  const uint other = lane_word[lane];
  barrier();
  return other;
}
#else
#define KIRARI_LANE gl_SubgroupInvocationID
uint from_lane(uint v, uint lane) { return subgroupShuffle(v, lane); }
#endif
// The value of the lane `turn` places further in the row of 16.
uint turned(uint v, uint turn) {
  const uint l = KIRARI_LANE;
  return turn == 0u ? v : from_lane(v, (l & ~15u) | ((l + turn) & 15u));
}
float swapped(float v, uint distance) {
  return uintBitsToFloat(from_lane(floatBitsToUint(v), KIRARI_LANE ^ distance));
}

// --- Products ---

#ifdef KIRARI_RESIDENT_PACKED
// The even and the odd channels each in their float16 sum.
#define KIRARI_SUM f16vec2
KIRARI_SUM add_pair(KIRARI_SUM s, uint a, uint w) { return fma(unpackFloat2x16(a), unpackFloat2x16(w), s); }
float total(KIRARI_SUM s) { return float(s.x) + float(s.y); }
#else
#define KIRARI_SUM float
KIRARI_SUM add_pair(KIRARI_SUM s, uint a, uint w) {
  const f16vec2 x = unpackFloat2x16(a);
  const f16vec2 y = unpackFloat2x16(w);
#ifdef KIRARI_RESIDENT_VALVE
  return fdot2_mix(x, y, s);
#else
  return fma(float(x.x), float(y.x), fma(float(x.y), float(y.y), s));
#endif
}
float total(KIRARI_SUM s) { return s; }
#endif

// --- Places in memory ---

// A tensor read or written along a row: place of column 0 for a channel, and step of a column.
uint row_start(TDesc d, uint n, uint c, uint y) { return t_index(d, n, c, y, 0u); }
uint column_step(TDesc d) { return d.order == 0u ? 1u : d.cp; }

void main() {
  const uint l = KIRARI_LANE;
  const uint half_k = l / 32u;
  const uint flip = (l / 16u) & 1u;  // 1: the row of lanes that sees the rows upside down
  const uint lane = l & 15u;
  const uint pairs = (HOUT + 1u) / 2u;
  const uint n = gl_WorkGroupID.z / pairs;
  const uint y0 = gl_WorkGroupID.z % pairs * 2u;
  const uint x0 = gl_WorkGroupID.y * STRIP;
  const uint group = gl_WorkGroupID.x;

  uint w[WORDS];
  [[unroll]] for (uint i = 0u; i < WORDS; i += 4u) {
    const uvec4 v = weights.v[(group * (WORDS / 4u) + i / 4u) * LANES + l];
    [[unroll]] for (uint k = 0u; k < 4u; ++k) w[i + k] = v[k];
  }

  // What a lane keeps of each tensor: places of its rows, whether they are inside.
  bool raw_in[RAWS];
  uint raw_row[RAWS];
  [[unroll]] for (uint r = 0u; r < RAWS; ++r) {
    const int y = int(y0) - int(PT) + int(flip == 0u ? r : RAWS - 1u - r);
    raw_in[r] = y >= 0 && y < int(HIN);
    raw_row[r] = raw_in[r] ? (n * HIN + uint(y)) * WIN * (CXP / 2u) : 0u;
  }
  uint raw_at[CHUNKS * RAWS];
  uint stored[CHUNKS];  // mask of the channels of the tensor: the others are padding, of any value
  [[unroll]] for (uint c = 0u; c < CHUNKS; ++c) {
    const uint first = half_k * PACKS + (c >= CHUNKS - ODD ? 2u * OWN : flip * OWN + 2u * c);
    const uint pair = first * 8u + (c < WIDE ? lane : lane & 7u);
    stored[c] = 2u * pair + 1u < CIN ? ~0u : (2u * pair < CIN ? 0xffffu : 0u);
    [[unroll]] for (uint r = 0u; r < RAWS; ++r) raw_at[c * RAWS + r] = raw_row[r] + (stored[c] != 0u ? pair : 0u);
  }
  const uint sb = SPACE > 1u ? SPACE : 1u;
  const TDesc xd = TDesc(N, CIN, HIN, WIN, LX, CXP);
  const TDesc rd = TDesc(N, COUT, HOUT, WOUT, LR, CRP);
  const TDesc yd = TDesc(N, COUT / (sb * sb), HOUT * sb, WOUT * sb, LY, CYP);
  const uint oy = y0 + flip;
  uint x_at[OUTS];
  uint res_at[OUTS];
  uint dst_at[OUTS];
  float start[OUTS];  // the bias, once per output channel
  float leak[OUTS];
  bool kept[OUTS];
  [[unroll]] for (uint o = 0u; o < OUTS; ++o) {
    const uint co = min((group * OUTS + o) * 16u + lane, COUT - 1u);
    const uint row = min(oy, HOUT - 1u);
    kept[o] = half_k == 0u && (group * OUTS + o) * 16u + lane < COUT && oy < HOUT;
    x_at[o] = RESIDUAL == 2u ? row_start(xd, n, co, row) : 0u;
    res_at[o] = RESIDUAL != 0u ? row_start(rd, n, co, row) : 0u;
    dst_at[o] = t_index_space(yd, sb, SPACE_CRD == 1u, n, co, row, 0u);
    const float b = bias.v[co];
    start[o] = half_k == 0u ? b : 0.0;
    leak[o] = ACT == kActPrelu ? slope.v[co] : 0.0;
  }
  // Output pairs of channels written by the even lanes.
  const bool by_pairs = TY == 1u && LY == 1u && SPACE <= 1u && COUT % 2u == 0u;
  const float sign = flip == 0u ? 1.0 : -1.0;
  const f16vec2 sign2 = f16vec2(float16_t(sign));

  // sum[(o × SUMS + s) × KW + c]: sum s of output pack o for the output columns c modulo KW. In float, the
  // first one starts from the bias.
  KIRARI_SUM sum[OUTS * SUMS * KW];
  [[unroll]] for (uint i = 0u; i < OUTS * SUMS * KW; ++i) sum[i] = KIRARI_SUM(0.0);
#ifndef KIRARI_RESIDENT_PACKED
  [[unroll]] for (uint o = 0u; o < OUTS; ++o) sum[o * SUMS * KW] = start[o];
#endif
  uint raw[CHUNKS * RAWS];
  // Column cx of the input, read one step ahead of its products. Outside the frame, a pair is read all the
  // same, then replaced by zeros.
#define KIRARI_LOAD_COLUMN(cx)                                                                              \
  {                                                                                                         \
    const bool column_in = (cx) >= 0 && (cx) < int(WIN);                                                    \
    const uint column = column_in ? uint(cx) * (CXP / 2u) : 0u;                                             \
    [[unroll]] for (uint c = 0u; c < CHUNKS; ++c) {                                                         \
      [[unroll]] for (uint r = 0u; r < RAWS; ++r) {                                                         \
        if (c >= CHUNKS - ODD && r >= KH) continue;                                                         \
        const uint v = src_p.v[raw_at[c * RAWS + r] + column];                                              \
        raw[c * RAWS + r] = column_in && raw_in[r] ? (PADDED ? v & stored[c] : v) : 0u;                     \
      }                                                                                                     \
    }                                                                                                       \
  }
  const int before = int(x0) - int(PL);
  const uint end = min(x0 + STRIP, WOUT);
  KIRARI_LOAD_COLUMN(before)
  // An input column serves KW output columns; the last one it serves is complete. KW columns per turn of the
  // loop: each sum then keeps its register, its place in sum[] goes round.
  [[dont_unroll]] for (uint s0 = 0u; x0 + s0 < end + KW - 1u; s0 += KW) {
    [[unroll]] for (uint t = 0u; t < KW; ++t) {
      const uint s = s0 + t;
      uint a[CHUNKS * RAWS];
      [[unroll]] for (uint c = 0u; c < CHUNKS; ++c) {
        const uint i = c * RAWS;
        if (WINO == 1u) {
          // The flipped row of lanes takes points 3, 2, 1, 0 (its signs are in the weights).
          const f16vec2 r0 = entry(unpackFloat2x16(raw[i]));
          const f16vec2 r1 = entry(unpackFloat2x16(raw[i + 1u]));
          const f16vec2 r2 = entry(unpackFloat2x16(raw[i + 2u]));
          a[i] = packFloat2x16(r0 - r2);
          a[i + 1u] = packFloat2x16(fma(r2, sign2, r1));
          if (c < CHUNKS - ODD) {
            a[i + 2u] = packFloat2x16(fma(r1, -sign2, r2));
            a[i + 3u] = packFloat2x16(r1 - entry(unpackFloat2x16(raw[i + 3u])));
          }
        } else {
          [[unroll]] for (uint r = 0u; r < RAWS; ++r) a[i + r] = entry_halves(raw[i + r]);
        }
      }
      KIRARI_LOAD_COLUMN(before + int(s) + 1)
      [[unroll]] for (uint c = 0u; c < CHUNKS; ++c) {
        const bool odd = c >= CHUNKS - ODD;
        const uint turns = c < WIDE ? 16u : 8u;
        const uint base = odd ? OWN_WORDS : c * ROWS_W * KW * 16u;
        const uint rows = WINO == 1u ? (odd ? 2u : 4u) : (odd ? KH : RAWS);
        [[unroll]] for (uint turn = 0u; turn < TURNS; ++turn) {
          [[unroll]] for (uint r = 0u; r < RAWS; ++r) {
            if (turn >= turns || r >= rows) continue;
            const uint pair = turned(a[c * RAWS + r], turn);
            // Direct: input row r serves output row h through kernel row r - h. WINO: point r, its own sum.
            [[unroll]] for (uint e = 0u; e < SERVED; ++e) {
              const uint h = WINO == 1u ? r : e, k = WINO == 1u ? r : r - e;
              if (WINO == 0u && (r < e || k >= KH || (odd && e != 0u))) continue;
              [[unroll]] for (uint o = 0u; o < OUTS; ++o) {
                [[unroll]] for (uint kx = 0u; kx < KW; ++kx) {
                  const uint i = (o * SUMS + h) * KW + (t + KW - kx) % KW;
                  sum[i] = add_pair(sum[i], pair, w[o * OUT_WORDS + base + (k * KW + kx) * turns + turn]);
                }
              }
            }
          }
        }
      }
      const uint ox = x0 + s - (KW - 1u);
      const bool complete = s >= KW - 1u && ox < end;
      [[unroll]] for (uint o = 0u; o < OUTS; ++o) {
        const uint i = o * SUMS * KW + (t + 1u) % KW;
        float mine = total(sum[i]);
        float others = total(sum[i + KW]);
        if (WINO == 1u) {
          const float p1 = others;
          const float p2 = total(sum[i + 2u * KW]);
          mine = mine + p1 + p2;
          others = p1 - p2 - total(sum[i + 3u * KW]);
        }
        [[unroll]] for (uint k = 0u; k < SUMS; ++k) sum[i + k * KW] = KIRARI_SUM(0.0);
#ifdef KIRARI_RESIDENT_PACKED
        mine += start[o];
#else
        sum[i] = start[o];
#endif
        if (!complete) continue;
        const float received = swapped(others, 16u);
        float v = WINO == 1u ? fma(received, -sign, mine) : mine + received;
        if (HALVES == 2u) v += swapped(v, 32u);
        if (RESIDUAL == 1u) v += KIRARI_LOAD(res, TR, res_at[o] + ox * column_step(rd));
        v = net_activate(ACT, v, ALPHA, LO, HI, leak[o]);
        // SPAN gate: output of the shape of x, read at the same element.
        if (RESIDUAL == 2u)
          v *= KIRARI_LOAD(src, TX, x_at[o] + ox * column_step(xd)) + KIRARI_LOAD(res, TR, res_at[o] + ox * column_step(rd));
        const uint at = dst_at[o] + ox * sb * column_step(yd);
        if (by_pairs) {
          const uint bits = packFloat2x16(f16vec2(to_half(v), float16_t(0.0)));
          const uint next = from_lane(bits, l ^ 1u);
          if (kept[o] && (l & 1u) == 0u) dst_p.v[at / 2u] = bits | (next << 16u);
        } else if (kept[o]) {
          KIRARI_STORE(dst, TY, at, v)
        }
      }
    }
  }
}
