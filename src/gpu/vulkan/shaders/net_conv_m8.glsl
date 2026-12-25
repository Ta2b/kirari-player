// Conv through cooperative matrices of eight rows, those of Intel's XMX: 8 × 16 × 16 (Arc B, Lunar Lake) and
// 8 × 16 × 8 (Arc A). An invocation holds a pixel: a subgroup computes ROWS rows of LANES neighbouring pixels
// for OUTS output channels. A product multiplies the weights of eight outputs from sixteen inputs (operand A)
// by these inputs at the LANES pixels (operand B); the sums, in float, stay in registers until the epilogue.
//
// No shared memory and no barrier: each invocation fills its own part of a matrix from reads of 16 bytes. Of
// B, it holds the column of its pixel; of A, the pairs of weights that the XMX wants in its registers, which
// follow each other in the buffer (net/conv_m8.h). A coopMatLoad would read A by 4 bytes and B by 2 (ANV, Mesa
// 26.3). Which element an invocation holds is up to the driver: the autotuner compares the output with the
// direct kernel's before it takes this one (tune/autotune.h).
//
// Reference: lower/op_window.cpp (eval_conv). KIRARI_M8_EMULATED: the products written out, for the parity
// tests on a CPU driver.
#include "net_tensor.glsl"
#include "net_activation.glsl"
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#ifndef KIRARI_M8_EMULATED
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#endif

layout(local_size_x_id = 31) in;

#include "net_conv_shape.glsl"
#define KIRARI_ENTRY_HALVES
#include "net_conv_entry.glsl"
layout(constant_id = 30) const uint ROWS = 1;       // rows of pixels of a group
layout(constant_id = 32) const uint LANES = 16;     // of a subgroup, which is the group: 16 or 8
layout(constant_id = 33) const uint OUTS = 64;      // output channels of a group, a multiple of 8
layout(constant_id = 34) const uint SPACE = 0;      // fused DepthToSpace: blocks of SPACE × SPACE
layout(constant_id = 35) const uint SPACE_CRD = 0;  // 1: CRD order, 0: DCR

const uint IN_TILES = (CIN + 15u) / 16u;            // sixteens of input channels
const uint OUT_PACKS = (COUT + 15u) / 16u * 2u;     // eights of output channels
const uint PACKS = OUTS / 8u;                       // those of a group
const uint WORDS = 64u / LANES;                     // pairs of weights that an invocation holds
const bool WHOLE = COUT % 8u == 0u;                 // every pack has its eight channels

layout(std430, binding = 0) readonly buffer Source { uvec4 v[]; } src4;  // eight float16 channels
// [row of the kernel][sixteen of input channels][its column][eight of output channels][invocation][WORDS]
layout(std430, binding = 1) readonly buffer Weights { uvec4 v[]; } weights;
layout(std430, binding = 2) readonly buffer Bias { float v[]; } bias;
layout(std430, binding = 3) readonly buffer Slope { float v[]; } slope;
KIRARI_NET_BUFFER(4, res, readonly)
KIRARI_NET_BUFFER(5, dst, writeonly)
layout(std430, binding = 4) readonly buffer Res4 { uvec4 v[]; } res4;
layout(std430, binding = 5) writeonly buffer Dst4 { uvec4 v[]; } dst4;

// --- Products ---

#ifndef KIRARI_M8_EMULATED
#define LANE gl_SubgroupInvocationID
#define Inputs coopmat<float16_t, gl_ScopeSubgroup, 16, LANES, gl_MatrixUseB>
#define Outputs coopmat<float16_t, gl_ScopeSubgroup, 8, 16, gl_MatrixUseA>
#define Sums coopmat<float, gl_ScopeSubgroup, 8, LANES, gl_MatrixUseAccumulator>
#define ZERO_SUMS Sums(0.0)
#define SUM_OF(s, e) (s)[e]

Inputs pixel_inputs(uvec4 low, uvec4 high) {
  Inputs m;
  [[unroll]] for (uint e = 0u; e < 16u; ++e) m[e] = unpackFloat2x16(e < 8u ? low[e / 2u] : high[e / 2u - 4u])[e % 2u];
  return m;
}
// The weights of the pack that starts at uvec4 w.
Outputs pack_weights(uint w) {
  Outputs m;
  [[unroll]] for (uint g = 0u; g < WORDS / 4u; ++g) {
    const uvec4 words = weights.v[w + LANE * (WORDS / 4u) + g];
    [[unroll]] for (uint e = 0u; e < 8u; ++e) m[g * 8u + e] = unpackFloat2x16(words[e / 2u])[e % 2u];
  }
  return m;
}
#define ADD_PRODUCT(s, w, x) s = coopMatMulAdd(pack_weights(w), x, s);
#else
#define LANE gl_LocalInvocationIndex
struct Inputs { uvec4 low, high; };
struct Sums { float v[8]; };
#define ZERO_SUMS Sums(float[8](0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
#define SUM_OF(s, e) (s).v[e]
#define pixel_inputs(low, high) Inputs(low, high)
Sums sums_with(uint w, Inputs x, Sums s) {
  [[dont_unroll]] for (uint i = 0u; i < 64u; ++i) {
    // Pair of inputs i / 8 for output i % 8: the invocation that would hold it, and its rank there.
    const uint o = i % 8u;
    const uint word = (i / 8u + o % (LANES / 8u) * 8u) * WORDS + o / (LANES / 8u);
    const vec2 y = unpackHalf2x16(weights.v[w + word / 4u][word % 4u]);
    const vec2 v = unpackHalf2x16(i < 32u ? x.low[i / 8u] : x.high[i / 8u - 4u]);
    s.v[o] += v.x * y.x + v.y * y.y;
  }
  return s;
}
#define ADD_PRODUCT(s, w, x) s = sums_with(w, x, s);
#endif

Sums sums[ROWS][PACKS];

// The channels beyond CIN set to zero: the padding of a tensor is not defined.
uvec4 known_channels(uvec4 v, uint first) {
  [[unroll]] for (uint k = 0u; k < 4u; ++k) {
    const uint c = first + 2u * k;
    v[k] = c >= CIN ? 0u : (c + 1u >= CIN ? v[k] & 0xFFFFu : v[k]);
  }
  return v;
}

// Adds to sums the products of a sixteen of input channels at a position of the kernel, for the pixels from
// (x, y) and the packs from pack. The columns of the kernel come first: they read the same inputs, still in the
// nearest cache.
void add_step(uint step, uint n, uint x, uint y, uint pack) {
  const uint k = step / KW % IN_TILES;
  // Before the first row or column, these wrap above every size.
  const uint column = x * SW + step % KW * DW - PL;
  const uint row = y * SH + step / (KW * IN_TILES) * DH - PT;
  Inputs x_at[ROWS];
  [[unroll]] for (uint r = 0u; r < ROWS; ++r) {
    const uint line = row + r * SH;
    const uint at = ((n * HIN + min(line, HIN - 1u)) * WIN + min(column, WIN - 1u)) * (CXP / 8u) + 2u * k;
    const uint known = column < WIN && line < HIN ? 0xFFFFFFFFu : 0u;
    uvec4 low = src4.v[at] & known;
    uvec4 high = src4.v[at + 1u] & known;
    if (CIN % 16u != 0u) {
      low = known_channels(low, k * 16u);
      high = known_channels(high, k * 16u + 8u);
    }
    x_at[r] = pixel_inputs(entry_halves(low), entry_halves(high));
  }
  const uint w = (step * OUT_PACKS + pack) * 16u;
  [[unroll]] for (uint p = 0u; p < PACKS; ++p) {
    [[unroll]] for (uint r = 0u; r < ROWS; ++r) ADD_PRODUCT(sums[r][p], w + p * 16u, x_at[r])
  }
}

// --- Epilogue ---

// The outputs of eight channels from co at pixel (y, x): bias, residual or gate of SPAN (RESIDUAL 2: the
// activation times the sum of the input and of the residual), activation.
void finish(inout float v[8], uint n, uint co, uint y, uint x) {
  float other[8];
  if (RESIDUAL != 0u) {
    const TDesc rd = TDesc(N, COUT, HOUT, WOUT, LR, CRP);
    if (TR == 1u && LR == 1u && CRP % 8u == 0u) {
      const uvec4 q = res4.v[t_index(rd, n, co, y, x) / 8u];
      [[unroll]] for (uint e = 0u; e < 8u; ++e) other[e] = unpackHalf2x16(q[e / 2u])[e % 2u];
    } else {
      [[unroll]] for (uint e = 0u; e < 8u; ++e)
        other[e] = WHOLE || co + e < COUT ? KIRARI_LOAD(res, TR, t_index(rd, n, co + e, y, x)) : 0.0;
    }
  }
  if (RESIDUAL == 2u) {
    const uvec4 q = src4.v[(((n * HIN + y) * WIN + x) * CXP + co) / 8u];
    [[unroll]] for (uint e = 0u; e < 8u; ++e) other[e] += unpackHalf2x16(q[e / 2u])[e % 2u];
  }
  [[unroll]] for (uint e = 0u; e < 8u; ++e) {
    if (WHOLE || co + e < COUT) {
      float sum = v[e] + bias.v[co + e];
      if (RESIDUAL == 1u) sum += other[e];
      sum = net_activate(ACT, sum, ALPHA, LO, HI, ACT == kActPrelu ? slope.v[co + e] : 0.0);
      v[e] = RESIDUAL == 2u ? sum * other[e] : sum;
    }
  }
}

void store(float v[8], uint n, uint co, uint y, uint x) {
  const uint sb = SPACE > 1u ? SPACE : 1u;
  const TDesc yd = TDesc(N, COUT / (sb * sb), HOUT * sb, WOUT * sb, LY, CYP);
  if (TY == 1u && LY == 1u && SPACE <= 1u && (WHOLE || co + 8u <= COUT)) {
    const f16vec4 low = to_half4(vec4(v[0], v[1], v[2], v[3]));
    const f16vec4 high = to_half4(vec4(v[4], v[5], v[6], v[7]));
    dst4.v[t_index(yd, n, co, y, x) / 8u] =
        uvec4(packFloat2x16(low.xy), packFloat2x16(low.zw), packFloat2x16(high.xy), packFloat2x16(high.zw));
    return;
  }
  [[unroll]] for (uint e = 0u; e < 8u; ++e) {
    if (WHOLE || co + e < COUT) KIRARI_STORE(dst, TY, t_index_space(yd, sb, SPACE_CRD == 1u, n, co + e, y, x), v[e])
  }
}

void main() {
  const uint n = gl_WorkGroupID.z % N;
  const uint pack = gl_WorkGroupID.z / N * PACKS;
  const uint x = gl_WorkGroupID.x * LANES + LANE;
  const uint y = gl_WorkGroupID.y * ROWS;
  [[unroll]] for (uint i = 0u; i < ROWS * PACKS; ++i) sums[i / PACKS][i % PACKS] = ZERO_SUMS;
  // One loop for the kernel and the inputs, and its first step apart: the sums then enter it in the registers of
  // a product, and stay there. Otherwise Mesa 26.3 moves the 64 of them at each step on Arc B.
  add_step(0u, n, x, y, pack);
  [[dont_unroll]] for (uint step = 1u; step < KH * KW * IN_TILES; ++step) add_step(step, n, x, y, pack);
  if (x >= WOUT) return;
  [[unroll]] for (uint r = 0u; r < ROWS; ++r) {
    if (y + r >= HOUT) break;
    [[unroll]] for (uint p = 0u; p < PACKS; ++p) {
      float v[8];
      [[unroll]] for (uint e = 0u; e < 8u; ++e) v[e] = SUM_OF(sums[r][p], e);
      const uint co = (pack + p) * 8u;
      if (co >= COUT) break;
      finish(v, n, co, y + r, x);
      store(v, n, co, y + r, x);
    }
  }
}
