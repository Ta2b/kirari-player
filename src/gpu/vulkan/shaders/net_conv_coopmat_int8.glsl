// 2D Conv through INT8 cooperative matrices (VK_KHR_cooperative_matrix, s8 × s8 → s32 16 × 16 × 16 tiles of
// RDNA 3 and 4 and of RTX cards), for a Conv whose input is rounded to the INT8 grid (ConvAttrs::in_quant =
// IN_Q) and whose weights, stored by the host as INT8 integers (net/weights.cpp, matrix_weights_bytes, two's
// complement bytes), are q × the scale of their output channel. A: the image's float16 channels divided by
// IN_Q then rounded to the saturated integer, at copy time (round_int8, the same rounding as lower/int8.h);
// products and sums in 32-bit integers, exact. The epilogue converts the sum to float, multiplies it by IN_Q
// × the channel's scale (stored after the biases: bias.v[NP + channel]), then follows the IR's order: bias,
// output rounding to the INT8 grid (OUT_Q), residual, activation, SPAN gate. float16 input in Nhwc16
// required. Reference: lower/op_window.cpp (eval_conv).
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_control_flow_attributes : require
#include "net_tensor.glsl"
#include "net_activation.glsl"

layout(local_size_x_id = 31) in;

#include "net_conv_shape.glsl"
layout(constant_id = 30) const uint TM = 2;
layout(constant_id = 32) const uint SGS = 32;
layout(constant_id = 33) const uint KC = 16;
layout(constant_id = 34) const uint SPACE = 0;      // fused DepthToSpace: blocks of SPACE × SPACE
layout(constant_id = 35) const uint SPACE_CRD = 0;  // 1: CRD order, 0: DCR
layout(constant_id = 36) const uint SHARED_B = 0;   // 1: the step's B in shared memory, like A
layout(constant_id = 37) const float IN_Q = 1.0;    // scale of the input (> 0, always)
layout(constant_id = 38) const float OUT_Q = 0.0;   // > 0: result rounded to the INT8 grid

const uint NT = (COUT + 15u) / 16u;
const uint NP = NT * 16u;
const uint SUBGROUPS = gl_WorkGroupSize.x / SGS;
const uint BM = SUBGROUPS * TM * 16u;
const uint QA = KC / 16u;                       // uvec4 of 16 INT8 channels per pixel and per step
const uint AS = QA + (QA >= 2u ? 1u : 0u);      // pitch of a row of A, in uvec4 (+1 from KC = 32)
const uint ABUF = BM * AS;                      // one buffer of A
// Channels of K per tap: those of x padded to 16. CXP is only the pixel pitch of x, wider when x is a slice
// of channels of its parent (Split output, Concat input stored in place).
const uint CKP = (CIN + 15u) / 16u * 16u;
const uint CSTEPS = CKP / KC;
const uint STEPS = KH * KW * CSTEPS;
const uint QB = KC * NP / 16u;                  // uvec4 of B per step
const uint BBUF = SHARED_B == 1u ? QB : 1u;     // one buffer of B

layout(std430, binding = 0) readonly buffer Source { uvec4 v[]; } src4;
layout(std430, binding = 1) readonly buffer Weights { uvec4 v[]; } weights4;
layout(std430, binding = 2) readonly buffer Bias { float v[]; } bias;
layout(std430, binding = 3) readonly buffer Slope { float v[]; } slope;
KIRARI_NET_BUFFER(4, res, readonly)
KIRARI_NET_BUFFER(5, dst, writeonly)

shared uvec4 tile_a[2u * ABUF];
shared uvec4 tile_b[2u * BBUF];
shared int tile_c[SUBGROUPS * 256u];

// The half-floats of a uvec4 (eight channels) divided by IN_Q, those of index ≥ valid zero, as INT8 bytes
// (two's complement): two words (four bytes each).
uvec2 quantize8(uvec4 v, uint valid) {
  uvec2 bytes = uvec2(0u);
  for (uint k = 0u; k < 4u; ++k) {
    vec2 h = unpackHalf2x16(v[k]);
    uint lo = 2u * k < valid ? uint(int(round_int8(h.x / IN_Q))) & 0xFFu : 0u;
    uint hi = 2u * k + 1u < valid ? uint(int(round_int8(h.y / IN_Q))) & 0xFFu : 0u;
    bytes[k / 2u] |= (lo | (hi << 8u)) << (16u * (k % 2u));
  }
  return bytes;
}

// x at pixel (y, x) and channel c, for the SPAN gate (output of the shape of x), not rounded.
float source_at(uint n, uint c, uint y, uint x) {
  uint e = ((n * HIN + y) * WIN + x) * CXP + c;
  vec2 h = unpackHalf2x16(src4.v[e / 8u][(e % 8u) / 2u]);
  return (e & 1u) == 0u ? h.x : h.y;
}

// A of step s in buffer buf: one invocation per uvec4 of 16 channels of a pixel, consecutive invocations on
// the consecutive uvec4 of a pixel, then of the next pixel.
void stage_a(uint buf, uint n, uint first_pixel, uint s) {
  uint c0 = (s % CSTEPS) * KC;
  uint tap = s / CSTEPS;
  uint ky = tap / KW;
  uint kx = tap % KW;
  for (uint i = gl_LocalInvocationIndex; i < BM * QA; i += gl_WorkGroupSize.x) {
    uint r = i / QA;
    uint c = c0 + (i % QA) * 16u;
    uvec4 out16 = uvec4(0u);
    uint p = first_pixel + r;
    if (p < HOUT * WOUT && c < CIN) {
      int iy = int((p / WOUT) * SH + ky * DH) - int(PT);
      int ix = int((p % WOUT) * SW + kx * DW) - int(PL);
      if (iy >= 0 && iy < int(HIN) && ix >= 0 && ix < int(WIN)) {
        uint base = (((n * HIN + uint(iy)) * WIN + uint(ix)) * CXP + c) / 8u;
        uvec2 lo = quantize8(src4.v[base], CIN - c);
        uvec2 hi = CIN - c > 8u ? quantize8(src4.v[base + 1u], CIN - c - 8u) : uvec2(0u);
        out16 = uvec4(lo, hi);
      }
    }
    tile_a[buf * ABUF + r * AS + i % QA] = out16;
  }
}

// B of step s in buffer buf: its KC rows of NP bytes follow each other in the weight buffer, copied in one
// block.
void stage_b(uint buf, uint s) {
  uint k0 = (s / CSTEPS) * CKP + (s % CSTEPS) * KC;
  for (uint i = gl_LocalInvocationIndex; i < QB; i += gl_WorkGroupSize.x) {
    tile_b[buf * BBUF + i] = weights4.v[k0 * (NP / 16u) + i];
  }
}

void main() {
  // The stored output: that of the fused DepthToSpace when SPACE > 1.
  const uint sb = SPACE > 1u ? SPACE : 1u;
  const TDesc yd = TDesc(N, COUT / (sb * sb), HOUT * sb, WOUT * sb, LY, CYP);
  const TDesc rd = TDesc(N, COUT, HOUT, WOUT, LR, CRP);
  uint n = gl_WorkGroupID.z;
  uint first_pixel = gl_WorkGroupID.x * BM;
  uint sg = gl_SubgroupID;

  coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc[TM * NT];
  [[unroll]] for (uint i = 0u; i < TM * NT; ++i) {
    acc[i] = coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
  }
  stage_a(0u, n, first_pixel, 0u);
  if (SHARED_B == 1u) stage_b(0u, 0u);
  barrier();
  for (uint s = 0u; s < STEPS; ++s) {
    uint buf = s & 1u;
    // The other buffer was read at step s − 1, before the barrier that closed it.
    if (s + 1u < STEPS) {
      stage_a(buf ^ 1u, n, first_pixel, s + 1u);
      if (SHARED_B == 1u) stage_b(buf ^ 1u, s + 1u);
    }
    uint k0 = (s / CSTEPS) * CKP + (s % CSTEPS) * KC;
    [[unroll]] for (uint c16 = 0u; c16 < KC; c16 += 16u) {
      coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a[TM];
      [[unroll]] for (uint t = 0u; t < TM; ++t) {
        coopMatLoad(a[t], tile_a, buf * ABUF + (sg * TM + t) * 16u * AS + c16 / 16u, AS,
                    gl_CooperativeMatrixLayoutRowMajor);
      }
      uint k = k0 + c16;
      [[unroll]] for (uint j = 0u; j < NT; ++j) {
        coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b;
        if (SHARED_B == 1u) {
          coopMatLoad(b, tile_b, buf * BBUF + c16 * (NP / 16u) + j, NP / 16u, gl_CooperativeMatrixLayoutRowMajor);
        } else {
          coopMatLoad(b, weights4.v, k * (NP / 16u) + j, NP / 16u, gl_CooperativeMatrixLayoutRowMajor);
        }
        [[unroll]] for (uint t = 0u; t < TM; ++t) acc[t * NT + j] = coopMatMulAdd(a[t], b, acc[t * NT + j]);
      }
    }
    barrier();
  }
  [[unroll]] for (uint t = 0u; t < TM; ++t) {
    [[unroll]] for (uint j = 0u; j < NT; ++j) {
      // Through constant indices, as in net_conv_coopmat.glsl: these loops do not unroll (write loop of
      // unknown length), and an access indexed by a variable would send all of acc to scratch memory.
      coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> cur = acc[0];
      [[unroll]] for (uint i = 1u; i < TM * NT; ++i) {
        if (i == t * NT + j) cur = acc[i];
      }
      coopMatStore(cur, tile_c, sg * 256u, 16u, gl_CooperativeMatrixLayoutRowMajor);
      subgroupMemoryBarrierShared();
      subgroupBarrier();
      for (uint e = gl_SubgroupInvocationID; e < 256u; e += gl_SubgroupSize) {
        uint p = first_pixel + (sg * TM + t) * 16u + e / 16u;
        uint co = j * 16u + e % 16u;
        if (p < HOUT * WOUT && co < COUT) {
          uint oy = p / WOUT;
          uint ox = p % WOUT;
          float v = float(tile_c[sg * 256u + e]) * bias.v[NP + co] + bias.v[co];
          if (OUT_Q > 0.0) v = round_int8(v / OUT_Q) * OUT_Q;
          if (RESIDUAL == 1u) v += KIRARI_LOAD(res, TR, t_index(rd, n, co, oy, ox));
          v = net_activate(ACT, v, ALPHA, LO, HI, ACT == kActPrelu ? slope.v[co] : 0.0);
          if (RESIDUAL == 2u) v *= source_at(n, co, oy, ox) + KIRARI_LOAD(res, TR, t_index(rd, n, co, oy, ox));
          KIRARI_STORE(dst, TY, t_index_space(yd, sb, SPACE_CRD == 1u, n, co, oy, ox), v)
        }
      }
      subgroupBarrier();
    }
  }
}
