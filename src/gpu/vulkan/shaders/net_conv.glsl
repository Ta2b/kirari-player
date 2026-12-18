// Direct 2D Conv, generic: groups, dilation, stride, padding, bias, residual and activation fused
// (gpu::ir::Epilogue: bias, then residual, then activation; RESIDUAL 2, the SPAN gate, multiplies the
// activated output by x + r instead of adding r before; SPACE > 1 writes each value in its place after a
// DepthToSpace). Each invocation computes PIX neighbouring pixels of an output row for QUADS × 4 channels of
// the same group; a workgroup covers WG × PIX pixels of a row. PIX > 1 reads each weight once for PIX pixels
// (and the input columns common to two neighbouring pixels once from the cache), at the cost of registers:
// the autotuner decides. The weights are stored by the host as [group × block][kh][kw][cin][4 × QUADS]
// (net/weights.cpp), read as identical vec4 for the whole workgroup. "_f16" variant: float16 tensors allowed,
// computation in float. "_f16p" variant (KIRARI_CONV_PACKED, fp16 compute): float16 weights, products in
// f16vec4 summed in packages of FLUSH channels (16 by default, 8 per uvec4 read in the VEC path), then added
// in float. A float16 input in Nhwc16 without groups (VEC) is read by uvec4, eight channels of a pixel per
// read. IN_Q and OUT_Q: rounding of the input and of the result (ConvAttrs::in_quant and out_quant; > 0 INT8
// grid of that scale, net_quant). float16 output in Nhwc16 (WIDE): one quad per 8-byte write, two
// neighbouring quads per 16-byte write in packed fp16 (the rows of the CUDA epilogues); same conversion as
// to_half, so the same bits. Reference: lower/op_window.cpp (eval_conv).
#include "net_tensor.glsl"
#include "net_activation.glsl"
#ifdef KIRARI_CONV_PACKED
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_control_flow_attributes : require
#endif
#ifdef KIRARI_CONV_TILED
#extension GL_EXT_control_flow_attributes : require
#endif
#ifdef KIRARI_CONV_DOT2
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#ifdef KIRARI_DOT2_GLSL
// Two float16 products, exact in float, added to a float sum, written in GLSL: AMD's compiler (LLPC of Radeon
// GPU Analyzer 2.15, RDNA 3) makes a v_dot2acc_f32_f16 of it; ACO does not (v_fma_mix_f32 instead).
float fdot2_mix(f16vec2 a, f16vec2 b, float acc) {
  return fma(float(a.x), float(b.x), fma(float(a.y), float(b.y), acc));
}
#else
#extension GL_EXT_spirv_intrinsics : require
// OpFDot2MixAcc32VALVE (SPV_VALVE_mixed_float_dot_product, capability DotProductFloat16AccFloat32VALVE): the
// same operation, through GL_EXT_spirv_intrinsics. RADV translates it into v_dot2_f32_f16 (Mesa 26.3.1,
// vtn_alu.c then aco_select_nir_alu.cpp).
spirv_instruction(extensions = ["SPV_VALVE_mixed_float_dot_product"], capabilities = [6912], id = 6916)
float fdot2_mix(f16vec2 a, f16vec2 b, float acc);
#endif
#endif

layout(local_size_x_id = 31) in;

#include "net_conv_consts.glsl"

// The input of the Conv as INT8 reads it (ConvAttrs::in_quant); the gate reads the raw x again.
float quant_in(float v) {
  return net_quant(v, IN_Q);
}

const uint CING = CIN / GROUPS;
const uint COUTG = COUT / GROUPS;
const uint BLOCKS = (COUTG + 4u * QUADS - 1u) / (4u * QUADS);

KIRARI_NET_BUFFER(0, src, readonly)
#ifdef KIRARI_NET_F16
layout(std430, binding = 0) readonly buffer SourceV { uvec4 v[]; } src_v;
const bool VEC = TX == 1u && LX == 1u && GROUPS == 1u;
#endif
#ifdef KIRARI_CONV_PACKED
// Input channels summed in float16 between two flushes to float (trial KIRARI_AB_VK_F16P_FLUSH,
// Target::f16p_flush: 16, 32 or 64). 0: the flush from before the trial, at each uvec4 read in the VEC path
// (8 channels), every 16 elsewhere. Each flush costs a conversion, a clamp and an addition per sum: 43 % of
// the loop's instructions on RDNA 2 at 8 channels (ACO, navi24).
layout(constant_id = 38) const uint FLUSH = 0;
const uint VEC_FLUSH = FLUSH == 0u ? 1u : FLUSH / 8u;  // uvec4 read between two flushes
const uint SCALAR_FLUSH = FLUSH == 0u ? 16u : FLUSH;
layout(std430, binding = 1) readonly buffer Weights { f16vec4 w[]; } weights;
const uint CINGW = CING;  // input channels of one weight tap
vec4 weight4(uint row, uint ci, uint q) {
  return vec4(weights.w[row + ci * QUADS + q]);
}
#elif defined(KIRARI_CONV_DOT2)
// float16 weights stored by pairs of channels at load time (conv_weights_pairs), a group's cin padded to an
// even number with a zero channel: for even ci, the uvec2 row + ci × QUADS + 2q and 2q + 1 carry the 4
// outputs of quad q, the even channel in the low half of each word, the odd one in the high half. Rearranged
// in the kernel, uniform weights cost as many scalar instructions as products; a last channel apart, a branch
// and a read wait per quad (ACO, navi21).
layout(std430, binding = 1) readonly buffer Weights { uvec2 w[]; } weights;
const uint CINGW = (CING + 1u) & ~1u;
// The pairs (ci, ci + 1) of quad q, ci even, read as they are.
uvec4 weight_pairs(uint row, uint ci, uint q) {
  const uint i = row + ci * QUADS + 2u * q;
  return uvec4(weights.w[i], weights.w[i + 1u]);
}
// The 4 outputs of channel ci alone.
vec4 weight4(uint row, uint ci, uint q) {
  const uvec4 w = weight_pairs(row, ci & ~1u, q) >> ((ci & 1u) * 16u);
  return vec4(unpackHalf2x16(w.x).x, unpackHalf2x16(w.y).x, unpackHalf2x16(w.z).x, unpackHalf2x16(w.w).x);
}
// a · w (float16 pairs) added to the sums of the 4 outputs.
vec4 dot2_quad(f16vec2 a, uvec4 w, vec4 acc) {
  return vec4(fdot2_mix(a, unpackFloat2x16(w.x), acc.x), fdot2_mix(a, unpackFloat2x16(w.y), acc.y),
              fdot2_mix(a, unpackFloat2x16(w.z), acc.z), fdot2_mix(a, unpackFloat2x16(w.w), acc.w));
}
#else
layout(std430, binding = 1) readonly buffer Weights { vec4 w[]; } weights;
const uint CINGW = CING;
vec4 weight4(uint row, uint ci, uint q) {
  return weights.w[row + ci * QUADS + q];
}
#endif
layout(std430, binding = 2) readonly buffer Bias { float v[]; } bias;
layout(std430, binding = 3) readonly buffer Slope { float v[]; } slope;
KIRARI_NET_BUFFER(4, res, readonly)
KIRARI_NET_BUFFER(5, dst, writeonly)
layout(std430, binding = 6) writeonly buffer Partial { float v[]; } partial;
#ifdef KIRARI_NET_F16
layout(std430, binding = 5) writeonly buffer DestinationQ { f16vec4 v[]; } dst_q;  // quatre float16
// float16 output in Nhwc16, without fused DepthToSpace, a single group or K split: the channels of a quad are
// contiguous and aligned on 8 bytes (CYP a multiple of 16, channel views at offsets that are multiples of
// 16).
const bool WIDE = TY == 1u && LY == 1u && SPACE <= 1u && GROUPS == 1u && SPLIT == 1u;
#endif
#ifdef KIRARI_CONV_PACKED
layout(std430, binding = 5) writeonly buffer DestinationO { uvec4 v[]; } dst_o;  // huit float16

// Two quads in float16 (to_half4) stored bit for bit in a uvec4: one 16-byte write.
uvec4 half8_bits(vec4 a, vec4 b) {
  const f16vec4 x = to_half4(a);
  const f16vec4 y = to_half4(b);
  return uvec4(packFloat2x16(x.xy), packFloat2x16(x.zw), packFloat2x16(y.xy), packFloat2x16(y.zw));
}
#endif

// The epilogue of a sum of channel co: bias, rounding of the result, residual, activation, SPAN gate.
float finish(float a, uint n, uint co, uint oy, uint ox) {
  const TDesc xd = TDesc(N, CIN, HIN, WIN, LX, CXP);
  const TDesc rd = TDesc(N, COUT, HOUT, WOUT, LR, CRP);
  float v = a + bias.v[co];
  v = net_quant(v, OUT_Q);
  if (RESIDUAL == 1u) v += KIRARI_LOAD(res, TR, t_index(rd, n, co, oy, ox));
  v = net_activate(ACT, v, ALPHA, LO, HI, ACT == kActPrelu ? slope.v[co] : 0.0);
  // SPAN gate: output of the shape of x, read at the same element.
  if (RESIDUAL == 2u) v *= KIRARI_LOAD(src, TX, t_index(xd, n, co, oy, ox)) + KIRARI_LOAD(res, TR, t_index(rd, n, co, oy, ox));
  return v;
}

vec4 finish4(vec4 a, uint n, uint c4, uint oy, uint ox) {
  return vec4(finish(a.x, n, c4, oy, ox), finish(a.y, n, c4 + 1u, oy, ox), finish(a.z, n, c4 + 2u, oy, ox),
              finish(a.w, n, c4 + 3u, oy, ox));
}

#ifdef KIRARI_CONV_TILED
// Tiled variant (KIRARI_CONV_TILED, without groups, float16 input in Nhwc16): the workgroup computes TM
// consecutive output pixels (all rows together, for small grids) for 4 × QUADS channels; each invocation, TPG
// packages of 4 pixels by PIX quads. K (taps × channels) advances in packages of KC channels of one tap,
// stored in shared memory: x as [k][4 pixels], the weights as [k][quad]; TPG 8-byte reads and PIX 16-byte
// reads for 16 × TPG × PIX products. The slices of K (SPLIT) share the packages. Shared memory serves 128
// bytes per cycle and per SM (Ada) or per CU (RDNA), for 128 or 64 products: with one package and one quad, x
// in float, the loop read 2 per product (64 ds_read_b64 for 256 v_fmac_f32 on RDNA 2); more packages and
// quads per invocation read fewer (net/lower_conv.cpp).
layout(constant_id = 39) const uint TPG = 1;      // 38: FLUSH of the packed direct kernel, absent here
const uint KC = 16u;
const uint QCOLS = QUADS / PIX;                   // invocations side by side on the channels
const uint PROWS = gl_WorkGroupSize.x / QCOLS;    // invocations side by side on the pixels
const uint PGROUPS = PROWS * TPG;                 // packages of 4 pixels
const uint TM = PGROUPS * 4u;
// x in float16 as it is read, the 4 pixels of a channel in two words, converted at the product (exact): half
// the bytes of a vec4. ACO makes v_fma_mix_f32 of it, without a separate conversion (Mesa 26.3.1, navi21).
#ifdef KIRARI_CONV_DOT2
// Paired-product variant (KIRARI_CONV_DOT2, Target::f16_dot2): x in pairs of channels of a pixel, as Nhwc16
// stores them, [k / 2][4 pixels]; the weights in float16 by pairs of channels, [k / 2][quad]. One pair per
// instruction instead of one product: half the compute instructions; weights in float16, half the bytes read
// and stored.
shared uvec4 tile_a2[(KC / 2u) * PGROUPS];
shared uvec4 tile_b2[(KC / 2u) * QUADS];
#else
shared uvec2 tile_a[KC * PGROUPS];
shared vec4 tile_b[KC * QUADS];
#endif

void store_quad(vec4 a, uint n, uint split, uint c4, uint oy, uint ox) {
  const uint sb = SPACE > 1u ? SPACE : 1u;
  const TDesc yd = TDesc(N, COUT / (sb * sb), HOUT * sb, WOUT * sb, LY, CYP);
#ifdef KIRARI_NET_F16
  if (WIDE && c4 + 3u < COUTG) {
    dst_q.v[t_index(yd, n, c4, oy, ox) / 4u] = to_half4(finish4(a, n, c4, oy, ox));
    return;
  }
#endif
  for (uint k = 0u; k < 4u; ++k) {
    uint co = c4 + k;
    if (co >= COUTG) continue;
    if (SPLIT > 1u) {
      partial.v[(((split * N + n) * COUT + co) * HOUT + oy) * WOUT + ox] = a[k];
      continue;
    }
    KIRARI_STORE(dst, TY, t_index_space(yd, sb, SPACE_CRD == 1u, n, co, oy, ox), finish(a[k], n, co, oy, ox))
  }
}

void main() {
  const uint t = gl_LocalInvocationIndex;
  const uint tq = t % QCOLS;
  const uint tp = t / QCOLS;
  const uint pixels = HOUT * WOUT;
  const uint m0 = gl_WorkGroupID.x * TM;
  const uint split = gl_WorkGroupID.z % SPLIT;
  const uint zb = gl_WorkGroupID.z / SPLIT;
  const uint n = zb / BLOCKS;
  const uint block = zb % BLOCKS;
  const uint chunks = (CING + KC - 1u) / KC;
  const uint steps = KH * KW * chunks;
  const uint per = (steps + SPLIT - 1u) / SPLIT;
  const uint s_lo = min(steps, split * per);
  const uint s_hi = min(steps, s_lo + per);
  // acc[(g × PIX + r) × 4 + p]: pixel p of package tp + g × PROWS, quad tq + r × QCOLS (packages and quads of
  // an invocation spaced out: reads without conflicts).
  vec4 acc[4u * PIX * TPG];
  [[unroll]] for (uint a = 0u; a < 4u * PIX * TPG; ++a) acc[a] = vec4(0.0);
  for (uint s = s_lo; s < s_hi; ++s) {
    const uint tap = s / chunks;
    const uint c0 = (s % chunks) * KC;
    const uint ky = tap / KW;
    const uint kx = tap % KW;
    // x: PGROUPS packages of 4 pixels × two packages of eight channels, each written as 8 uvec2 [k][package];
    // outside the frame, beyond cin or the pixels, 0.
    for (uint i = t; i < PGROUPS * 2u; i += gl_WorkGroupSize.x) {
      const uint g = i >> 1u;
      const uint h = i & 1u;
      const uint c = c0 + h * 8u;
      // The 4 pixels of a package (m0 and g × 4 multiples of 4) fit on one row when WOUT is a multiple of 4:
      // one division instead of four. Unsigned coordinates: a negative one becomes large, a single comparison
      // per axis.
      const uint mg = m0 + g * 4u;
      const uint oyg = mg / WOUT;
      const uint oxg = mg % WOUT;
      uvec4 v[4];
      [[unroll]] for (uint j = 0u; j < 4u; ++j) {
        const uint m = mg + j;
        const uint oy = WOUT % 4u == 0u ? oyg : m / WOUT;
        const uint ox = WOUT % 4u == 0u ? oxg + j : m % WOUT;
        const uint iy = oy * SH + ky * DH - PT;
        const uint ix = ox * SW + kx * DW - PL;
        const bool inside = m < pixels && c < CING && iy < HIN && ix < WIN;
        const uint at = inside ? (((n * HIN + iy) * WIN + ix) * CXP + c) / 8u : 0u;
        const uvec4 x = src_v.v[at];  // unguarded read, like those of the direct kernel
        v[j] = inside ? x : uvec4(0u);
      }
#ifdef KIRARI_CONV_DOT2
      [[unroll]] for (uint k2 = 0u; k2 < 4u; ++k2) {
        const uint cc = c + 2u * k2;
        // Even channel in the low half, odd in the high half; padding channels (beyond cin): 0.
        const uint keep = cc + 1u < CING ? 0xFFFFFFFFu : cc < CING ? 0xFFFFu : 0u;
        tile_a2[(h * 4u + k2) * PGROUPS + g] = uvec4(v[0][k2], v[1][k2], v[2][k2], v[3][k2]) & keep;
      }
#else
      [[unroll]] for (uint k2 = 0u; k2 < 4u; ++k2) {
        const uint k = h * 8u + 2u * k2;
        // Low half: even channel, high half: odd; padding channels (beyond cin): 0.
        const uvec2 lo = uvec2((v[0][k2] & 0xFFFFu) | (v[1][k2] << 16u), (v[2][k2] & 0xFFFFu) | (v[3][k2] << 16u));
        const uvec2 hi =
            uvec2((v[0][k2] >> 16u) | (v[1][k2] & 0xFFFF0000u), (v[2][k2] >> 16u) | (v[3][k2] & 0xFFFF0000u));
        tile_a[k * PGROUPS + g] = c + 2u * k2 < CING ? lo : uvec2(0u);
        tile_a[(k + 1u) * PGROUPS + g] = c + 2u * k2 + 1u < CING ? hi : uvec2(0u);
      }
#endif
    }
    const uint row = ((block * KH + ky) * KW + kx) * CINGW * QUADS;
#ifdef KIRARI_CONV_DOT2
    // Output j: the even channel in the low half, the odd one in the high half.
    for (uint i = t; i < (KC / 2u) * QUADS; i += gl_WorkGroupSize.x) {
      const uint ci = c0 + 2u * (i / QUADS);
      const uint q = i % QUADS;
      const uvec4 w = weight_pairs(row, min(ci, CINGW - 2u), q);  // unguarded read, discarded beyond cin
      tile_b2[i] = ci < CING ? w : uvec4(0u);
    }
#else
    for (uint i = t; i < KC * QUADS; i += gl_WorkGroupSize.x) {
      const uint ci = c0 + i / QUADS;
      const vec4 w = weight4(row, min(ci, CING - 1u), i % QUADS);  // unguarded read, discarded beyond cin
      tile_b[i] = ci < CING ? w : vec4(0.0);
    }
#endif
    barrier();
#ifdef KIRARI_CONV_DOT2
    [[unroll]] for (uint k2 = 0u; k2 < KC / 2u; ++k2) {
      [[unroll]] for (uint g = 0u; g < TPG; ++g) {
        const uvec4 a = tile_a2[k2 * PGROUPS + tp + g * PROWS];
        [[unroll]] for (uint r = 0u; r < PIX; ++r) {
          const uvec4 w = tile_b2[k2 * QUADS + tq + r * QCOLS];
          const uint o = (g * PIX + r) * 4u;
          [[unroll]] for (uint p = 0u; p < 4u; ++p) acc[o + p] = dot2_quad(unpackFloat2x16(a[p]), w, acc[o + p]);
        }
      }
    }
#else
    [[unroll]] for (uint k = 0u; k < KC; ++k) {
      [[unroll]] for (uint g = 0u; g < TPG; ++g) {
        const uvec2 ah = tile_a[k * PGROUPS + tp + g * PROWS];
        const vec4 a = vec4(unpackHalf2x16(ah.x), unpackHalf2x16(ah.y));
        [[unroll]] for (uint r = 0u; r < PIX; ++r) {
          const vec4 w = tile_b[k * QUADS + tq + r * QCOLS];
          const uint o = (g * PIX + r) * 4u;
          acc[o] += a.x * w;
          acc[o + 1u] += a.y * w;
          acc[o + 2u] += a.z * w;
          acc[o + 3u] += a.w * w;
        }
      }
    }
#endif
    barrier();
  }
  [[unroll]] for (uint g = 0u; g < TPG; ++g) {
    [[unroll]] for (uint r = 0u; r < PIX; ++r) {
      const uint c4 = block * 4u * QUADS + 4u * (tq + r * QCOLS);
      [[unroll]] for (uint p = 0u; p < 4u; ++p) {
        const uint m = m0 + (tp + g * PROWS) * 4u + p;
        if (m < pixels) store_quad(acc[(g * PIX + r) * 4u + p], n, split, c4, m / WOUT, m % WOUT);
      }
    }
  }
}
#elif defined(KIRARI_CONV_DW)
// Per-channel variant (KIRARI_CONV_DW, depthwise Conv: one input channel per output channel, float16 input in
// Nhwc16): each invocation computes one quad of channels of a pixel, neighbouring invocations the
// neighbouring quads of the same pixel, hence contiguous 8-byte reads; the direct kernel, one channel per
// workgroup, only kept one in four and read 2 bytes per pixel. Weights stored like those of the direct kernel
// with one quad ([channel][kh][kw][4], only the first value counts).
layout(std430, binding = 0) readonly buffer SourceD { uvec2 v[]; } src_d;
const uint QN = (COUT + 3u) / 4u;

void main() {
  const uint i = gl_GlobalInvocationID.x;
  const uint n = gl_WorkGroupID.z;
  if (i >= HOUT * WOUT * QN) return;
  const uint c4 = (i % QN) * 4u;
  const uint pix = i / QN;
  const uint oy = pix / WOUT;
  const uint ox = pix % WOUT;
  vec4 acc = vec4(0.0);
  // Unguarded reads, discarded outside the frame or beyond cout (like the direct kernel, below): neither an
  // execution region nor a wait per tap.
  for (uint ky = 0u; ky < KH; ++ky) {
    const int iy = int(oy * SH + ky * DH) - int(PT);
    const bool row_in = iy >= 0 && iy < int(HIN);
    for (uint kx = 0u; kx < KW; ++kx) {
      const int ix = int(ox * SW + kx * DW) - int(PL);
      const bool tap_in = row_in && ix >= 0 && ix < int(WIN);
      const uvec2 raw = src_d.v[tap_in ? (((n * HIN + uint(iy)) * WIN + uint(ix)) * CXP + c4) / 4u : 0u];
      const vec4 xv = tap_in ? vec4(unpackHalf2x16(raw.x), unpackHalf2x16(raw.y)) : vec4(0.0);
      const uint tap = ky * KW + kx;
      vec4 wv;
      for (uint k = 0u; k < 4u; ++k) {
        const float w = float(weights.w[min(c4 + k, COUT - 1u) * KH * KW + tap].x);
        wv[k] = c4 + k < COUT ? w : 0.0;
      }
      acc += xv * wv;
    }
  }
  const uint sb = SPACE > 1u ? SPACE : 1u;
  const TDesc yd = TDesc(N, COUT / (sb * sb), HOUT * sb, WOUT * sb, LY, CYP);
  if (TY == 1u && LY == 1u && SPACE <= 1u && c4 + 3u < COUT) {
    dst_q.v[t_index(yd, n, c4, oy, ox) / 4u] = to_half4(finish4(acc, n, c4, oy, ox));
    return;
  }
  for (uint k = 0u; k < 4u; ++k) {
    const uint co = c4 + k;
    if (co < COUT)
      KIRARI_STORE(dst, TY, t_index_space(yd, sb, SPACE_CRD == 1u, n, co, oy, ox), finish(acc[k], n, co, oy, ox))
  }
}
#else
void main() {
  const TDesc xd = TDesc(N, CIN, HIN, WIN, LX, CXP);
  // The stored output: that of the fused DepthToSpace when SPACE > 1.
  const uint sb = SPACE > 1u ? SPACE : 1u;
  const TDesc yd = TDesc(N, COUT / (sb * sb), HOUT * sb, WOUT * sb, LY, CYP);
  uint ox0 = gl_GlobalInvocationID.x * PIX;
  uint oy = gl_WorkGroupID.y;
  // z: (n, group, channel block, slice of K), the slice fastest.
  uint split = gl_WorkGroupID.z % SPLIT;
  uint zb = gl_WorkGroupID.z / SPLIT;
  uint n = zb / (GROUPS * BLOCKS);
  uint gb = zb % (GROUPS * BLOCKS);
  // The slice's input channels, in multiples of 8 (uvec4 reads of the VEC path).
  const uint chunk = ((CING + SPLIT - 1u) / SPLIT + 7u) / 8u * 8u;
  uint c_lo = min(CING, split * chunk);
  uint c_hi = min(CING, c_lo + chunk);
  if (ox0 >= WOUT) return;
  uint g = gb / BLOCKS;
  uint first_out = (gb % BLOCKS) * 4u * QUADS;

  // acc[p * QUADS + q]: pixel ox0 + p, channels first_out + 4q to 4q + 3.
  vec4 acc[PIX * QUADS];
  for (uint a = 0u; a < PIX * QUADS; ++a) acc[a] = vec4(0.0);
  for (uint ky = 0u; ky < KH; ++ky) {
    int iy = int(oy * SH + ky * DH) - int(PT);
    if (iy < 0 || iy >= int(HIN)) continue;
    for (uint kx = 0u; kx < KW; ++kx) {
      // Input column of each pixel; outside the frame (or a pixel beyond the row), nothing. The reads are not
      // guarded: outside the frame, element 0 is read then discarded. Guarded, each read becomes under ACO an
      // execution region followed by its wait; unguarded, the compiler groups and unrolls them (Nchw pairs,
      // navi21: 209 instructions per pair instead of 109).
      int ix[PIX];
      bool inside[PIX];
      bool any = false;
      for (uint p = 0u; p < PIX; ++p) {
        ix[p] = int((ox0 + p) * SW + kx * DW) - int(PL);
        inside[p] = ix[p] >= 0 && ix[p] < int(WIN) && ox0 + p < WOUT;
        any = any || inside[p];
      }
      if (!any) continue;
      uint row = ((gb * KH + ky) * KW + kx) * CINGW * QUADS;
#ifdef KIRARI_NET_F16
      if (VEC) {
        // Eight channels per uvec4; the padding channels (beyond cin) are not read.
        uint base[PIX];
        for (uint p = 0u; p < PIX; ++p)
          base[p] = inside[p] ? (((n * HIN + uint(iy)) * WIN + uint(ix[p])) * CXP) / 8u : 0u;
        uint full = CING / 8u;
        uint c8_hi = min(full, c_hi / 8u);
#ifdef KIRARI_CONV_PACKED
        // Flush every VEC_FLUSH uvec4 and at the last one: the condition folds with specialization once the
        // loop is unrolled (without [[unroll]], ACO keeps it as a loop as soon as the flush is no longer at
        // every iteration).
        const uint c8_lo = c_lo / 8u;
        f16vec4 part[PIX * QUADS];
        for (uint a = 0u; a < PIX * QUADS; ++a) part[a] = f16vec4(0.0);
        [[unroll]] for (uint c8 = c8_lo; c8 < c8_hi; ++c8) {
          uvec4 packed[PIX];
          for (uint p = 0u; p < PIX; ++p) {
            const uvec4 v = src_v.v[base[p] + c8];
            packed[p] = inside[p] ? v : uvec4(0u);
          }
          for (uint h = 0u; h < 4u; ++h) {
            uint ci = c8 * 8u + 2u * h;
            for (uint q = 0u; q < QUADS; ++q) {
              f16vec4 w0 = weights.w[row + ci * QUADS + q];
              f16vec4 w1 = weights.w[row + (ci + 1u) * QUADS + q];
              for (uint p = 0u; p < PIX; ++p) {
                f16vec2 xv = unpackFloat2x16(packed[p][h]);
                if (IN_Q != 0.0) xv = f16vec2(quant_in(float(xv.x)), quant_in(float(xv.y)));  // like the tail
                part[p * QUADS + q] += xv.x * w0;
                part[p * QUADS + q] += xv.y * w1;
              }
            }
          }
          if ((c8 + 1u - c8_lo) % VEC_FLUSH == 0u || c8 + 1u == c8_hi) {
            for (uint a = 0u; a < PIX * QUADS; ++a) {
              acc[a] += clamp(vec4(part[a]), vec4(-60000.0), vec4(60000.0));
              part[a] = f16vec4(0.0);
            }
          }
        }
#elif defined(KIRARI_CONV_DOT2)
        // Paired products (Target::f16_dot2): x as Nhwc16 stores it, one pair of channels per word, against
        // the weights stored the same way. Never on a quantized Conv (IN_Q, lower_conv.cpp).
        for (uint c8 = c_lo / 8u; c8 < c8_hi; ++c8) {
          uvec4 packed[PIX];
          for (uint p = 0u; p < PIX; ++p) {
            const uvec4 v = src_v.v[base[p] + c8];
            packed[p] = inside[p] ? v : uvec4(0u);
          }
          for (uint h = 0u; h < 4u; ++h) {
            uint ci = c8 * 8u + 2u * h;
            for (uint q = 0u; q < QUADS; ++q) {
              const uvec4 wp = weight_pairs(row, ci, q);
              for (uint p = 0u; p < PIX; ++p)
                acc[p * QUADS + q] = dot2_quad(unpackFloat2x16(packed[p][h]), wp, acc[p * QUADS + q]);
            }
          }
        }
#else
        for (uint c8 = c_lo / 8u; c8 < c8_hi; ++c8) {
          uvec4 packed[PIX];
          for (uint p = 0u; p < PIX; ++p) {
            const uvec4 v = src_v.v[base[p] + c8];
            packed[p] = inside[p] ? v : uvec4(0u);
          }
          for (uint h = 0u; h < 4u; ++h) {
            uint ci = c8 * 8u + 2u * h;
            for (uint q = 0u; q < QUADS; ++q) {
              vec4 w0 = weights.w[row + ci * QUADS + q];
              vec4 w1 = weights.w[row + (ci + 1u) * QUADS + q];
              for (uint p = 0u; p < PIX; ++p) {
                vec2 xv = unpackHalf2x16(packed[p][h]);
                if (IN_Q != 0.0) xv = vec2(quant_in(xv.x), quant_in(xv.y));
                acc[p * QUADS + q] += xv.x * w0;
                acc[p * QUADS + q] += xv.y * w1;
              }
            }
          }
        }
#endif
        for (uint ci = max(full * 8u, c_lo); ci < c_hi; ++ci) {
          float xv[PIX];
          for (uint p = 0u; p < PIX; ++p) {
            const uint at = inside[p] ? t_index(xd, n, ci, uint(iy), uint(ix[p])) : 0u;
            const float v = quant_in(KIRARI_LOAD(src, TX, at));
            xv[p] = inside[p] ? v : 0.0;
          }
          for (uint q = 0u; q < QUADS; ++q) {
            vec4 wv = weight4(row, ci, q);
            for (uint p = 0u; p < PIX; ++p) acc[p * QUADS + q] += xv[p] * wv;
          }
        }
        continue;
      }
#endif
#ifdef KIRARI_CONV_PACKED
      for (uint c0 = c_lo; c0 < c_hi; c0 += SCALAR_FLUSH) {
        f16vec4 part[PIX * QUADS];
        for (uint a = 0u; a < PIX * QUADS; ++a) part[a] = f16vec4(0.0);
        uint c1 = min(c0 + SCALAR_FLUSH, c_hi);
        for (uint ci = c0; ci < c1; ++ci) {
          float16_t xv[PIX];
          for (uint p = 0u; p < PIX; ++p) {
            const uint at = inside[p] ? t_index(xd, n, g * CING + ci, uint(iy), uint(ix[p])) : 0u;
            const float16_t v = float16_t(quant_in(KIRARI_LOAD(src, TX, at)));
            xv[p] = inside[p] ? v : float16_t(0.0);
          }
          for (uint q = 0u; q < QUADS; ++q) {
            f16vec4 wv = weights.w[row + ci * QUADS + q];
            for (uint p = 0u; p < PIX; ++p) part[p * QUADS + q] += xv[p] * wv;
          }
        }
        for (uint a = 0u; a < PIX * QUADS; ++a) acc[a] += clamp(vec4(part[a]), vec4(-60000.0), vec4(60000.0));
      }
#else
#ifdef KIRARI_CONV_DOT2
      // Outside the VEC path (x in Nchw, groups): the two channels of a pair each read from its plane,
      // against the weights stored the same way; c_lo is even (a multiple of 8), a last channel alone (odd
      // cin) has 0 as its neighbour. A single loop: followed by a tail channel by channel, lavapipe (LLVM 20)
      // crashed at execution.
      for (uint ci = c_lo; ci < c_hi; ci += 2u) {
        const bool pair = ci + 1u < c_hi;
        uint xv[PIX];
        for (uint p = 0u; p < PIX; ++p) {
          const uint at = inside[p] ? t_index(xd, n, g * CING + ci, uint(iy), uint(ix[p])) : 0u;
          const uint next = inside[p] && pair ? t_index(xd, n, g * CING + ci + 1u, uint(iy), uint(ix[p])) : 0u;
          const vec2 v = vec2(KIRARI_LOAD(src, TX, at), pair ? KIRARI_LOAD(src, TX, next) : 0.0);
          xv[p] = inside[p] ? packHalf2x16(v) : 0u;  // exact: x in float16 (lower_conv.cpp)
        }
        for (uint q = 0u; q < QUADS; ++q) {
          const uvec4 wp = weight_pairs(row, ci, q);
          for (uint p = 0u; p < PIX; ++p)
            acc[p * QUADS + q] = dot2_quad(unpackFloat2x16(xv[p]), wp, acc[p * QUADS + q]);
        }
      }
#else
      for (uint ci = c_lo; ci < c_hi; ++ci) {
        float xv[PIX];
        for (uint p = 0u; p < PIX; ++p) {
          const uint at = inside[p] ? t_index(xd, n, g * CING + ci, uint(iy), uint(ix[p])) : 0u;
          const float v = quant_in(KIRARI_LOAD(src, TX, at));
          xv[p] = inside[p] ? v : 0.0;
        }
        for (uint q = 0u; q < QUADS; ++q) {
          vec4 wv = weight4(row, ci, q);
          for (uint p = 0u; p < PIX; ++p) acc[p * QUADS + q] += xv[p] * wv;
        }
      }
#endif
#endif
    }
  }

  for (uint p = 0u; p < PIX; ++p) {
    uint ox = ox0 + p;
    if (ox >= WOUT) break;
    for (uint q = 0u; q < QUADS; ++q) {
      const uint c4 = first_out + 4u * q;
#ifdef KIRARI_NET_F16
      // A whole quad: one 8-byte write; two neighbouring quads in packed fp16: one 16-byte write.
      if (WIDE && c4 + 3u < COUTG) {
        const uint at = t_index(yd, n, c4, oy, ox);
        const vec4 o4 = finish4(acc[p * QUADS + q], n, c4, oy, ox);
#ifdef KIRARI_CONV_PACKED
        if (QUADS % 2u == 0u && q % 2u == 0u && c4 + 7u < COUTG) {
          dst_o.v[at / 8u] = half8_bits(o4, finish4(acc[p * QUADS + q + 1u], n, c4 + 4u, oy, ox));
          ++q;
          continue;
        }
#endif
        dst_q.v[at / 4u] = to_half4(o4);
        continue;
      }
#endif
      for (uint k = 0u; k < 4u; ++k) {
        uint o = c4 + k;
        if (o >= COUTG) continue;
        uint co = g * COUTG + o;
        if (SPLIT > 1u) {
          // Raw partial sum: the epilogue waits for the sum of the slices (net_conv_reduce).
          partial.v[(((split * N + n) * COUT + co) * HOUT + oy) * WOUT + ox] = acc[p * QUADS + q][k];
          continue;
        }
        KIRARI_STORE(dst, TY, t_index_space(yd, sb, SPACE_CRD == 1u, n, co, oy, ox), finish(acc[p * QUADS + q][k], n, co, oy, ox))
      }
    }
  }
}
#endif
