// Dedicated 1x1 pointwise convolution on NHWC-8 padded FP16 tensors for Apple Silicon (M1-M4).
// Uses 4 simdgroups (128 threads) per threadgroup computing a 16-pixel x 32-channel output tile
// with 2x input reuse and 2x weight reuse, zero halo, and fused in_slope/residual/act/SPAN gate.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Conv1x1Params {
  uint pixels;       // n * h * w
  uint c_in_pad;     // padded to multiple of 8
  uint c_out_pad;    // padded to multiple of 8
  uint c_in_real;
  uint c_out_real;
  uint act;          // 0=none, 1=relu, 2=leaky, 3=prelu, 4=sigmoid, 5=tanh, 6=clamp
  float alpha;
  float lo;
  float hi;
  float in_slope;
  uint has_residual;
  uint has_gate;     // 0=none, 1=mul src, 2=mul (src + residual)
};

static inline float activate_1x1(float v, constant Conv1x1Params& p, device const float* slope, uint oc) {
  if (p.act == 1u) return max(v, 0.0f);
  if (p.act == 2u) return v < 0.0f ? v * p.alpha : v;
  if (p.act == 3u) return v < 0.0f ? v * slope[oc] : v;
  if (p.act == 4u) return 1.0f / (1.0f + fast::exp2(-v * 1.4426950408889634f));
  if (p.act == 5u) return tanh(clamp(v, -15.0f, 15.0f));
  if (p.act == 6u) return clamp(v, p.lo, p.hi);
  return v;
}

// Weights: [COUT_PAD/8][CIN_PAD/8][8 oc][8 ic] half (row-major).
// Grid: (ceil(pixels / 16), ceil((c_out_pad / 8) / 4), 1), Threadgroup: (128, 1, 1).
kernel void conv_1x1_simdgroup_f16(
    device const half* src [[buffer(0)]],
    device const half* weights [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const half* residual [[buffer(3)]],
    device const float* slope [[buffer(4)]],
    device half* dst [[buffer(5)]],
    constant Conv1x1Params& p [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]) {
  const uint tiles_c = p.c_in_pad >> 3u;
  const uint tiles_o = p.c_out_pad >> 3u;
  const uint px_base = gid.x * 16u;
  const uint oc_base = gid.y * 4u;

  const uint sg_p = sg_id >> 1u;  // 0..1 -> 8-pixel half
  const uint sg_c = sg_id & 1u;   // 0..1 -> 16-channel half
  const uint oc_tile0 = oc_base + sg_c * 2u;
  const uint oc_tile1 = oc_tile0 + 1u;
  const bool has_tile0 = oc_tile0 < tiles_o;
  const bool has_tile1 = oc_tile1 < tiles_o;

  threadgroup half x_tile[16 * 8];
  threadgroup float f_tile[4][64];

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  // Each of the 128 threads loads exactly 1 element of x_tile[16 * 8] per ic tile.
  const uint load_px = tid >> 3u;
  const uint load_ch = tid & 7u;
  const uint src_px = px_base + load_px;
  const bool px_ok = src_px < p.pixels;
  const ulong src_row = ulong(src_px) * p.c_in_pad;

  for (uint ic = 0u; ic < tiles_c; ++ic) {
    const uint ch = ic * 8u + load_ch;
    half xv = half(0.0h);
    if (px_ok && ch < p.c_in_real) {
      float v = float(src[src_row + ch]);
      if (p.in_slope < 1.0f && v < 0.0f) v *= p.in_slope;
      xv = half(v);
    }
    x_tile[tid] = xv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 x_mat;
    simdgroup_load(x_mat, x_tile + sg_p * 64u, 8);
    if (has_tile0) {
      const ulong w_off = ulong(oc_tile0 * tiles_c + ic) * 64ul;
      simdgroup_half8x8 w_mat;
      simdgroup_load(w_mat, weights + w_off, 8, ulong2(0), true);
      simdgroup_multiply_accumulate(acc0, x_mat, w_mat, acc0);
    }
    if (has_tile1) {
      const ulong w_off = ulong(oc_tile1 * tiles_c + ic) * 64ul;
      simdgroup_half8x8 w_mat;
      simdgroup_load(w_mat, weights + w_off, 8, ulong2(0), true);
      simdgroup_multiply_accumulate(acc1, x_mat, w_mat, acc1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint lane = tid & 31u;
  const uint out_px0 = px_base + sg_p * 8u;
  for (uint t = 0u; t < 2u; ++t) {
    const bool active = (t == 0u) ? has_tile0 : has_tile1;
    if (!active) continue;
    const uint oc_tile = (t == 0u) ? oc_tile0 : oc_tile1;
    simdgroup_store((t == 0u) ? acc0 : acc1, f_tile[sg_id], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = lane; idx < 64u; idx += 32u) {
      const uint local_p = idx >> 3u;
      const uint ch = idx & 7u;
      const uint out_px = out_px0 + local_p;
      if (out_px < p.pixels) {
        const uint oc = oc_tile * 8u + ch;
        const ulong off = ulong(out_px) * p.c_out_pad + oc;
        if (oc < p.c_out_real) {
          float v = f_tile[sg_id][idx] + bias[oc];
          if (p.has_residual != 0u) v += float(residual[off]);
          v = activate_1x1(v, p, slope, oc);
          if (p.has_gate != 0u) {
            const float r_val = (p.has_gate == 2u) ? float(residual[off]) : 0.0f;
            v *= float(src[off]) + r_val;
          }
          dst[off] = half(v);
        } else {
          dst[off] = half(0.0h);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
