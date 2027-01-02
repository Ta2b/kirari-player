// Native Metal 3 simdgroup_half8x8 2D convolution v2 on NHWC-8 padded FP16 tensors for Apple Silicon (M1-M4).
// Uses 4 simdgroups (128 threads) per threadgroup: 2 spatial rows x 4 output-channel tiles (32 channels),
// sharing each row's input halo tile across 2 simdgroups for 2x global memory reuse.
// Supports stride 1-2, kw <= 7, padded-8 channels, and fused in_slope/residual/activation/SPAN gate.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct ConvParams {
  uint h_in;
  uint w_in;
  uint h_out;
  uint w_out;
  uint c_in;        // padded to multiple of 8
  uint c_out;       // padded to multiple of 8
  uint kh;
  uint kw;
  uint sh;
  uint sw;
  uint dh;
  uint dw;
  uint pt;
  uint pl;
  uint act;
  float alpha;
  float lo;
  float hi;
  uint has_residual;
  uint c_in_real;
  uint c_out_real;
  float in_slope;
  uint has_gate;    // 0=none, 1=mul src, 2=mul (src + residual)
  uint space;       // reserved (1)
};

static inline float activate_val(float v, constant ConvParams& p, device const float* slope, uint oc) {
  if (p.act == 1u) return max(v, 0.0f);
  if (p.act == 2u) return v < 0.0f ? v * p.alpha : v;
  if (p.act == 3u) return v < 0.0f ? v * slope[oc] : v;
  if (p.act == 4u) return 1.0f / (1.0f + fast::exp2(-v * 1.4426950408889634f));
  if (p.act == 5u) return tanh(clamp(v, -15.0f, 15.0f));
  if (p.act == 6u) return clamp(v, p.lo, p.hi);
  return v;
}

// Weights: [COUT_PAD/8][CIN_PAD/8][KH*KW][8][8] half (row-major).
// Grid: (ceil(w_out / 8), ceil(h_out / 2), n * ceil((c_out_pad / 8) / 4)), Threadgroup: (128, 1, 1).
kernel void conv_simdgroup_f16(
    device const half* src [[buffer(0)]],
    device const half* weights [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const half* residual [[buffer(3)]],
    device const float* slope [[buffer(4)]],
    device half* dst [[buffer(5)]],
    constant ConvParams& p [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]) {
  const uint tiles_c = p.c_in >> 3u;
  const uint tiles_o = p.c_out >> 3u;
  const uint tiles_o_groups = (tiles_o + 3u) >> 2u;
  const uint taps = p.kh * p.kw;
  const uint x0 = gid.x * 8u;
  const uint sg_y = sg_id >> 1u;   // 0..1 -> output row offset
  const uint sg_c = sg_id & 1u;    // 0..1 -> 16-channel output pair
  const uint y = gid.y * 2u + sg_y;
  const uint y_ok = (y < p.h_out) ? 1u : 0u;
  const uint oc_base = (gid.z % tiles_o_groups) * 4u;
  const uint oc_tile0 = oc_base + sg_c * 2u;
  const uint oc_tile1 = oc_tile0 + 1u;
  const bool has_tile0 = oc_tile0 < tiles_o;
  const bool has_tile1 = oc_tile1 < tiles_o;
  const uint n = gid.z / tiles_o_groups;
  const uint lane = tid & 31u;
  const uint lane_in_row = sg_c * 32u + lane;  // 64 threads cooperate per spatial row

  // 2 rows x up to (7 * 2 + 7 = 21 <= 24) pixels x 8 channels = 3 KB.
  threadgroup half x_tile[2][24 * 8];
  threadgroup half x_strided[2][8 * 8];
  threadgroup float f_tile[4][64];

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint span = 7u * p.sw + p.kw;
  for (uint ic = 0u; ic < tiles_c; ++ic) {
    for (uint kh = 0u; kh < p.kh; ++kh) {
      const int ih = int(y * p.sh + kh * p.dh) - int(p.pt);
      const bool row_ok = (y_ok != 0u) && ih >= 0 && uint(ih) < p.h_in;
      for (uint idx = lane_in_row; idx < span * 8u; idx += 64u) {
        const uint px = idx >> 3u;
        const uint ch = idx & 7u;
        const uint global_c = ic * 8u + ch;
        const int iw = int(x0 * p.sw + px) - int(p.pl);
        const bool ok = row_ok && iw >= 0 && uint(iw) < p.w_in && global_c < p.c_in_real;
        half xv = half(0.0h);
        if (ok) {
          const ulong base = ((ulong(n) * p.h_in + uint(ih)) * p.w_in + uint(iw)) * p.c_in + global_c;
          float v = float(src[base]);
          if (p.in_slope < 1.0f && v < 0.0f) v *= p.in_slope;
          xv = half(v);
        }
        x_tile[sg_y][idx] = xv;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint kw = 0u; kw < p.kw; ++kw) {
        simdgroup_half8x8 x_mat;
        if (p.sw == 1u) {
          simdgroup_load(x_mat, x_tile[sg_y] + kw * 8u, 8);
        } else {
          for (uint idx = lane_in_row; idx < 64u; idx += 64u) {
            const uint p_i = idx >> 3u;
            const uint ch = idx & 7u;
            x_strided[sg_y][idx] = x_tile[sg_y][(p_i * p.sw + kw) * 8u + ch];
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          simdgroup_load(x_mat, x_strided[sg_y], 8);
        }
        const uint tap = kh * p.kw + kw;
        if (has_tile0) {
          const ulong w_off = ulong((oc_tile0 * tiles_c + ic) * taps + tap) * 64ul;
          simdgroup_half8x8 w_mat;
          simdgroup_load(w_mat, weights + w_off, 8, ulong2(0), true);
          simdgroup_multiply_accumulate(acc0, x_mat, w_mat, acc0);
        }
        if (has_tile1) {
          const ulong w_off = ulong((oc_tile1 * tiles_c + ic) * taps + tap) * 64ul;
          simdgroup_half8x8 w_mat;
          simdgroup_load(w_mat, weights + w_off, 8, ulong2(0), true);
          simdgroup_multiply_accumulate(acc1, x_mat, w_mat, acc1);
        }
        if (p.sw != 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (y_ok == 0u) return;
  for (uint t = 0u; t < 2u; ++t) {
    const bool active = (t == 0u) ? has_tile0 : has_tile1;
    if (!active) continue;
    const uint oc_tile = (t == 0u) ? oc_tile0 : oc_tile1;
    simdgroup_store((t == 0u) ? acc0 : acc1, f_tile[sg_id], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 64u; idx += 32u) {
      const uint px = idx >> 3u;
      const uint ch = idx & 7u;
      const uint ox = x0 + px;
      if (ox < p.w_out) {
        const uint oc = oc_tile * 8u + ch;
        const ulong off = ((ulong(n) * p.h_out + y) * p.w_out + ox) * p.c_out + oc;
        if (oc < p.c_out_real) {
          float v = f_tile[sg_id][idx] + bias[oc];
          if (p.has_residual != 0u) v += float(residual[off]);
          v = activate_val(v, p, slope, oc);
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
