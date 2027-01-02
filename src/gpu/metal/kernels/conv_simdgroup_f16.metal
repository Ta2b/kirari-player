// Native Metal 3 simdgroup_half8x8 2D convolution on NHWC-16 FP16 tensors for Apple Silicon (M1-M4).
// Uses threadgroup row tiling (16 + KW - 1 pixels cached per (ic, kh) row) and 2 output tiles (16 channels)
// per simdgroup, staying strictly within Apple's 96/128 register budget per thread.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct ConvParams {
  uint h_in;
  uint w_in;
  uint h_out;
  uint w_out;
  uint c_in;
  uint c_out;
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

// Each simdgroup (32 threads) computes one 8x8 output tile (8 pixels x 8 output channels).
// Two simdgroups side by side cover 16 pixels x 8 channels, or 8 pixels x 16 channels.
// Weights: [COUT/8][CIN/8][KH*KW][8][8] half (row-major).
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
  const uint taps = p.kh * p.kw;
  const uint x0 = gid.x * 8u;
  const uint y = gid.y;
  if (y >= p.h_out) return;
  const uint oc_tile0 = (gid.z % ((tiles_o + 1u) >> 1u)) * 2u;
  const uint oc_tile1 = oc_tile0 + 1u;
  const bool has_tile1 = oc_tile1 < tiles_o;
  const uint n = gid.z / ((tiles_o + 1u) >> 1u);

  threadgroup half x_tile[24 * 8];  // Up to 7 * sw + kw (21 for sw=2, kw=7) pixels x 8 channels
  threadgroup half x_strided[8 * 8];

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint ic = 0u; ic < tiles_c; ++ic) {
    for (uint kh = 0u; kh < p.kh; ++kh) {
      const int ih = int(y * p.sh + kh * p.dh) - int(p.pt);
      const bool row_ok = ih >= 0 && uint(ih) < p.h_in;
      const uint span = 7u * p.sw + p.kw;
      for (uint idx = tid; idx < span * 8u; idx += 32u) {
        const uint px = idx >> 3u;
        const uint ch = idx & 7u;
        const int iw = int(x0 * p.sw + px) - int(p.pl);
        const bool ok = row_ok && iw >= 0 && uint(iw) < p.w_in;
        if (ok) {
          const ulong base = ((ulong(n) * p.h_in + uint(ih)) * p.w_in + uint(iw)) * p.c_in + ic * 8u + ch;
          x_tile[idx] = src[base];
        } else {
          x_tile[idx] = half(0.0h);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint kw = 0u; kw < p.kw; ++kw) {
        simdgroup_half8x8 x_mat;
        if (p.sw == 1u) {
          simdgroup_load(x_mat, x_tile + kw * 8u, 8);
        } else {
          for (uint idx = tid; idx < 64u; idx += 32u) {
            const uint p_i = idx >> 3u;
            const uint ch = idx & 7u;
            x_strided[idx] = x_tile[(p_i * p.sw + kw) * 8u + ch];
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          simdgroup_load(x_mat, x_strided, 8);
        }
        const uint tap = kh * p.kw + kw;
        {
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

  for (uint t = 0u; t < (has_tile1 ? 2u : 1u); ++t) {
    const uint oc_tile = t == 0u ? oc_tile0 : oc_tile1;
    threadgroup float f_tile[8 * 8];
    simdgroup_store(t == 0u ? acc0 : acc1, f_tile, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 64u; idx += 32u) {
      const uint px = idx >> 3u;
      const uint ch = idx & 7u;
      const uint ox = x0 + px;
      if (ox < p.w_out) {
        const uint oc = oc_tile * 8u + ch;
        const ulong off = ((ulong(n) * p.h_out + y) * p.w_out + ox) * p.c_out + oc;
        float v = f_tile[idx] + bias[oc];
        if (p.has_residual != 0u) v += float(residual[off]);
        dst[off] = half(activate_val(v, p, slope, oc));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    (void)sg_id;
  }
}
