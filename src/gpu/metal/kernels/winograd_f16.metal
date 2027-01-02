// Winograd F(2x2, 3x3) FP16 convolution v2 for Apple Silicon (M1-M4) using 2 simdgroups (64 threads)
// per threadgroup. Computes 8 spatial 2x2 tiles (16x2 output pixels) x 16 output channels per TG,
// sharing the transformed input patch x_t across both simdgroups (2x input & bandwidth reuse).
// Supports padded-8 channels and fused in_slope/residual/activation/SPAN gate.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct WinogradParams {
  uint h;
  uint w;
  uint c_in;        // padded to multiple of 8
  uint c_out;       // padded to multiple of 8
  uint act;
  float alpha;
  float lo;
  float hi;
  uint has_residual;
  uint c_in_real;
  uint c_out_real;
  float in_slope;
  uint has_gate;    // 0=none, 1=mul src, 2=mul (src + residual)
};

static inline float activate_wino(float v, constant WinogradParams& p, device const float* slope, uint oc) {
  if (p.act == 1u) return max(v, 0.0f);
  if (p.act == 2u) return v < 0.0f ? v * p.alpha : v;
  if (p.act == 3u) return v < 0.0f ? v * slope[oc] : v;
  if (p.act == 4u) return 1.0f / (1.0f + fast::exp2(-v * 1.4426950408889634f));
  if (p.act == 5u) return tanh(clamp(v, -15.0f, 15.0f));
  if (p.act == 6u) return clamp(v, p.lo, p.hi);
  return v;
}

// Pre-transformed weights: [16][COUT_PAD/8][CIN_PAD/8][8 oc][8 ic] half.
// Grid: (ceil(tiles_w / 8), tiles_h, n * ceil((c_out_pad / 8) / 2)), Threadgroup: (64, 1, 1).
kernel void winograd_f2x2_f16(
    device const half* src [[buffer(0)]],
    device const half* w_trans [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const half* residual [[buffer(3)]],
    device const float* slope [[buffer(4)]],
    device half* dst [[buffer(5)]],
    constant WinogradParams& p [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]) {
  const uint tiles_w = (p.w + 1u) >> 1u;
  const uint tiles_c = p.c_in >> 3u;
  const uint tiles_o = p.c_out >> 3u;
  const uint tiles_o_pairs = (tiles_o + 1u) >> 1u;
  const uint base_tx = gid.x * 8u;
  const uint base_ty = gid.y;
  const uint oc_tile = (gid.z % tiles_o_pairs) * 2u + sg_id;
  const bool has_oc = oc_tile < tiles_o;
  const uint n = gid.z / tiles_o_pairs;

  threadgroup half x_t[16 * 64];        // 2 KB shared across both simdgroups
  threadgroup float acc_f[2][16 * 64];  // 8 KB (1 per simdgroup)

  simdgroup_float8x8 acc[16];
  for (uint pt = 0u; pt < 16u; ++pt) {
    acc[pt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  // All 64 threads cooperate: 1 (local_t, local_c) per thread!
  const uint local_t_load = tid >> 3u;
  const uint local_c_load = tid & 7u;
  const uint tx_load = base_tx + local_t_load;

  for (uint ic = 0u; ic < tiles_c; ++ic) {
    const uint global_c = ic * 8u + local_c_load;
    const bool c_ok = global_c < p.c_in_real;
    float d[4][4];
    for (uint r = 0u; r < 4u; ++r) {
      const int iy = int(base_ty * 2u + r) - 1;
      const bool y_ok = iy >= 0 && uint(iy) < p.h;
      for (uint c = 0u; c < 4u; ++c) {
        const int ix = int(tx_load * 2u + c) - 1;
        if (c_ok && y_ok && ix >= 0 && uint(ix) < p.w) {
          const ulong off = ((ulong(n) * p.h + uint(iy)) * p.w + uint(ix)) * p.c_in + global_c;
          float v = float(src[off]);
          if (p.in_slope < 1.0f && v < 0.0f) v *= p.in_slope;
          d[r][c] = v;
        } else {
          d[r][c] = 0.0f;
        }
      }
    }
    // B^T * d * B
    float bt[4][4];
    for (uint c = 0u; c < 4u; ++c) {
      bt[0][c] = d[0][c] - d[2][c];
      bt[1][c] = d[1][c] + d[2][c];
      bt[2][c] = d[2][c] - d[1][c];
      bt[3][c] = d[1][c] - d[3][c];
    }
    for (uint r = 0u; r < 4u; ++r) {
      x_t[(r * 4u + 0u) * 64u + local_t_load * 8u + local_c_load] = half(bt[r][0] - bt[r][2]);
      x_t[(r * 4u + 1u) * 64u + local_t_load * 8u + local_c_load] = half(bt[r][1] + bt[r][2]);
      x_t[(r * 4u + 2u) * 64u + local_t_load * 8u + local_c_load] = half(bt[r][2] - bt[r][1]);
      x_t[(r * 4u + 3u) * 64u + local_t_load * 8u + local_c_load] = half(bt[r][1] - bt[r][3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (has_oc) {
      for (uint pt = 0u; pt < 16u; ++pt) {
        simdgroup_half8x8 xm;
        simdgroup_load(xm, x_t + pt * 64u, 8);
        simdgroup_half8x8 wm;
        const ulong w_off = ulong((pt * tiles_o + oc_tile) * tiles_c + ic) * 64ul;
        simdgroup_load(wm, w_trans + w_off, 8, ulong2(0), true);
        simdgroup_multiply_accumulate(acc[pt], xm, wm, acc[pt]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!has_oc) return;
  for (uint pt = 0u; pt < 16u; ++pt) {
    simdgroup_store(acc[pt], acc_f[sg_id] + pt * 64u, 8);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Inverse transform A^T * M * A -> 2x2 output pixels for each of the 8 tiles.
  const uint lane = tid & 31u;
  const uint local_t = lane >> 2u;
  const uint ch_pair = (lane & 3u) * 2u;
  const uint tx = base_tx + local_t;
  if (tx >= tiles_w) return;

  for (uint sub_c = 0u; sub_c < 2u; ++sub_c) {
    const uint local_c = ch_pair + sub_c;
    const uint oc = oc_tile * 8u + local_c;
    const bool oc_real = oc < p.c_out_real;
    float m[4][4];
    for (uint pt = 0u; pt < 16u; ++pt) {
      m[pt >> 2u][pt & 3u] = acc_f[sg_id][pt * 64u + local_t * 8u + local_c];
    }
    float at[2][4];
    for (uint c = 0u; c < 4u; ++c) {
      at[0][c] = m[0][c] + m[1][c] + m[2][c];
      at[1][c] = m[1][c] - m[2][c] - m[3][c];
    }
    const float b = oc_real ? bias[oc] : 0.0f;
    for (uint r = 0u; r < 2u; ++r) {
      const uint oy = base_ty * 2u + r;
      if (oy >= p.h) continue;
      const float o0 = at[r][0] + at[r][1] + at[r][2] + b;
      const float o1 = at[r][1] - at[r][2] - at[r][3] + b;
      const uint ox0 = tx * 2u;
      if (ox0 < p.w) {
        const ulong off = ((ulong(n) * p.h + oy) * p.w + ox0) * p.c_out + oc;
        if (oc_real) {
          float v = o0 + (p.has_residual != 0u ? float(residual[off]) : 0.0f);
          v = activate_wino(v, p, slope, oc);
          if (p.has_gate != 0u) {
            const float r_val = (p.has_gate == 2u) ? float(residual[off]) : 0.0f;
            v *= float(src[off]) + r_val;
          }
          dst[off] = half(v);
        } else {
          dst[off] = half(0.0h);
        }
      }
      if (ox0 + 1u < p.w) {
        const ulong off = ((ulong(n) * p.h + oy) * p.w + ox0 + 1u) * p.c_out + oc;
        if (oc_real) {
          float v = o1 + (p.has_residual != 0u ? float(residual[off]) : 0.0f);
          v = activate_wino(v, p, slope, oc);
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
  }
}
