// Winograd F(2x2, 3x3) stride-1 convolution on NHWC FP16 tensors using simdgroup_half8x8 (Metal 3/4).
// Each simdgroup transforms a 4x4 input tile for 2 output pixels x 2 output pixels across 8 tiles,
// performs 16 8x8 matrix multiplies in transformed space, and inverse-transforms to 8x8 outputs.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct WinogradParams {
  uint h;
  uint w;
  uint c_in;
  uint c_out;
  uint act;
  float alpha;
  float lo;
  float hi;
  uint has_residual;
};

static inline float activate_wino(float v, constant WinogradParams& p, device const float* slope, uint oc) {
  if (p.act == 1u) return max(v, 0.0f);
  if (p.act == 2u) return v < 0.0f ? v * p.alpha : v;
  if (p.act == 3u) return v < 0.0f ? v * slope[oc] : v;
  if (p.act == 4u) return 1.0f / (1.0f + fast::exp2(-v * 1.4426950408889634f));
  if (p.act == 5u) {
    const float e = fast::exp2(clamp(v, -10.0f, 10.0f) * 2.8853900817779268f);
    return (e - 1.0f) / (e + 1.0f);
  }
  if (p.act == 6u) return clamp(v, p.lo, p.hi);
  return v;
}

// Transformed weights layout: [16][COUT/8][CIN/8][8][8] half (pre-transformed by host B^T W B).
// Each threadgroup processes 8 Winograd 2x2 output tiles (32 output pixels) x 8 output channels.
kernel void winograd_f2x2_f16(
    device const half* src [[buffer(0)]],
    device const half* w_trans [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const half* residual [[buffer(3)]],
    device const float* slope [[buffer(4)]],
    device half* dst [[buffer(5)]],
    constant WinogradParams& p [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint tiles_w = (p.w + 1u) >> 1u;
  const uint tiles_h = (p.h + 1u) >> 1u;
  const uint tiles_c = p.c_in >> 3u;
  const uint tiles_o = p.c_out >> 3u;
  const uint oc_tile = gid.z % tiles_o;
  const uint n = gid.z / tiles_o;
  const uint base_tx = gid.x * 8u;
  const uint base_ty = gid.y;
  if (base_ty >= tiles_h) return;

  // 16 transformed planes x 8 tiles x 8 channels in threadgroup memory.
  threadgroup half x_t[16 * 8 * 8];
  threadgroup float acc_f[16 * 8 * 8];
  simdgroup_float8x8 acc[16];
  for (uint pt = 0u; pt < 16u; ++pt) {
    acc[pt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  for (uint ic = 0u; ic < tiles_c; ++ic) {
    // Transform 8 input 4x4 patches across 8 channels (4 threads per tile x 8 tiles = 32 lanes).
    const uint local_t = tid >> 2u;
    const uint ch_pair = (tid & 3u) * 2u;
    const uint tx = base_tx + local_t;
    const int x0 = int(tx * 2u) - 1;
    const int y0 = int(base_ty * 2u) - 1;

    for (uint sub_c = 0u; sub_c < 2u; ++sub_c) {
      const uint ch = ic * 8u + ch_pair + sub_c;
      float d[4][4];
      for (uint r = 0u; r < 4u; ++r) {
        const int iy = y0 + int(r);
        const bool ry = iy >= 0 && uint(iy) < p.h;
        for (uint c = 0u; c < 4u; ++c) {
          const int ix = x0 + int(c);
          const bool ok = ry && ix >= 0 && uint(ix) < p.w;
          if (ok) {
            const ulong off = ((ulong(n) * p.h + uint(iy)) * p.w + uint(ix)) * p.c_in + ch;
            d[r][c] = float(src[off]);
          } else {
            d[r][c] = 0.0f;
          }
        }
      }
      // B^T * d * B for F(2x2, 3x3).
      float bt[4][4];
      for (uint c = 0u; c < 4u; ++c) {
        bt[0][c] = d[0][c] - d[2][c];
        bt[1][c] = d[1][c] + d[2][c];
        bt[2][c] = d[2][c] - d[1][c];
        bt[3][c] = d[1][c] - d[3][c];
      }
      const uint local_c = ch_pair + sub_c;
      for (uint r = 0u; r < 4u; ++r) {
        x_t[(r * 4u + 0u) * 64u + local_t * 8u + local_c] = half(bt[r][0] - bt[r][2]);
        x_t[(r * 4u + 1u) * 64u + local_t * 8u + local_c] = half(bt[r][1] + bt[r][2]);
        x_t[(r * 4u + 2u) * 64u + local_t * 8u + local_c] = half(bt[r][2] - bt[r][1]);
        x_t[(r * 4u + 3u) * 64u + local_t * 8u + local_c] = half(bt[r][1] - bt[r][3]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pt = 0u; pt < 16u; ++pt) {
      simdgroup_half8x8 xm;
      simdgroup_load(xm, x_t + pt * 64u, 8);
      simdgroup_half8x8 wm;
      const ulong w_off = ulong((pt * tiles_o + oc_tile) * tiles_c + ic) * 64ul;
      simdgroup_load(wm, w_trans + w_off, 8, ulong2(0), true);
      simdgroup_multiply_accumulate(acc[pt], xm, wm, acc[pt]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint pt = 0u; pt < 16u; ++pt) {
    simdgroup_store(acc[pt], acc_f + pt * 64u, 8);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Inverse transform A^T * M * A -> 2x2 output pixels for each of the 8 tiles.
  const uint local_t = tid >> 2u;
  const uint ch_pair = (tid & 3u) * 2u;
  const uint tx = base_tx + local_t;
  if (tx >= tiles_w) return;

  for (uint sub_c = 0u; sub_c < 2u; ++sub_c) {
    const uint local_c = ch_pair + sub_c;
    const uint oc = oc_tile * 8u + local_c;
    float m[4][4];
    for (uint pt = 0u; pt < 16u; ++pt) {
      m[pt >> 2u][pt & 3u] = acc_f[pt * 64u + local_t * 8u + local_c];
    }
    float at[2][4];
    for (uint c = 0u; c < 4u; ++c) {
      at[0][c] = m[0][c] + m[1][c] + m[2][c];
      at[1][c] = m[1][c] - m[2][c] - m[3][c];
    }
    const float b = bias[oc];
    for (uint r = 0u; r < 2u; ++r) {
      const uint oy = base_ty * 2u + r;
      if (oy >= p.h) continue;
      const float o0 = at[r][0] + at[r][1] + at[r][2] + b;
      const float o1 = at[r][1] - at[r][2] - at[r][3] + b;
      const uint ox0 = tx * 2u;
      if (ox0 < p.w) {
        const ulong off = ((ulong(n) * p.h + oy) * p.w + ox0) * p.c_out + oc;
        float v = o0 + (p.has_residual != 0u ? float(residual[off]) : 0.0f);
        dst[off] = half(activate_wino(v, p, slope, oc));
      }
      if (ox0 + 1u < p.w) {
        const ulong off = ((ulong(n) * p.h + oy) * p.w + ox0 + 1u) * p.c_out + oc;
        float v = o1 + (p.has_residual != 0u ? float(residual[off]) : 0.0f);
        dst[off] = half(activate_wino(v, p, slope, oc));
      }
    }
  }
}
