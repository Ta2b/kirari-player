// Portable Metal 3 dynamic INT8 2D convolution on NHWC-16 FP16 tensors for Apple Silicon (M1-M4).
// Quantizes 16 + KW - 1 input pixels once per (ic, kh) row into threadgroup memory and computes
// 2 output tiles (32 channels) per 64-thread group, halving weight bandwidth on unified memory.
#include <metal_stdlib>
using namespace metal;

struct ConvI8Params {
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

static inline char quant_s8(float v, float inv) {
  return char(clamp(rint(v * inv), -127.0f, 127.0f));
}

static inline int dot4_s8(char4 a, char4 b) {
  return int(a.x) * int(b.x) + int(a.y) * int(b.y) + int(a.z) * int(b.z) + int(a.w) * int(b.w);
}

static inline float activate_val(float v, constant ConvI8Params& p, device const float* slope, uint oc) {
  if (p.act == 1u) return max(v, 0.0f);
  if (p.act == 2u) return v < 0.0f ? v * p.alpha : v;
  if (p.act == 3u) return v < 0.0f ? v * slope[oc] : v;
  if (p.act == 4u) return 1.0f / (1.0f + fast::exp2(-v * 1.4426950408889634f));
  if (p.act == 5u) return tanh(clamp(v, -15.0f, 15.0f));
  if (p.act == 6u) return clamp(v, p.lo, p.hi);
  return v;
}

kernel void conv_dot4_i8_f16(
    device const half* src [[buffer(0)]],
    device const char4* weights [[buffer(1)]],
    device const float* w_scale [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device const half* residual [[buffer(4)]],
    device const float* slope [[buffer(5)]],
    device half* dst [[buffer(6)]],
    constant ConvI8Params& p [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint px = tid & 15u;
  const uint oc_group = tid >> 4u;  // 0..3 -> 4 output channels per thread per tile
  const uint tiles_c = p.c_in >> 4u;
  const uint tiles_o = p.c_out >> 4u;
  const uint pairs_o = (tiles_o + 1u) >> 1u;
  const uint taps = p.kh * p.kw;
  const uint x0 = gid.x * 16u;
  const uint y = gid.y;
  const uint pair_o = gid.z % pairs_o;
  const uint n = gid.z / pairs_o;
  const uint oc_tile0 = pair_o * 2u;
  const uint oc_tile1 = oc_tile0 + 1u;
  const bool has_tile1 = oc_tile1 < tiles_o;
  const uint ox = x0 + px;

  threadgroup char4 x_lds[24 * 4];
  threadgroup float x_scale[24];

  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (uint ic = 0u; ic < tiles_c; ++ic) {
    for (uint kh = 0u; kh < p.kh; ++kh) {
      const int ih = int(y * p.sh + kh * p.dh) - int(p.pt);
      const bool row_ok = ih >= 0 && uint(ih) < p.h_in;
      const uint span = 16u + p.kw - 1u;
      if (tid < span) {
        const int iw = int(x0 + tid * p.sw) - int(p.pl);
        const bool ok = row_ok && iw >= 0 && uint(iw) < p.w_in;
        if (ok) {
          float vals[16];
          float mx = 1.0f / 256.0f;
          const ulong base = ((ulong(n) * p.h_in + uint(ih)) * p.w_in + uint(iw)) * p.c_in + ic * 16u;
          for (uint c = 0u; c < 16u; ++c) {
            const float v = float(src[base + c]);
            vals[c] = v;
            mx = max(mx, abs(v));
          }
          const float inv = 127.0f / mx;
          x_scale[tid] = mx * (1.0f / 127.0f);
          for (uint q = 0u; q < 4u; ++q) {
            x_lds[tid * 4u + q] = char4(quant_s8(vals[4u * q], inv), quant_s8(vals[4u * q + 1u], inv),
                                        quant_s8(vals[4u * q + 2u], inv), quant_s8(vals[4u * q + 3u], inv));
          }
        } else {
          x_scale[tid] = 0.0f;
          for (uint q = 0u; q < 4u; ++q) x_lds[tid * 4u + q] = char4(0);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint kw = 0u; kw < p.kw; ++kw) {
        const uint slot = px + kw;
        const char4 xv0 = x_lds[slot * 4u + 0u];
        const char4 xv1 = x_lds[slot * 4u + 1u];
        const char4 xv2 = x_lds[slot * 4u + 2u];
        const char4 xv3 = x_lds[slot * 4u + 3u];
        const float xs = x_scale[slot];
        const uint tap = kh * p.kw + kw;
        {
          const ulong wb = ulong((oc_tile0 * tiles_c + ic) * taps + tap) * 64ul + oc_group * 16ul;
          for (uint c = 0u; c < 4u; ++c) {
            int s = dot4_s8(xv0, weights[wb + c * 4u + 0u]);
            s += dot4_s8(xv1, weights[wb + c * 4u + 1u]);
            s += dot4_s8(xv2, weights[wb + c * 4u + 2u]);
            s += dot4_s8(xv3, weights[wb + c * 4u + 3u]);
            acc0[c] = fma(float(s), xs, acc0[c]);
          }
        }
        if (has_tile1) {
          const ulong wb = ulong((oc_tile1 * tiles_c + ic) * taps + tap) * 64ul + oc_group * 16ul;
          for (uint c = 0u; c < 4u; ++c) {
            int s = dot4_s8(xv0, weights[wb + c * 4u + 0u]);
            s += dot4_s8(xv1, weights[wb + c * 4u + 1u]);
            s += dot4_s8(xv2, weights[wb + c * 4u + 2u]);
            s += dot4_s8(xv3, weights[wb + c * 4u + 3u]);
            acc1[c] = fma(float(s), xs, acc1[c]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (ox < p.w_out) {
    for (uint c = 0u; c < 4u; ++c) {
      const uint oc = oc_tile0 * 16u + oc_group * 4u + c;
      const ulong off = ((ulong(n) * p.h_out + y) * p.w_out + ox) * p.c_out + oc;
      float v = fma(acc0[c], w_scale[oc], bias[oc]);
      if (p.has_residual != 0u) v += float(residual[off]);
      dst[off] = half(activate_val(v, p, slope, oc));
    }
    if (has_tile1) {
      for (uint c = 0u; c < 4u; ++c) {
        const uint oc = oc_tile1 * 16u + oc_group * 4u + c;
        const ulong off = ((ulong(n) * p.h_out + y) * p.w_out + ox) * p.c_out + oc;
        float v = fma(acc1[c], w_scale[oc], bias[oc]);
        if (p.has_residual != 0u) v += float(residual[off]);
        dst[off] = half(activate_val(v, p, slope, oc));
      }
    }
  }
}
