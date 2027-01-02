// Fused depthwise 2D convolution (3x3 / 5x5) on NHWC FP16 tensors for Apple Silicon (Metal 3/4).
// Supports fused residual addition and ReLU/LeakyReLU/PReLU/Sigmoid/SiLU/Tanh/Clip activations.
#include <metal_stdlib>
using namespace metal;

struct DepthwiseParams {
  uint h_in;
  uint w_in;
  uint h_out;
  uint w_out;
  uint channels;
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

static inline float activate_dw(float v, constant DepthwiseParams& p, device const float* slope, uint c) {
  if (p.act == 1u) return max(v, 0.0f);
  if (p.act == 2u) return v < 0.0f ? v * p.alpha : v;
  if (p.act == 3u) return v < 0.0f ? v * slope[c] : v;
  if (p.act == 4u) return 1.0f / (1.0f + fast::exp2(-v * 1.4426950408889634f));
  if (p.act == 5u) {
    const float e = fast::exp2(clamp(v, -10.0f, 10.0f) * 2.8853900817779268f);
    return (e - 1.0f) / (e + 1.0f);
  }
  if (p.act == 6u) return clamp(v, p.lo, p.hi);
  if (p.act == 7u) return v / (1.0f + fast::exp2(-v * 1.4426950408889634f));
  return v;
}

kernel void depthwise_f16(
    device const half* src [[buffer(0)]],
    device const half* weights [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const half* residual [[buffer(3)]],
    device const float* slope [[buffer(4)]],
    device half* dst [[buffer(5)]],
    constant DepthwiseParams& p [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]) {
  const uint x = gid.x;
  const uint y = gid.y;
  const uint c = gid.z % p.channels;
  const uint n = gid.z / p.channels;
  if (x >= p.w_out || y >= p.h_out) return;

  float acc = bias[c];
  const uint taps = p.kh * p.kw;
  const ulong w_base = ulong(c) * taps;
  const ulong n_base = ulong(n) * p.h_in;
  for (uint kh = 0u; kh < p.kh; ++kh) {
    const int ih = int(y * p.sh + kh * p.dh) - int(p.pt);
    if (ih < 0 || uint(ih) >= p.h_in) continue;
    const ulong row_base = (n_base + uint(ih)) * p.w_in;
    for (uint kw = 0u; kw < p.kw; ++kw) {
      const int iw = int(x * p.sw + kw * p.dw) - int(p.pl);
      if (iw < 0 || uint(iw) >= p.w_in) continue;
      const ulong s_off = (row_base + uint(iw)) * p.channels + c;
      acc = fma(float(src[s_off]), float(weights[w_base + kh * p.kw + kw]), acc);
    }
  }
  const ulong d_off = ((ulong(n) * p.h_out + y) * p.w_out + x) * p.channels + c;
  if (p.has_residual != 0u) acc += float(residual[d_off]);
  dst[d_off] = half(activate_dw(acc, p, slope, c));
}
