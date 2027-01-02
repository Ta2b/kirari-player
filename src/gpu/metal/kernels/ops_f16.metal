// Core FP16 elementwise, bilinear grid_sample, single-pass instance_norm, and fast exp2 softmax kernels
// for the native Metal 3/4 Apple Silicon backend.
#include <metal_stdlib>
using namespace metal;

struct ElementwiseParams {
  uint count;
  uint op;  // 0=add, 1=mul, 2=relu, 3=leaky, 4=sigmoid, 5=silu, 6=tanh, 7=gelu, 8=copy, 9=abs, 10=neg, 11=recip, 12=sin, 13=cos, 14=erf
  float alpha;
};

static inline float fast_tanh_f32(float x) {
  const float e = fast::exp2(clamp(x, -10.0f, 10.0f) * 2.8853900817779268f);
  return (e - 1.0f) / (e + 1.0f);
}

static inline float fast_erf_ops_f32(float x) {
  const float sign = x < 0.0f ? -1.0f : 1.0f;
  const float ax = abs(x);
  const float t = 1.0f / (1.0f + 0.3275911f * ax);
  const float poly =
      ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
  return sign * (1.0f - poly * fast::exp2(-ax * ax * 1.4426950408889634f));
}

kernel void elementwise_f16(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant ElementwiseParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= p.count) return;
  const float x = float(a[tid]);
  float y = x;
  if (p.op == 0u) y = x + float(b[tid]);
  else if (p.op == 1u) y = x * float(b[tid]);
  else if (p.op == 2u) y = max(x, 0.0f);
  else if (p.op == 3u) y = x < 0.0f ? x * p.alpha : x;
  else if (p.op == 4u) y = 1.0f / (1.0f + fast::exp2(-x * 1.4426950408889634f));
  else if (p.op == 5u) y = x / (1.0f + fast::exp2(-x * 1.4426950408889634f));
  else if (p.op == 6u) y = fast_tanh_f32(x);
  else if (p.op == 7u) {
    const float inner = 0.7978845608f * (x + 0.044715f * x * x * x);
    y = 0.5f * x * (1.0f + fast_tanh_f32(inner));
  } else if (p.op == 8u) {
    y = x;
  } else if (p.op == 9u) {
    y = abs(x);
  } else if (p.op == 10u) {
    y = -x;
  } else if (p.op == 11u) {
    y = 1.0f / x;
  } else if (p.op == 12u) {
    y = sin(x);
  } else if (p.op == 13u) {
    y = cos(x);
  } else if (p.op == 14u) {
    y = fast_erf_ops_f32(x);
  }
  dst[tid] = half(y);
}

struct InstanceNormParams {
  uint n;
  uint c;
  uint hw;
  float eps;
  uint relu;
};

// Single-pass InstanceNormalization for NCHW FP16 tensors using simd_sum + threadgroup reduction.
kernel void instance_norm_f16(
    device const half* src [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device half* dst [[buffer(3)]],
    constant InstanceNormParams& p [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint nc = gid.x;
  if (nc >= p.n * p.c) return;
  const uint ch = nc % p.c;
  const ulong base = ulong(nc) * p.hw;

  float sum = 0.0f;
  float sum_sq = 0.0f;
  for (uint i = tid; i < p.hw; i += 256u) {
    const float v = float(src[base + i]);
    sum += v;
    sum_sq = fma(v, v, sum_sq);
  }
  sum = simd_sum(sum);
  sum_sq = simd_sum(sum_sq);

  threadgroup float sg_sum[8];
  threadgroup float sg_sq[8];
  if (lane == 0u) {
    sg_sum[sg_id] = sum;
    sg_sq[sg_id] = sum_sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup float tg_stats[2];
  if (tid == 0u) {
    float ts = 0.0f;
    float tq = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
      ts += sg_sum[s];
      tq += sg_sq[s];
    }
    const float inv_n = 1.0f / float(p.hw);
    const float mean = ts * inv_n;
    const float var = max(tq * inv_n - mean * mean, 0.0f);
    tg_stats[0] = mean;
    tg_stats[1] = rsqrt(var + p.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float mean = tg_stats[0];
  const float scale = gamma[ch] * tg_stats[1];
  const float bias = beta[ch];
  for (uint i = tid; i < p.hw; i += 256u) {
    float v = fma(float(src[base + i]) - mean, scale, bias);
    if (p.relu != 0u) v = max(v, 0.0f);
    dst[base + i] = half(v);
  }
}

struct GridSampleParams {
  uint n;
  uint c;
  uint h_in;
  uint w_in;
  uint h_out;
  uint w_out;
  uint align_corners;
};

kernel void grid_sample_f16(
    device const half* src [[buffer(0)]],
    device const float2* flow [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant GridSampleParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]) {
  const uint ox = gid.x;
  const uint oy = gid.y;
  const uint c = gid.z % p.c;
  const uint n = gid.z / p.c;
  if (ox >= p.w_out || oy >= p.h_out) return;

  const ulong f_off = (ulong(n) * p.h_out + oy) * p.w_out + ox;
  const float2 f = flow[f_off];
  const float fx = float(ox) + f.x;
  const float fy = float(oy) + f.y;
  const int x0 = int(floor(fx));
  const int y0 = int(floor(fy));
  const float wx = fx - float(x0);
  const float wy = fy - float(y0);
  const ulong plane = (ulong(n) * p.c + c) * p.h_in * p.w_in;

  float acc = 0.0f;
  for (int dy = 0; dy < 2; ++dy) {
    const int iy = y0 + dy;
    if (iy < 0 || uint(iy) >= p.h_in) continue;
    const float ry = dy == 0 ? (1.0f - wy) : wy;
    for (int dx = 0; dx < 2; ++dx) {
      const int ix = x0 + dx;
      if (ix < 0 || uint(ix) >= p.w_in) continue;
      const float rx = dx == 0 ? (1.0f - wx) : wx;
      acc = fma(float(src[plane + uint(iy) * p.w_in + uint(ix)]), rx * ry, acc);
    }
  }
  const ulong d_off = ((ulong(n) * p.c + c) * p.h_out + oy) * p.w_out + ox;
  dst[d_off] = half(acc);
  (void)p.align_corners;
}

struct SoftmaxParams {
  uint rows;
  uint cols;
};

kernel void softmax_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant SoftmaxParams& p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= p.rows) return;
  const ulong base = ulong(row) * p.cols;

  float local_max = -INFINITY;
  for (uint c = tid; c < p.cols; c += 256u) {
    local_max = max(local_max, float(src[base + c]));
  }
  local_max = simd_max(local_max);
  threadgroup float sg_val[8];
  if (lane == 0u) sg_val[sg_id] = local_max;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float tg_stats[2];
  if (tid == 0u) {
    float m = -INFINITY;
    for (uint s = 0u; s < 8u; ++s) m = max(m, sg_val[s]);
    tg_stats[0] = m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float mx = tg_stats[0];
  float local_sum = 0.0f;
  for (uint c = tid; c < p.cols; c += 256u) {
    local_sum += fast::exp2((float(src[base + c]) - mx) * 1.4426950408889634f);
  }
  local_sum = simd_sum(local_sum);
  if (lane == 0u) sg_val[sg_id] = local_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float s = 0.0f;
    for (uint i = 0u; i < 8u; ++i) s += sg_val[i];
    tg_stats[1] = 1.0f / max(s, 1e-12f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv_sum = tg_stats[1];
  for (uint c = tid; c < p.cols; c += 256u) {
    const float e = fast::exp2((float(src[base + c]) - mx) * 1.4426950408889634f);
    dst[base + c] = half(e * inv_sum);
  }
}

// Vectorized half4 elementwise kernel for 4x UMA memory bandwidth on Apple Silicon.
// Processes 4 contiguous half values per thread; safe for arbitrary count (handles tail).
kernel void elementwise_vec4_f16(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant ElementwiseParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const uint base = tid * 4u;
  if (base >= p.count) return;
  if (base + 3u < p.count) {
    const float4 x = float4(reinterpret_cast<device const half4*>(a)[tid]);
    float4 y = x;
    if (p.op == 0u) y = x + float4(reinterpret_cast<device const half4*>(b)[tid]);
    else if (p.op == 1u) y = x * float4(reinterpret_cast<device const half4*>(b)[tid]);
    else if (p.op == 2u) y = max(x, 0.0f);
    else if (p.op == 3u) y = select(x, x * p.alpha, x < 0.0f);
    else if (p.op == 4u) y = 1.0f / (1.0f + fast::exp2(-x * 1.4426950408889634f));
    else if (p.op == 5u) y = x / (1.0f + fast::exp2(-x * 1.4426950408889634f));
    else if (p.op == 6u) {
      y.x = fast_tanh_f32(x.x);
      y.y = fast_tanh_f32(x.y);
      y.z = fast_tanh_f32(x.z);
      y.w = fast_tanh_f32(x.w);
    } else if (p.op == 8u) {
      y = x;
    } else if (p.op == 9u) {
      y = abs(x);
    } else if (p.op == 10u) {
      y = -x;
    } else if (p.op == 11u) {
      y = 1.0f / x;
    }
    reinterpret_cast<device half4*>(dst)[tid] = half4(y);
    return;
  }
  for (uint i = base; i < p.count; ++i) {
    const float x = float(a[i]);
    float y = x;
    if (p.op == 0u) y = x + float(b[i]);
    else if (p.op == 1u) y = x * float(b[i]);
    else if (p.op == 2u) y = max(x, 0.0f);
    else if (p.op == 3u) y = x < 0.0f ? x * p.alpha : x;
    else if (p.op == 4u) y = 1.0f / (1.0f + fast::exp2(-x * 1.4426950408889634f));
    else if (p.op == 5u) y = x / (1.0f + fast::exp2(-x * 1.4426950408889634f));
    else if (p.op == 6u) y = fast_tanh_f32(x);
    else if (p.op == 8u) y = x;
    else if (p.op == 9u) y = abs(x);
    else if (p.op == 10u) y = -x;
    else if (p.op == 11u) y = 1.0f / x;
    dst[i] = half(y);
  }
}

struct BinaryVec4Params {
  uint count;
  uint op;  // 0=add, 1=sub, 2=mul, 3=div
};

// Vectorized half4 binary kernel for same-shape non-broadcast Add/Sub/Mul/Div.
kernel void binary_vec4_f16(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant BinaryVec4Params& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const uint base = tid * 4u;
  if (base >= p.count) return;
  if (base + 3u < p.count) {
    const float4 va = float4(reinterpret_cast<device const half4*>(a)[tid]);
    const float4 vb = float4(reinterpret_cast<device const half4*>(b)[tid]);
    float4 y = va + vb;
    if (p.op == 1u) y = va - vb;
    else if (p.op == 2u) y = va * vb;
    else if (p.op == 3u) y = va / vb;
    reinterpret_cast<device half4*>(dst)[tid] = half4(y);
    return;
  }
  for (uint i = base; i < p.count; ++i) {
    const float va = float(a[i]);
    const float vb = float(b[i]);
    float y = va + vb;
    if (p.op == 1u) y = va - vb;
    else if (p.op == 2u) y = va * vb;
    else if (p.op == 3u) y = va / vb;
    dst[i] = half(y);
  }
}
