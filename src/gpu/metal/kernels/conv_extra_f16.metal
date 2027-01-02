// General FP16 compute kernels for the native Metal 3/4 Apple Silicon backend.
// Covers direct/grouped/dilated/strided convolutions (with fused residual, gate, PReLU, and DepthToSpace),
// ConvTranspose2D, simdgroup MatMul, LayerNorm, tensor layout conversion, and spatial/shape operators.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

static inline float extra_activate(float v, uint act, float alpha, float lo, float hi,
                                   device const float* slope, uint oc) {
  if (act == 1u) return max(v, 0.0f);
  if (act == 2u) return v < 0.0f ? v * alpha : v;
  if (act == 3u) return v < 0.0f ? v * slope[oc] : v;
  if (act == 4u) return 1.0f / (1.0f + fast::exp2(-v * 1.4426950408889634f));
  if (act == 5u) return tanh(clamp(v, -15.0f, 15.0f));
  if (act == 6u) return clamp(v, lo, hi);
  return v;
}

static inline float fast_erf_f32(float x) {
  // Abramowitz and Stegun 7.1.26 approximation (max error < 1.5e-7).
  const float sign = x < 0.0f ? -1.0f : 1.0f;
  const float ax = abs(x);
  const float t = 1.0f / (1.0f + 0.3275911f * ax);
  const float poly =
      ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
  return sign * (1.0f - poly * fast::exp2(-ax * ax * 1.4426950408889634f));
}

struct DirectConvParams {
  uint n;
  uint c_in;
  uint h_in;
  uint w_in;
  uint c_out;
  uint h_out;
  uint w_out;
  uint kh;
  uint kw;
  uint sh;
  uint sw;
  uint dh;
  uint dw;
  uint pt;
  uint pl;
  uint groups;
  uint act;
  float alpha;
  float lo;
  float hi;
  float in_slope;
  uint has_residual;
  uint has_gate;
  uint has_bias;
  uint space;
  uint space_mode;  // 0=DCR, 1=CRD
  uint in_nhwc;
  uint out_nhwc;
};

// General NCHW/NHWC FP16 Conv2D supporting groups, dilation, stride, input LeakyReLU, residual,
// SPAN gate, and fused DepthToSpace.
kernel void conv_direct_f16(
    device const half* src [[buffer(0)]],
    device const half* weights [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const half* residual [[buffer(3)]],
    device const float* slope [[buffer(4)]],
    device half* dst [[buffer(5)]],
    constant DirectConvParams& p [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]) {
  const uint ox = gid.x;
  const uint oy = gid.y;
  const uint oc = gid.z % p.c_out;
  const uint batch = gid.z / p.c_out;
  if (ox >= p.w_out || oy >= p.h_out || batch >= p.n) return;

  const uint cin_per_g = p.c_in / p.groups;
  const uint cout_per_g = p.c_out / p.groups;
  const uint g = oc / cout_per_g;
  const uint ic_start = g * cin_per_g;
  const ulong w_oc_base = ulong(oc) * cin_per_g * p.kh * p.kw;

  float acc = p.has_bias != 0u ? bias[oc] : 0.0f;
  for (uint ic_rel = 0u; ic_rel < cin_per_g; ++ic_rel) {
    const uint ic = ic_start + ic_rel;
    const ulong w_ic_base = w_oc_base + ulong(ic_rel) * p.kh * p.kw;
    for (uint kh = 0u; kh < p.kh; ++kh) {
      const int ih = int(oy * p.sh + kh * p.dh) - int(p.pt);
      if (ih < 0 || uint(ih) >= p.h_in) continue;
      for (uint kw = 0u; kw < p.kw; ++kw) {
        const int iw = int(ox * p.sw + kw * p.dw) - int(p.pl);
        if (iw < 0 || uint(iw) >= p.w_in) continue;
        const ulong s_off = p.in_nhwc != 0u
                                ? ((ulong(batch) * p.h_in + uint(ih)) * p.w_in + uint(iw)) * p.c_in + ic
                                : ((ulong(batch) * p.c_in + ic) * p.h_in + uint(ih)) * p.w_in + uint(iw);
        float xv = float(src[s_off]);
        if (p.in_slope < 1.0f && xv < 0.0f) xv *= p.in_slope;
        acc = fma(xv, float(weights[w_ic_base + kh * p.kw + kw]), acc);
      }
    }
  }

  const ulong lin_off = ((ulong(batch) * p.c_out + oc) * p.h_out + oy) * p.w_out + ox;
  if (p.has_residual != 0u) {
    const ulong r_off = p.in_nhwc != 0u
                            ? ((ulong(batch) * p.h_out + oy) * p.w_out + ox) * p.c_out + oc
                            : lin_off;
    acc += float(residual[r_off]);
  }
  acc = extra_activate(acc, p.act, p.alpha, p.lo, p.hi, slope, oc);
  if (p.has_gate != 0u) {
    const ulong x_off = p.in_nhwc != 0u
                            ? ((ulong(batch) * p.h_out + oy) * p.w_out + ox) * p.c_out + oc
                            : lin_off;
    const float r_val = p.has_gate == 2u ? float(residual[x_off]) : 0.0f;
    acc *= float(src[x_off]) + r_val;
  }

  if (p.space > 1u) {
    const uint s = p.space;
    const uint s2 = s * s;
    const uint out_c = p.c_out / s2;
    uint dc, dy, dx;
    if (p.space_mode == 0u) {
      // DCR: depth, column, row.
      const uint sub = oc / out_c;
      dc = oc % out_c;
      dy = sub / s;
      dx = sub % s;
    } else {
      // CRD: PyTorch pixel_shuffle order.
      dc = oc / s2;
      const uint sub = oc % s2;
      dy = sub / s;
      dx = sub % s;
    }
    const uint dst_h = p.h_out * s;
    const uint dst_w = p.w_out * s;
    const uint dst_y = oy * s + dy;
    const uint dst_x = ox * s + dx;
    const ulong d_off = p.out_nhwc != 0u
                            ? ((ulong(batch) * dst_h + dst_y) * dst_w + dst_x) * out_c + dc
                            : ((ulong(batch) * out_c + dc) * dst_h + dst_y) * dst_w + dst_x;
    dst[d_off] = half(acc);
  } else {
    const ulong d_off = p.out_nhwc != 0u
                            ? ((ulong(batch) * p.h_out + oy) * p.w_out + ox) * p.c_out + oc
                            : lin_off;
    dst[d_off] = half(acc);
  }
}

struct ConvTransposeParams {
  uint n;
  uint c_in;
  uint h_in;
  uint w_in;
  uint c_out;
  uint h_out;
  uint w_out;
  uint kh;
  uint kw;
  uint sh;
  uint sw;
  uint dh;
  uint dw;
  uint pt;
  uint pl;
  uint groups;
  uint has_bias;
};

// Gather-form ConvTranspose2D on NCHW FP16 tensors (exact zero-free inner loop).
kernel void conv_transpose_f16(
    device const half* src [[buffer(0)]],
    device const half* weights [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device half* dst [[buffer(3)]],
    constant ConvTransposeParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]) {
  const uint ox = gid.x;
  const uint oy = gid.y;
  const uint oc = gid.z % p.c_out;
  const uint batch = gid.z / p.c_out;
  if (ox >= p.w_out || oy >= p.h_out || batch >= p.n) return;

  const uint cin_per_g = p.c_in / p.groups;
  const uint cout_per_g = p.c_out / p.groups;
  const uint g = oc / cout_per_g;
  const uint oc_rel = oc % cout_per_g;
  const uint ic_start = g * cin_per_g;

  float acc = p.has_bias != 0u ? bias[oc] : 0.0f;
  for (uint ic_rel = 0u; ic_rel < cin_per_g; ++ic_rel) {
    const uint ic = ic_start + ic_rel;
    const ulong w_base = (ulong(ic) * cout_per_g + oc_rel) * p.kh * p.kw;
    const ulong s_base = (ulong(batch) * p.c_in + ic) * p.h_in * p.w_in;
    for (uint kh = 0u; kh < p.kh; ++kh) {
      const int num_h = int(oy + p.pt) - int(kh * p.dh);
      if (num_h < 0 || (uint(num_h) % p.sh) != 0u) continue;
      const uint ih = uint(num_h) / p.sh;
      if (ih >= p.h_in) continue;
      for (uint kw = 0u; kw < p.kw; ++kw) {
        const int num_w = int(ox + p.pl) - int(kw * p.dw);
        if (num_w < 0 || (uint(num_w) % p.sw) != 0u) continue;
        const uint iw = uint(num_w) / p.sw;
        if (iw >= p.w_in) continue;
        acc = fma(float(src[s_base + ih * p.w_in + iw]), float(weights[w_base + kh * p.kw + kw]), acc);
      }
    }
  }
  dst[((ulong(batch) * p.c_out + oc) * p.h_out + oy) * p.w_out + ox] = half(acc);
}

struct MatMulParams {
  uint batches;
  uint m;
  uint n;
  uint k;
  uint stride_a;
  uint stride_b;
  uint stride_c;
};

// Batched FP16 MatMul using simdgroup_float8x8 accumulators (GMFlow attention / MLP).
kernel void matmul_simdgroup_f16(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* c [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint row0 = gid.y * 8u;
  const uint col0 = gid.x * 8u;
  const uint batch = gid.z;
  if (batch >= p.batches || row0 >= p.m || col0 >= p.n) return;

  threadgroup half ta[8 * 8];
  threadgroup half tb[8 * 8];
  threadgroup float tc[8 * 8];
  simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const device half* ab = a + ulong(batch) * p.stride_a;
  const device half* bb = b + ulong(batch) * p.stride_b;
  for (uint k0 = 0u; k0 < p.k; k0 += 8u) {
    for (uint i = tid; i < 64u; i += 32u) {
      const uint r = i >> 3u;
      const uint col = i & 7u;
      const uint ar = row0 + r;
      const uint ac = k0 + col;
      ta[i] = (ar < p.m && ac < p.k) ? ab[ulong(ar) * p.k + ac] : half(0.0h);
      const uint br = k0 + r;
      const uint bc = col0 + col;
      tb[i] = (br < p.k && bc < p.n) ? bb[ulong(br) * p.n + bc] : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 ma;
    simdgroup_half8x8 mb;
    simdgroup_load(ma, ta, 8);
    simdgroup_load(mb, tb, 8);
    simdgroup_multiply_accumulate(acc, ma, mb, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  simdgroup_store(acc, tc, 8);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device half* cb = c + ulong(batch) * p.stride_c;
  for (uint i = tid; i < 64u; i += 32u) {
    const uint r = row0 + (i >> 3u);
    const uint col = col0 + (i & 7u);
    if (r < p.m && col < p.n) cb[ulong(r) * p.n + col] = half(tc[i]);
  }
}

struct LayerNormParams {
  uint rows;
  uint cols;
  float eps;
  uint has_bias;
};

kernel void layer_norm_f16(
    device const half* src [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device half* dst [[buffer(3)]],
    constant LayerNormParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= p.rows) return;
  const ulong base = ulong(row) * p.cols;
  float sum = 0.0f;
  float sq = 0.0f;
  for (uint i = tid; i < p.cols; i += 256u) {
    const float v = float(src[base + i]);
    sum += v;
    sq = fma(v, v, sq);
  }
  sum = simd_sum(sum);
  sq = simd_sum(sq);
  threadgroup float sg_s[8];
  threadgroup float sg_q[8];
  if (lane == 0u) {
    sg_s[sg_id] = sum;
    sg_q[sg_id] = sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float tg_stats[2];
  if (tid == 0u) {
    float ts = 0.0f;
    float tq = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
      ts += sg_s[s];
      tq += sg_q[s];
    }
    const float inv_n = 1.0f / float(p.cols);
    const float m = ts * inv_n;
    const float v = max(tq * inv_n - m * m, 0.0f);
    tg_stats[0] = m;
    tg_stats[1] = rsqrt(v + p.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float m = tg_stats[0];
  const float inv_std = tg_stats[1];
  for (uint i = tid; i < p.cols; i += 256u) {
    const float b = p.has_bias != 0u ? beta[i] : 0.0f;
    dst[base + i] = half(fma((float(src[base + i]) - m) * inv_std, gamma[i], b));
  }
}

struct BinaryParams {
  uint rank;
  uint count;
  uint op;  // 0=add, 1=sub, 2=mul, 3=div, 4=pow
  uint out_dims[6];
  uint a_dims[6];
  uint a_strides[6];
  uint b_dims[6];
  uint b_strides[6];
};

// General ND broadcast binary operator (up to rank 6, full ONNX broadcasting semantics).
kernel void binary_f16(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant BinaryParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= p.count) return;
  uint rem = tid;
  ulong ai = 0ul;
  ulong bi = 0ul;
  for (int d = int(p.rank) - 1; d >= 0; --d) {
    const uint dim = p.out_dims[d];
    const uint idx = rem % dim;
    rem /= dim;
    ai += ulong(p.a_dims[d] == 1u ? 0u : idx) * p.a_strides[d];
    bi += ulong(p.b_dims[d] == 1u ? 0u : idx) * p.b_strides[d];
  }
  const float av = float(a[ai]);
  const float bv = float(b[bi]);
  float r = av;
  if (p.op == 0u) r = av + bv;
  else if (p.op == 1u) r = av - bv;
  else if (p.op == 2u) r = av * bv;
  else if (p.op == 3u) r = av / bv;
  else if (p.op == 4u) {
    if (av < 0.0f && floor(bv) == bv) {
      const float pabs = pow(-av, bv);
      r = (int(bv) & 1) != 0 ? -pabs : pabs;
    } else {
      r = pow(max(av, 0.0f), bv);
    }
  }
  dst[tid] = half(r);
}

struct UnaryParams {
  uint count;
  uint op;  // 0=abs, 1=neg, 2=clip, 3=recip, 4=sin, 5=cos, 6=erf, 7=pow_scalar, 8=prelu
  float lo;
  float hi;
  uint c;
  uint hw;
};

kernel void unary_extra_f16(
    device const half* a [[buffer(0)]],
    device const float* param [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant UnaryParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= p.count) return;
  const float x = float(a[tid]);
  float y = x;
  if (p.op == 0u) y = abs(x);
  else if (p.op == 1u) y = -x;
  else if (p.op == 2u) y = clamp(x, p.lo, p.hi);
  else if (p.op == 3u) y = 1.0f / x;
  else if (p.op == 4u) y = sin(x);
  else if (p.op == 5u) y = cos(x);
  else if (p.op == 6u) y = fast_erf_f32(x);
  else if (p.op == 7u) y = pow(max(x, 0.0f), p.lo);
  else if (p.op == 8u) {
    const uint ch = (tid / p.hw) % p.c;
    y = x < 0.0f ? x * param[ch] : x;
  }
  dst[tid] = half(y);
}

struct CopySliceParams {
  uint n;
  uint c_in;
  uint c_out;
  uint c_offset;
  uint hw;
};

kernel void concat_copy_ch_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant CopySliceParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) {
  const uint idx = gid.x;
  const uint ch = gid.y;
  const uint batch = gid.z;
  if (idx >= p.hw || ch >= p.c_in || batch >= p.n) return;
  const ulong s_off = (ulong(batch) * p.c_in + ch) * p.hw + idx;
  const ulong d_off = (ulong(batch) * p.c_out + p.c_offset + ch) * p.hw + idx;
  dst[d_off] = src[s_off];
}

struct SpaceBlockParams {
  uint n;
  uint c_in;
  uint h_in;
  uint w_in;
  uint block;
  uint mode;  // 0=DCR, 1=CRD
};

kernel void depth_to_space_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant SpaceBlockParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) {
  const uint s = p.block;
  const uint s2 = s * s;
  const uint c_out = p.c_in / s2;
  const uint h_out = p.h_in * s;
  const uint w_out = p.w_in * s;
  const uint ox = gid.x;
  const uint oy = gid.y;
  const uint oc = gid.z % c_out;
  const uint batch = gid.z / c_out;
  if (ox >= w_out || oy >= h_out || batch >= p.n) return;

  const uint iy = oy / s;
  const uint ix = ox / s;
  const uint sub = (oy % s) * s + (ox % s);
  const uint ic = p.mode == 0u ? (sub * c_out + oc) : (oc * s2 + sub);
  dst[((ulong(batch) * c_out + oc) * h_out + oy) * w_out + ox] =
      src[((ulong(batch) * p.c_in + ic) * p.h_in + iy) * p.w_in + ix];
}

kernel void space_to_depth_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant SpaceBlockParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) {
  const uint s = p.block;
  const uint s2 = s * s;
  const uint c_out = p.c_in * s2;
  const uint h_out = p.h_in / s;
  const uint w_out = p.w_in / s;
  const uint ox = gid.x;
  const uint oy = gid.y;
  const uint oc = gid.z % c_out;
  const uint batch = gid.z / c_out;
  if (ox >= w_out || oy >= h_out || batch >= p.n) return;

  uint ic, sub;
  if (p.mode == 0u) {
    sub = oc / p.c_in;
    ic = oc % p.c_in;
  } else {
    ic = oc / s2;
    sub = oc % s2;
  }
  const uint iy = oy * s + sub / s;
  const uint ix = ox * s + sub % s;
  dst[((ulong(batch) * c_out + oc) * h_out + oy) * w_out + ox] =
      src[((ulong(batch) * p.c_in + ic) * p.h_in + iy) * p.w_in + ix];
}

struct ResizeParams {
  uint n;
  uint c;
  uint h_in;
  uint w_in;
  uint h_out;
  uint w_out;
  uint mode;   // 0=nearest, 1=linear
  uint coord;  // 0=half_pixel, 1=pytorch_half_pixel, 2=align_corners, 3=asymmetric
};

static inline float resize_coord(uint out_i, uint in_n, uint out_n, uint mode) {
  if (mode == 2u) return out_n > 1u ? float(out_i) * float(in_n - 1u) / float(out_n - 1u) : 0.0f;
  if (mode == 3u) return float(out_i) * float(in_n) / float(out_n);
  if (mode == 1u && out_n <= 1u) return 0.0f;
  return (float(out_i) + 0.5f) * float(in_n) / float(out_n) - 0.5f;
}

kernel void resize_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant ResizeParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) {
  const uint ox = gid.x;
  const uint oy = gid.y;
  const uint ch = gid.z % p.c;
  const uint batch = gid.z / p.c;
  if (ox >= p.w_out || oy >= p.h_out || batch >= p.n) return;

  const ulong plane = (ulong(batch) * p.c + ch) * p.h_in * p.w_in;
  float fy = resize_coord(oy, p.h_in, p.h_out, p.coord);
  float fx = resize_coord(ox, p.w_in, p.w_out, p.coord);
  float out_v = 0.0f;
  if (p.mode == 0u) {
    const uint iy = uint(clamp(int(floor(fy + 0.5f)), 0, int(p.h_in) - 1));
    const uint ix = uint(clamp(int(floor(fx + 0.5f)), 0, int(p.w_in) - 1));
    out_v = float(src[plane + iy * p.w_in + ix]);
  } else {
    fy = clamp(fy, 0.0f, float(p.h_in - 1u));
    fx = clamp(fx, 0.0f, float(p.w_in - 1u));
    const uint y0 = uint(floor(fy));
    const uint x0 = uint(floor(fx));
    const uint y1 = min(y0 + 1u, p.h_in - 1u);
    const uint x1 = min(x0 + 1u, p.w_in - 1u);
    const float wy = fy - float(y0);
    const float wx = fx - float(x0);
    const float v00 = float(src[plane + y0 * p.w_in + x0]);
    const float v01 = float(src[plane + y0 * p.w_in + x1]);
    const float v10 = float(src[plane + y1 * p.w_in + x0]);
    const float v11 = float(src[plane + y1 * p.w_in + x1]);
    out_v = mix(mix(v00, v01, wx), mix(v10, v11, wx), wy);
  }
  dst[((ulong(batch) * p.c + ch) * p.h_out + oy) * p.w_out + ox] = half(out_v);
}

struct PadParams {
  uint n;
  uint c;
  uint h_in;
  uint w_in;
  uint h_out;
  uint w_out;
  int pt;
  int pl;
  uint mode;  // 0=constant, 1=reflect, 2=edge
  float value;
};

static inline int reflect_idx(int i, int n) {
  if (n <= 1) return 0;
  if (i < 0) i = -i;
  const int period = 2 * (n - 1);
  i %= period;
  return i >= n ? period - i : i;
}

kernel void pad_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant PadParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) {
  const uint ox = gid.x;
  const uint oy = gid.y;
  const uint ch = gid.z % p.c;
  const uint batch = gid.z / p.c;
  if (ox >= p.w_out || oy >= p.h_out || batch >= p.n) return;

  int iy = int(oy) - p.pt;
  int ix = int(ox) - p.pl;
  float v = p.value;
  const ulong plane = (ulong(batch) * p.c + ch) * p.h_in * p.w_in;
  if (p.mode == 0u) {
    if (iy >= 0 && iy < int(p.h_in) && ix >= 0 && ix < int(p.w_in)) {
      v = float(src[plane + uint(iy) * p.w_in + uint(ix)]);
    }
  } else if (p.mode == 1u) {
    iy = reflect_idx(iy, int(p.h_in));
    ix = reflect_idx(ix, int(p.w_in));
    v = float(src[plane + uint(iy) * p.w_in + uint(ix)]);
  } else {
    iy = clamp(iy, 0, int(p.h_in) - 1);
    ix = clamp(ix, 0, int(p.w_in) - 1);
    v = float(src[plane + uint(iy) * p.w_in + uint(ix)]);
  }
  dst[((ulong(batch) * p.c + ch) * p.h_out + oy) * p.w_out + ox] = half(v);
}

struct GridSampleExParams {
  uint n;
  uint c;
  uint h_in;
  uint w_in;
  uint h_out;
  uint w_out;
  uint mode;           // 0=bilinear, 1=nearest
  uint padding;        // 0=zeros, 1=border
  uint align_corners;
  uint grid_nchw;
};

static inline float unnorm_grid(float g, uint size, uint align) {
  if (align != 0u) return (g + 1.0f) * 0.5f * float(size - 1u);
  return ((g + 1.0f) * float(size) - 1.0f) * 0.5f;
}

static inline float grid_sample_fetch(device const half* src, ulong plane, uint h_in, uint w_in,
                                      uint padding, int iy, int ix) {
  if (padding == 1u) {
    iy = clamp(iy, 0, int(h_in) - 1);
    ix = clamp(ix, 0, int(w_in) - 1);
    return float(src[plane + uint(iy) * w_in + uint(ix)]);
  }
  if (iy < 0 || iy >= int(h_in) || ix < 0 || ix >= int(w_in)) return 0.0f;
  return float(src[plane + uint(iy) * w_in + uint(ix)]);
}

kernel void grid_sample_ex_f16(
    device const half* src [[buffer(0)]],
    device const half* grid [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant GridSampleExParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]) {
  const uint ox = gid.x;
  const uint oy = gid.y;
  const uint ch = gid.z % p.c;
  const uint batch = gid.z / p.c;
  if (ox >= p.w_out || oy >= p.h_out || batch >= p.n) return;

  float gx, gy;
  const ulong hw_out = ulong(p.h_out) * p.w_out;
  if (p.grid_nchw != 0u) {
    const ulong base = ulong(batch) * 2ul * hw_out + oy * p.w_out + ox;
    gx = float(grid[base]);
    gy = float(grid[base + hw_out]);
  } else {
    const ulong base = ((ulong(batch) * p.h_out + oy) * p.w_out + ox) * 2ul;
    gx = float(grid[base]);
    gy = float(grid[base + 1ul]);
  }

  const float fx = unnorm_grid(gx, p.w_in, p.align_corners);
  const float fy = unnorm_grid(gy, p.h_in, p.align_corners);
  const ulong plane = (ulong(batch) * p.c + ch) * p.h_in * p.w_in;

  float out_v = 0.0f;
  if (p.mode == 1u) {
    out_v = grid_sample_fetch(src, plane, p.h_in, p.w_in, p.padding, int(rint(fy)), int(rint(fx)));
  } else {
    const int x0 = int(floor(fx));
    const int y0 = int(floor(fy));
    const float wx = fx - float(x0);
    const float wy = fy - float(y0);
    const float v00 = grid_sample_fetch(src, plane, p.h_in, p.w_in, p.padding, y0, x0);
    const float v01 = grid_sample_fetch(src, plane, p.h_in, p.w_in, p.padding, y0, x0 + 1);
    const float v10 = grid_sample_fetch(src, plane, p.h_in, p.w_in, p.padding, y0 + 1, x0);
    const float v11 = grid_sample_fetch(src, plane, p.h_in, p.w_in, p.padding, y0 + 1, x0 + 1);
    out_v = mix(mix(v00, v01, wx), mix(v10, v11, wx), wy);
  }
  dst[((ulong(batch) * p.c + ch) * p.h_out + oy) * p.w_out + ox] = half(out_v);
}

struct LayoutParams {
  uint n;
  uint c_real;
  uint c_pad;
  uint h;
  uint w;
  uint to_nhwc;
};

kernel void layout_convert_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant LayoutParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) {
  const uint x = gid.x;
  const uint y = gid.y;
  const uint ch = gid.z % p.c_pad;
  const uint batch = gid.z / p.c_pad;
  if (x >= p.w || y >= p.h || batch >= p.n) return;

  const ulong nhwc_off = ((ulong(batch) * p.h + y) * p.w + x) * p.c_pad + ch;
  if (p.to_nhwc != 0u) {
    if (ch < p.c_real) {
      const ulong nchw_off = ((ulong(batch) * p.c_real + ch) * p.h + y) * p.w + x;
      dst[nhwc_off] = src[nchw_off];
    } else {
      dst[nhwc_off] = half(0.0h);
    }
  } else if (ch < p.c_real) {
    const ulong nchw_off = ((ulong(batch) * p.c_real + ch) * p.h + y) * p.w + x;
    dst[nchw_off] = src[nhwc_off];
  }
}

struct CastParams {
  uint count;
};

kernel void cast_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant CastParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid < p.count) dst[tid] = half(src[tid]);
}

kernel void cast_f16_to_f32(
    device const half* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant CastParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid < p.count) dst[tid] = float(src[tid]);
}

struct SliceParams {
  uint in_dims[4];
  uint out_dims[4];
  int starts[4];
  int steps[4];
};

kernel void slice_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant SliceParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong total = ulong(p.out_dims[0]) * p.out_dims[1] * p.out_dims[2] * p.out_dims[3];
  if (ulong(tid) >= total) return;
  uint rem = tid;
  const uint o3 = rem % p.out_dims[3]; rem /= p.out_dims[3];
  const uint o2 = rem % p.out_dims[2]; rem /= p.out_dims[2];
  const uint o1 = rem % p.out_dims[1]; rem /= p.out_dims[1];
  const uint o0 = rem;
  const uint i0 = uint(p.starts[0] + int(o0) * p.steps[0]);
  const uint i1 = uint(p.starts[1] + int(o1) * p.steps[1]);
  const uint i2 = uint(p.starts[2] + int(o2) * p.steps[2]);
  const uint i3 = uint(p.starts[3] + int(o3) * p.steps[3]);
  const ulong s_off = ((ulong(i0) * p.in_dims[1] + i1) * p.in_dims[2] + i2) * p.in_dims[3] + i3;
  dst[tid] = src[s_off];
}

struct TransposeParams {
  uint rank;
  uint count;
  uint in_strides[6];
  uint out_dims[6];
  uint perm[6];
};

kernel void transpose_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant TransposeParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= p.count) return;
  uint rem = tid;
  ulong s_off = 0ul;
  for (int d = int(p.rank) - 1; d >= 0; --d) {
    const uint dim = p.out_dims[d];
    const uint idx = rem % dim;
    rem /= dim;
    s_off += ulong(idx) * p.in_strides[p.perm[d]];
  }
  dst[tid] = src[s_off];
}

struct AvgPoolParams {
  uint n;
  uint c;
  uint h_in;
  uint w_in;
  uint h_out;
  uint w_out;
  uint kh;
  uint kw;
  uint sh;
  uint sw;
  uint pt;
  uint pl;
  uint count_include_pad;
};

kernel void avg_pool2d_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant AvgPoolParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) {
  const uint ox = gid.x;
  const uint oy = gid.y;
  const uint ch = gid.z % p.c;
  const uint batch = gid.z / p.c;
  if (ox >= p.w_out || oy >= p.h_out || batch >= p.n) return;
  const ulong plane = (ulong(batch) * p.c + ch) * p.h_in * p.w_in;
  float sum = 0.0f;
  uint cnt = 0u;
  for (uint kh = 0u; kh < p.kh; ++kh) {
    const int iy = int(oy * p.sh + kh) - int(p.pt);
    const bool vy = iy >= 0 && iy < int(p.h_in);
    for (uint kw = 0u; kw < p.kw; ++kw) {
      const int ix = int(ox * p.sw + kw) - int(p.pl);
      if (vy && ix >= 0 && ix < int(p.w_in)) {
        sum += float(src[plane + uint(iy) * p.w_in + uint(ix)]);
        ++cnt;
      } else if (p.count_include_pad != 0u) {
        ++cnt;
      }
    }
  }
  dst[((ulong(batch) * p.c + ch) * p.h_out + oy) * p.w_out + ox] =
      half(cnt > 0u ? (sum / float(cnt)) : 0.0f);
}

struct ReduceParams {
  uint outer;
  uint reduce_dim;
  uint inner;
  uint mode;  // 0=mean, 1=sum, 2=l2, 3=sum_sq, 4=sqrt_sum
};

kernel void reduce_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant ReduceParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const uint total = p.outer * p.inner;
  if (tid >= total) return;
  const uint o = tid / p.inner;
  const uint i = tid % p.inner;
  const ulong base = ulong(o) * p.reduce_dim * p.inner + i;
  float acc = 0.0f;
  for (uint r = 0u; r < p.reduce_dim; ++r) {
    const float v = float(src[base + ulong(r) * p.inner]);
    if (p.mode == 2u || p.mode == 3u) acc = fma(v, v, acc);
    else acc += v;
  }
  if (p.mode == 0u) acc /= float(max(p.reduce_dim, 1u));
  else if (p.mode == 2u || p.mode == 4u) acc = sqrt(acc);
  dst[tid] = half(acc);
}

struct TileExpandParams {
  uint rank;
  uint count;
  uint in_dims[6];
  uint in_strides[6];
  uint out_dims[6];
};

// General ND broadcast (Expand) and modulo repeat (Tile) kernel.
kernel void tile_expand_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant TileExpandParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= p.count) return;
  uint rem = tid;
  ulong s_off = 0ul;
  for (int d = int(p.rank) - 1; d >= 0; --d) {
    const uint od = p.out_dims[d];
    const uint id = p.in_dims[d];
    const uint idx = rem % od;
    rem /= od;
    const uint sidx = id == 1u ? 0u : (idx % id);
    s_off += ulong(sidx) * p.in_strides[d];
  }
  dst[tid] = src[s_off];
}
