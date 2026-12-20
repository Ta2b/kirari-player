// The device building blocks of fused TemporalFix (tfix_fused_kernels.cu, tfix_blend_kernels.cu), on top of
// the warp library (warp.cuh): the graph's Resize (half-pixel bilinear, any sizes), GridSample with zeros
// outside, the sigmoid.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "gpu/nvidia/kernels/warp/warp.cuh"
#include "gpu/nvidia/nets/tfix/tfix_fused_kernels.h"

namespace kirari::gpu::cuda::tfix {

using warp::Axis;

// The graph's half-pixel linear Resize from a grid of n_in points to n_out, along an axis: the two neighbours
// and the weight of point p (position clamped to [0, n_in − 1], like onnxruntime and TensorRT).
__device__ __forceinline__ Axis resize_axis(int p, int n_in, int n_out) {
  return warp::coarse_axis(p, static_cast<float>(n_in) / static_cast<float>(n_out), n_in);
}

__device__ __forceinline__ float at(const __half* plane, int y, int x, int width) {
  return __half2float(plane[static_cast<long long>(y) * width + x]);
}

// The Resize of an h × w plane read at point (y, x) of the target grid, whose axes are given.
__device__ __forceinline__ float resized(const __half* plane, int width, const Axis& ax, const Axis& ay) {
  return warp::lerp2(at(plane, ay.i0, ax.i0, width), at(plane, ay.i0, ax.i1, width),
                     at(plane, ay.i1, ax.i0, width), at(plane, ay.i1, ax.i1, width), ax, ay);
}

// Bilinear GridSample, align_corners 0, zeros outside: the four neighbours of (px, py) in pixels and their
// weights, zero for a neighbour outside the image (index brought back to 0). valid: the sum of the weights
// (the GridSample of a plane of ones).
struct ZeroTap {
  int index[4];
  float weight[4];
  float valid;
};

__device__ __forceinline__ ZeroTap zero_tap(float px, float py, int height, int width) {
  // Bounded: beyond, all the neighbours are outside; a NaN or oversized flow does not reach the conversion.
  px = fminf(fmaxf(px, -2.0F), static_cast<float>(width) + 1.0F);
  py = fminf(fmaxf(py, -2.0F), static_cast<float>(height) + 1.0F);
  const float fx = floorf(px);
  const float fy = floorf(py);
  const int x0 = static_cast<int>(fx);
  const int y0 = static_cast<int>(fy);
  const float ax = px - fx;
  const float ay = py - fy;
  ZeroTap t;
  t.valid = 0.0F;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int x = x0 + (i & 1);
    const int y = y0 + (i >> 1);
    const bool inside = x >= 0 && x < width && y >= 0 && y < height;
    const float w = ((i & 1) != 0 ? ax : 1.0F - ax) * ((i >> 1) != 0 ? ay : 1.0F - ay);
    t.index[i] = inside ? y * width + x : 0;
    t.weight[i] = inside ? w : 0.0F;
    t.valid += t.weight[i];
  }
  return t;
}

__device__ __forceinline__ float zero_sample(const __half* plane, const ZeroTap& t) {
  float sum = 0.0F;
#pragma unroll
  for (int i = 0; i < 4; ++i) sum += t.weight[i] * __half2float(plane[t.index[i]]);
  return sum;
}

// A window buffer (X_b, Y_b, the head's input or output) seen for one support: in planes, or per pixel at
// stride ld (TfixShape::native). Channel c of point at (y · width + x) is base[c · cs + at · ps].
struct View {
  __half* base;
  long long cs;
  int ps;
  __device__ __forceinline__ __half& operator()(int c, long long at) const { return base[c * cs + at * ps]; }
  __device__ __forceinline__ float get(int c, long long at) const { return __half2float((*this)(c, at)); }
  // Per pixel: the stride of a point (8, 16 or 32 channels); in planes, 1.
  __device__ __forceinline__ bool pixel() const { return ps != 1; }
  // Channels c and c + 1 (c even): per pixel, one 4-byte read.
  __device__ __forceinline__ float2 pair(int c, long long at) const {
    if (!pixel()) return make_float2(get(c, at), get(c + 1, at));
    return __half22float2(*reinterpret_cast<const __half2*>(base + at * ps + c));
  }
};

// Support k of the buffer at offset offset (elements) of the zone, plane points per channel, stride ld.
__device__ __forceinline__ View view(const TfixShape& s, std::size_t offset, int ld, long long plane, int k) {
  __half* base = static_cast<__half*>(s.zone) + offset + static_cast<long long>(k) * ld * plane;
  return s.native ? View{base, 1, ld} : View{base, plane, 1};
}

// Channels [0, N) of point at of v, in f32. Per pixel, in 16-byte reads: the point's stride, a multiple of 8,
// contains at least N rounded up to 8 (one thread per channel used to read 2 bytes at the point's stride,
// scattered).
template <int N>
__device__ __forceinline__ void load_point(const View& v, long long at, float (&dst)[N]) {
  if (!v.pixel()) {
#pragma unroll
    for (int c = 0; c < N; ++c) dst[c] = v.get(c, at);
    return;
  }
  const auto* point = reinterpret_cast<const uint4*>(v.base + at * v.ps);
#pragma unroll
  for (int q = 0; q < (N + 7) / 8; ++q) {
    const uint4 raw = point[q];
    const auto* pairs = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __half22float2(pairs[j]);
      if (8 * q + 2 * j < N) dst[8 * q + 2 * j] = f.x;
      if (8 * q + 2 * j + 1 < N) dst[8 * q + 2 * j + 1] = f.y;
    }
  }
}

// Point at of v, channels [0, N) of src. Per pixel, written in 16 bytes up to the stride of the native inputs
// (kernels::tfix_in_ld), the extra channels as zero: the convolution reads them (zero weights, but 0 · NaN
// would give NaN). One thread per channel used to write 2 bytes at the point's stride: three to four times
// the glue's time. Ld: the channels written per point, at most v's stride (24 for the head's compact input,
// whose channel 24 the head redoes).
template <int N, int Ld = (N + 15) / 16 * 16>  // kernels::tfix_in_ld(N, true), host only
__device__ __forceinline__ void store_point(const View& v, long long at, const __half (&src)[N]) {
  static_assert(Ld % 8 == 0, "points written in 16 bytes");
  constexpr int kLd = Ld;
  if (!v.pixel()) {
#pragma unroll
    for (int c = 0; c < N; ++c) v(c, at) = src[c];
    return;
  }
  auto* point = reinterpret_cast<uint4*>(v.base + at * v.ps);
  const __half zero = __float2half_rn(0.0F);
#pragma unroll
  for (int q = 0; q < kLd / 8; ++q) {
    uint4 raw;
    auto* pairs = reinterpret_cast<__half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = 8 * q + 2 * j;
      pairs[j] =
          __halves2half2(c < N ? src[c < N ? c : 0] : zero, c + 1 < N ? src[c + 1 < N ? c + 1 : 0] : zero);
    }
    point[q] = raw;
  }
}

// The input flow of block level + 1 of a support (channels 24 and 25 of X_level), at channel c of v: in
// X_level, or at level 2 under TfixShape::flow_compact stored alone at the start of X2's place, two channels
// per point. The fused level-2 glue alone then writes it, conf_kernel and blend_kernel read it: 4 bytes per
// point instead of a 32-byte sector taken from a 64-byte point.
struct FlowView {
  View v;
  int c;
};
template <bool Compact>
__device__ __forceinline__ FlowView level2_flow(const TfixShape& s, long long plane, int k) {
  if constexpr (Compact) return {view(s, s.x[2], 2, plane, k), 0};
  return {view(s, s.x[2], s.xld[2], plane, k), 24};
}
// The input flow of block 2 (channels 24 and 25 of X1), the same way under TfixShape::flow1_compact: the
// fused level-1 glue alone then writes it, the level-2 glue reads it. plane: level 1's.
__device__ __forceinline__ FlowView level1_flow(const TfixShape& s, long long plane, int k) {
  if (s.flow1_compact) return {view(s, s.x[1], 2, plane, k), 0};
  return {view(s, s.x[1], s.xld[1], plane, k), 24};
}

// The Resize of a channel of v (h × w, width width) at the target point whose axes are given.
__device__ __forceinline__ float resized(const View& v, int c, int width, const Axis& ax, const Axis& ay) {
  const auto p = [&](int y, int x) { return v.get(c, static_cast<long long>(y) * width + x); };
  return warp::lerp2(p(ay.i0, ax.i0), p(ay.i0, ax.i1), p(ay.i1, ax.i0), p(ay.i1, ax.i1), ax, ay);
}

__device__ __forceinline__ float sigmoid(float x) {
  return 1.0F / (1.0F + __expf(-x));
}

// The 5 × 5 binomial blur followed by the exact reduction by a factor of 2 (level 2) amounts to a single
// separable six-point kernel, (1 4 6 4 1 0 + 0 1 4 6 4 1) / 32, over rows and columns 2 p − 2 to 2 p + 3.
__device__ __forceinline__ float half_kernel(int i) {
  constexpr float kWeights[6] = {1.0F / 32, 5.0F / 32, 10.0F / 32, 10.0F / 32, 5.0F / 32, 1.0F / 32};
  return kWeights[i];
}

__device__ __forceinline__ const __half* half_ptr(const void* p, std::size_t offset = 0) {
  return static_cast<const __half*>(p) + offset;
}
__device__ __forceinline__ __half* half_ptr(void* p, std::size_t offset = 0) {
  return static_cast<__half*>(p) + offset;
}

// The network image of position r of the window: the work image, or at half size the kept averaged image.
__device__ __forceinline__ const __half* net_image(const TfixShape& s, int r) {
  return s.half ? half_ptr(s.table->packed[r], s.image) : half_ptr(s.table->rgb[r]);
}

// Level l of the pyramid of position r of the window (7 planes: image then features).
__device__ __forceinline__ const __half* pyramid(const TfixShape& s, int r, int level) {
  return half_ptr(s.table->packed[r], s.pyramid[level]);
}

}  // namespace kirari::gpu::cuda::tfix
