// The device building blocks of TemporalFix's blocks (tfix_fused_kernels.h), on top of the warp library
// (warp.cuh): the graph's Resize (half-pixel bilinear, any sizes), and the points of their inputs and
// outputs, read and written sixteen bytes at a time.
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

// The channels [0, N) of a point, in f32: it has at least N of them, rounded up to 8.
template <int N>
__device__ __forceinline__ void load_point(const __half* point, float (&dst)[N]) {
#pragma unroll
  for (int q = 0; q < (N + 7) / 8; ++q) {
    const uint4 raw = reinterpret_cast<const uint4*>(point)[q];
    const auto* pairs = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __half22float2(pairs[j]);
      if (8 * q + 2 * j < N) dst[8 * q + 2 * j] = f.x;
      if (8 * q + 2 * j + 1 < N) dst[8 * q + 2 * j + 1] = f.y;
    }
  }
}

// The same, written up to the next multiple of 16 channels (kernels::tfix_in_ld): the convolution reads the
// extra ones, zeros (zero weights, but 0 · NaN would give NaN).
template <int N>
__device__ __forceinline__ void store_point(uint4* point, const __half (&src)[N]) {
  constexpr int kLd = (N + 15) / 16 * 16;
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

}  // namespace kirari::gpu::cuda::tfix
