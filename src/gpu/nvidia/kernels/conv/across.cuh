// F(4,3) across, the three rows of taps as they are: half of the products of a direct 3×3, for the layers of
// an RTX 20 (nets/span/turing_block.cuh, kernels/conv/across_layer.cuh). The points of a cell, the way there
// and back, those of F(5,2) too, and the barriers between the warps that multiply and those that move.
#pragma once

#include <array>
#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/resident.cuh"

namespace kirari::gpu::cuda::conv_across {

inline constexpr int kRows = 3;    // of a tile, and of taps
inline constexpr int kPoints = 6;  // of a cell of four pixels: 0, ±kA, ±kB and infinity
inline constexpr float kA = .75F, kB = 1.5F, kA2 = kA * kA, kB2 = kB * kB;

// --- Transforms ---

__device__ __forceinline__ __half2 fma2(float k, __half2 x, __half2 y) {
  return __hfma2(__float2half2_rn(k), x, y);
}

// The six points of a cell from its pixels, the first one on its left and the last one on its right: twelve
// operations.
__device__ __forceinline__ void to_points(__half2 (&e)[kPoints]) {
  const __half2 v0 = fma2(-kB2, e[2], e[4]), v1 = fma2(-kB2, e[1], e[3]);
  const __half2 v2 = fma2(-kA2, e[2], e[4]), v3 = fma2(-kA2, e[1], e[3]);
  e[0] = fma2(kA2 * kB2, e[0], fma2(-kA2, e[2], v0));
  e[5] = fma2(kA2 * kB2, e[1], fma2(-kA2 - kB2, e[3], e[5]));
  e[1] = fma2(kA, v1, v0);
  e[2] = fma2(-kA, v1, v0);
  e[3] = fma2(kB, v3, v2);
  e[4] = fma2(-kB, v3, v2);
}
// The four pixels of a cell from its sums, with the bias: fourteen operations.
__device__ __forceinline__ void to_pixels(const __half2 (&m)[kPoints], __half2 bias, __half2 (&v)[4]) {
  const __half2 s0 = __hadd2(m[1], m[2]), s1 = __hsub2(m[1], m[2]);
  const __half2 s2 = __hadd2(m[3], m[4]), s3 = __hsub2(m[3], m[4]);
  v[0] = __hadd2(__hadd2(__hadd2(m[0], bias), s0), s2);
  v[1] = fma2(kB, s3, fma2(kA, s1, bias));
  v[2] = fma2(kB2, s2, fma2(kA2, s0, bias));
  v[3] = fma2(kB * kB2, s3, fma2(kA * kA2, s1, __hadd2(m[5], bias)));
}
// The five of a cell of F(5,2), whose taps are two: sixteen operations.
__device__ __forceinline__ void to_pixels(const __half2 (&m)[kPoints], __half2 bias, __half2 (&v)[5]) {
  const __half2 s0 = __hadd2(m[1], m[2]), s1 = __hsub2(m[1], m[2]);
  const __half2 s2 = __hadd2(m[3], m[4]), s3 = __hsub2(m[3], m[4]);
  v[0] = __hadd2(__hadd2(__hadd2(m[0], bias), s0), s2);
  v[1] = fma2(kB, s3, fma2(kA, s1, bias));
  v[2] = fma2(kB2, s2, fma2(kA2, s0, bias));
  v[3] = fma2(kB * kB2, s3, fma2(kA * kA2, s1, bias));
  v[4] = fma2(kB2 * kB2, s2, fma2(kA2 * kA2, s0, __hadd2(m[5], bias)));
}

// The three taps of a row at the six points.
inline std::array<float, kPoints> weights_at(float left, float middle, float right) {
  constexpr float a = 1.F / (2.F * kA2 * (kA2 - kB2)), b = 1.F / (2.F * kB2 * (kB2 - kA2));
  const float even_a = (kA2 * right + left) * a, even_b = (kB2 * right + left) * b;
  return {left / (kA2 * kB2),       kA * a * middle + even_a,  -kA * a * middle + even_a,
          kB * b * middle + even_b, -kB * b * middle + even_b, right};
}
// The two of F(5,2).
inline std::array<float, kPoints> weights_at(float left, float right) {
  std::array<float, kPoints> points = weights_at(left, right, 0.F);
  points[kPoints - 1] = right;
  return points;
}

// --- Barriers ---

// What one kind of warps waits for: the tile to multiply, the sums to take out, the room that they leave. The
// others say when it is there and go on, without waiting at that barrier: the producer and the consumer of
// the PTX ISA (barrier.arrive, barrier.sync). __syncthreads() is for a block that waits as a whole, at one
// place of the code.
enum class Need : int { kTile = 1, kSums = 2, kRoom = 3 };
template <Need N, int Warps>
__device__ __forceinline__ void ready() {
  asm volatile("bar.arrive %0, %1;" ::"n"(static_cast<int>(N)), "n"(Warps * 32) : "memory");
}
template <Need N, int Warps>
__device__ __forceinline__ void wait_for() {
  asm volatile("bar.sync %0, %1;" ::"n"(static_cast<int>(N)), "n"(Warps * 32) : "memory");
}

}  // namespace kirari::gpu::cuda::conv_across
