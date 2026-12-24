// Sections: Geometry; Worker; Weights.
//
// The kernel of the last convolutions of a block (kernels/conv/plain.h), with sums in f16. Each warp works
// alone, with the weights of eight outputs in its registers, for all the inputs: it goes down strips of
// sixteen columns. It reads a row once, whose products go at once into the sums of the three rows of outputs
// that see it. Nothing passes through the shared memory, and no warp waits for another one; those of a block
// that make the outputs of the same points read them together.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <vector>

#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/conv/operand.cuh"
#include "gpu/nvidia/kernels/conv/resident.cuh"
#include "gpu/nvidia/kernels/discard.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/kernels/strips.cuh"

namespace kirari::gpu::cuda::plain {

using operand::kAcross;
using resident::as_half2;
using resident::as_word;
using resident::within;

// --- Geometry ---

inline constexpr int kWarps = 8, kThreads = kWarps * 32;  // each thread has 255 registers

struct Params {
  const char* in = nullptr;  // the point (0, 0) of the first image: halves by pixel
  char* out = nullptr;
  int height = 0, width = 0;       // of an image
  int strips = 0;                  // of an image
  unsigned by_strips = 0;          // residual::inverse
  int in_row = 0, out_row = 0;     // bytes
  long next_in = 0, next_out = 0;  // from an image to the next
  StripShares shares;              // of the strips of all the images, between the warps of eight outputs
  const uint2* w = nullptr;        // pack
  Dead dead;                       // what the launches before have finished with
};

// --- Worker ---

// Eights: of outputs.
template <int C, int Eights>
struct Worker {
  static constexpr int kSixteens = C / 16, kPoint = C * 2, kOutPoint = Eights * 16;
  // A lane reads the points up to a column after its strip, and one before.
  static_assert((kAcross + 1) * kPoint <= static_cast<int>(kReadAround));
  struct Held {
    std::uint32_t taps[3][3][kSixteens][2];  // by rows, by columns
    std::uint32_t bias;
  };
  // The points of a row, those before and those after.
  using Row = std::uint32_t[3][kSixteens][4];
  // Of a row of outputs, two sums: a product never waits for the one before.
  using Sum = std::uint32_t[2][2];

  const Params& p;
  const int lane, eight;

  __device__ __forceinline__ void weights(Held& w) const {
    const uint2* const from = p.w + eight * (9 * kSixteens + 1) * 32 + lane;
#pragma unroll
    for (int i = 0; i < 9 * kSixteens; ++i) {
      const uint2 v = __ldg(from + i * 32);
      std::uint32_t (&to)[2] = w.taps[i / (3 * kSixteens)][i / kSixteens % 3][i % kSixteens];
      to[0] = v.x;
      to[1] = v.y;
    }
    w.bias = __ldg(from + 9 * kSixteens * 32).x;
  }

  __device__ __forceinline__ static void read(const char* row, const operand::Sides& sides, Row& a) {
#pragma unroll
    for (int dx = 0; dx < 3; ++dx)
#pragma unroll
      for (int i = 0; i < kSixteens; ++i) operand::load<kPoint>(row + ((dx - 1) * kPoint + i * 32), a[dx][i]);
#pragma unroll
    for (int i = 0; i < kSixteens; ++i)
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        a[0][i][k] &= sides.before[k % 2];
        a[2][i][k] &= sides.after[k % 2];
      }
  }
  __device__ __forceinline__ static void products(Sum& sum, const Row& a,
                                                  const std::uint32_t (&w)[3][kSixteens][2]) {
#pragma unroll
    for (int i = 0; i < 3 * kSixteens; ++i) {
      const std::uint32_t (&taps)[2] = w[i / kSixteens][i % kSixteens];
      ptx::mma_f16(sum[i % 2], a[i / kSixteens][i % kSixteens], taps[0], taps[1]);
    }
  }

  // The rows [first, end) of a strip.
  __device__ __forceinline__ void descend(int strip, int first, int end, const Held& w) const {
    const int image = residual::over(strip, p.by_strips),
              x = (strip - image * p.strips) * kAcross + (lane >> 2);
    const char* const in = p.in + (image * p.next_in + (x * kPoint + (lane & 3) * 8));
    char* const out = p.out + (image * p.next_out + (x * kOutPoint + eight * 16 + (lane & 3) * 4));
    const operand::Sides sides = operand::sides(x, p.width);
    const bool mine[2] = {x < p.width, x + 8 < p.width};
    Sum sum[3];  // of the rows y − 1, y, y + 1
#pragma unroll
    for (int i = 0; i < 12; ++i) sum[i / 4][i / 2 % 2][i % 2] = 0U;
#pragma unroll 1
    for (int y = first - 1; y <= end; ++y) {
      if (within(y, p.height)) {
        Row a;
        read(in + static_cast<long>(y) * p.in_row, sides, a);
        if (y > first) products(sum[0], a, w.taps[2]);
        if (y >= first && y < end) products(sum[1], a, w.taps[1]);
        if (y + 1 < end) products(sum[2], a, w.taps[0]);
      }
      if (y > first) {
        char* const row = out + static_cast<long>(y - 1) * p.out_row;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const __half2 v =
              __hadd2(__hadd2(as_half2(sum[0][0][h]), as_half2(sum[0][1][h])), as_half2(w.bias));
          if (mine[h]) *reinterpret_cast<std::uint32_t*>(row + 8 * h * kOutPoint) = as_word(v);
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        sum[0][i / 2][i % 2] = sum[1][i / 2][i % 2];
        sum[1][i / 2][i % 2] = sum[2][i / 2][i % 2];
        sum[2][i / 2][i % 2] = 0U;
      }
    }
  }
};

// Throws: with what p.dead holds to throw away.
template <int C, int Eights, bool Throws>
__global__ void __launch_bounds__(kThreads, 1) layer(const Params p) {
  if constexpr (Throws) discard(p.dead);
  const int warp = static_cast<int>(threadIdx.x) >> 5, rank = static_cast<int>(blockIdx.x) * kWarps + warp;
  const Worker<C, Eights> worker{p, static_cast<int>(threadIdx.x) & 31, warp % Eights};
  typename Worker<C, Eights>::Held weights;
  worker.weights(weights);
  each_strip(p.shares, rank / Eights,
             [&](int strip, int first, int end) { worker.descend(strip, first, end, weights); });
}

// --- Weights ---

// The weights in the order of the registers of a warp, by lanes. tap(output, tap, input), bias(output): the
// bits of a half.
template <int C, int Eights, class Tap, class Bias>
std::vector<uint2> pack(const Tap& tap, const Bias& bias) {
  std::vector<uint2> to;
  for (int e = 0; e < Eights; ++e) {
    for (int t = 0; t < 9; ++t)
      for (int i = 0; i < C / 16; ++i)
        for (int lane = 0; lane < 32; ++lane)
          operand::put_four(to, 16 * i + 4 * (lane & 3),
                            [&](int input) { return tap(8 * e + (lane >> 2), t, input); });
    for (int lane = 0; lane < 32; ++lane) {
      const int output = 8 * e + 2 * (lane & 3);
      to.push_back({bias(output) | bias(output + 1) << 16U, 0U});
    }
  }
  return to;
}

}  // namespace kirari::gpu::cuda::plain
