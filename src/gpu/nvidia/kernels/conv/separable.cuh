// Sections: Geometry; Worker; Weights.
//
// The kernel of the separable residual layers (kernels/conv/separable.h). Each warp works alone, with the
// weights of the whole layer in its registers: it goes down strips of sixteen columns. A lane has the points
// and the channels of an operand of the tensor cores: at a row it reads the one below, adds its share to the
// three rows of sums that see it, and the oldest of them, complete, goes to the products as it is. Nothing
// passes through the shared memory, and no warp waits for another one.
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

namespace kirari::gpu::cuda::separable {

using operand::kAcross;
using resident::as_half2;
using resident::as_word;
using resident::within;

// --- Geometry ---

inline constexpr int kWarps = 8, kThreads = kWarps * 32;  // each thread has 255 registers

struct Params {
  const char* in = nullptr;  // the point (0, 0) of the first image: halves by pixel
  char* out = nullptr;
  int height = 0, width = 0;  // of an image
  int strips = 0;             // of an image
  unsigned by_strips = 0;     // residual::inverse
  long image = 0;             // bytes from an image to the next
  int row = 0;                // and from a row to the next
  StripShares shares;         // of the strips of all the images
  const uint2* w = nullptr;   // pack
  float slope = 1.F;          // at most 1
  Dead dead;                  // what the launches before have finished with
};

inline void cut(Params& p, int height, int width, int images, int point, int blocks) {
  p.height = height;
  p.width = width;
  p.strips = (width + kAcross - 1) / kAcross;
  p.by_strips = residual::inverse(p.strips);
  p.row = width * point;
  p.image = static_cast<long>(height) * p.row;
  p.shares = share_strips(images * p.strips, height, blocks * kWarps, 2);
}

// --- Worker ---

template <int C>
struct Worker {
  static constexpr int kSixteens = C / 16, kPoint = C * 2;
  // A lane reads the points up to a column after its strip, and one before.
  static_assert((kAcross + 1) * kPoint <= static_cast<int>(kReadAround));
  // The words of a lane: of two points eight columns apart, four channels of each sixteen.
  using Words = std::uint32_t[kSixteens][4];
  struct Held {
    std::uint32_t taps[3][3][kSixteens][2];              // by rows, by columns; two pairs of channels
    std::uint32_t products[kSixteens][kSixteens][2][2];  // outputs, inputs, half of the outputs, word
    std::uint32_t bias[kSixteens][2];
  };

  const Params& p;
  const int lane;

  __device__ __forceinline__ void weights(Held& w) const {
    const uint2* from = p.w + lane;
    const auto next = [&](std::uint32_t (&to)[2]) {
      const uint2 v = __ldg(from);
      from += 32;
      to[0] = v.x;
      to[1] = v.y;
    };
#pragma unroll
    for (int t = 0; t < 9; ++t)
#pragma unroll
      for (int i = 0; i < kSixteens; ++i) next(w.taps[t / 3][t % 3][i]);
#pragma unroll
    for (int j = 0; j < kSixteens; ++j)
#pragma unroll
      for (int i = 0; i < kSixteens; ++i)
#pragma unroll
        for (int q = 0; q < 2; ++q) next(w.products[j][i][q]);
#pragma unroll
    for (int j = 0; j < kSixteens; ++j) next(w.bias[j]);
  }

  // What the rows read so far give to the next two rows of outputs.
  using Sums = __half2[2][kSixteens][4];
  // A row goes into the sums; row: its first point of the lane, at its channels. full: the row of outputs
  // above it, now complete.
  __device__ __forceinline__ void add(const char* row, const operand::Sides& sides, const Held& w, Sums& sum,
                                      Words& full) const {
#pragma unroll
    for (int i = 0; i < kSixteens; ++i) {
      std::uint32_t v[3][4];
#pragma unroll
      for (int dx = 0; dx < 3; ++dx) operand::load<kPoint>(row + ((dx - 1) * kPoint + i * 32), v[dx]);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        v[0][k] &= sides.before[k % 2];
        v[2][k] &= sides.after[k % 2];
        const auto tap = [&](int dy, int dx) { return as_half2(w.taps[dy][dx][i][k / 2]); };
        __half2 last = sum[0][i][k], middle = sum[1][i][k], first = __hmul2(tap(0, 0), as_half2(v[0][k]));
#pragma unroll
        for (int dx = 0; dx < 3; ++dx) {
          last = __hfma2(tap(2, dx), as_half2(v[dx][k]), last);
          middle = __hfma2(tap(1, dx), as_half2(v[dx][k]), middle);
          if (dx > 0) first = __hfma2(tap(0, dx), as_half2(v[dx][k]), first);
        }
        full[i][k] = as_word(last);
        sum[0][i][k] = middle;
        sum[1][i][k] = first;
      }
    }
  }
  // The same below the last row: zeros.
  __device__ __forceinline__ static void add_nothing(Sums& sum, Words& full) {
#pragma unroll
    for (int i = 0; i < kSixteens; ++i)
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        full[i][k] = as_word(sum[0][i][k]);
        sum[0][i][k] = sum[1][i][k];
        sum[1][i][k] = __float2half2_rn(0.F);
      }
  }

  // The outputs of a row, from their input to the products. own, to: the first point of the lane.
  __device__ __forceinline__ void finish(const Words& a, const Held& w, const char* own, char* to,
                                         const bool (&mine)[2]) const {
    std::uint32_t d[kSixteens][2][2];
#pragma unroll
    for (int j = 0; j < kSixteens; ++j)
#pragma unroll
      for (int q = 0; q < 2; ++q) d[j][q][0] = d[j][q][1] = w.bias[j][q];
    // One input after the other for all the outputs: an output does not wait for its own sum.
#pragma unroll
    for (int i = 0; i < kSixteens; ++i)
#pragma unroll
      for (int j = 0; j < kSixteens; ++j)
#pragma unroll
        for (int q = 0; q < 2; ++q)
          ptx::mma_f16(d[j][q], a[i], w.products[j][i][q][0], w.products[j][i][q][1]);
    const __half2 slope = __float2half2_rn(p.slope);
#pragma unroll
    for (int j = 0; j < kSixteens; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int at = 8 * h * kPoint + j * 32;
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(own + at));
        const auto done = [&](std::uint32_t x, std::uint32_t more) {
          return as_word(resident::rectified(__hadd2(as_half2(x), as_half2(more)), slope));
        };
        const uint2 r = make_uint2(done(v.x, d[j][0][h]), done(v.y, d[j][1][h]));
        if (mine[h]) *reinterpret_cast<uint2*>(to + at) = r;
      }
  }

  // The rows [first, end) of a strip.
  __device__ __forceinline__ void descend(int strip, int first, int end, const Held& w) const {
    const int image = residual::over(strip, p.by_strips),
              x = (strip - image * p.strips) * kAcross + (lane >> 2);
    const long at = image * p.image + (x * kPoint + (lane & 3) * 8);
    const char* const in = p.in + at;
    char* const out = p.out + at;
    const operand::Sides sides = operand::sides(x, p.width);
    const bool mine[2] = {x < p.width, x + 8 < p.width};
    Sums sum;
#pragma unroll
    for (int k = 0; k < 2 * kSixteens * 4; ++k)
      sum[k / (kSixteens * 4)][k / 4 % kSixteens][k % 4] = __float2half2_rn(0.F);
    // The first two turns only bring what the first row sees above itself.
#pragma unroll 1
    for (int y = first - 2; y < end; ++y) {
      Words full;
      if (within(y + 1, p.height))
        add(in + static_cast<long>(y + 1) * p.row, sides, w, sum, full);
      else
        add_nothing(sum, full);
      const long row = static_cast<long>(y) * p.row;
      if (y >= first) finish(full, w, in + row, out + row, mine);
    }
  }
};

// Throws: with what p.dead holds to throw away.
template <int C, bool Throws>
__global__ void __launch_bounds__(kThreads, 1) layer(const Params p) {
  if constexpr (Throws) discard(p.dead);
  const int warp = static_cast<int>(threadIdx.x) >> 5, rank = static_cast<int>(blockIdx.x) * kWarps + warp;
  const Worker<C> worker{p, static_cast<int>(threadIdx.x) & 31};
  typename Worker<C>::Held weights;
  worker.weights(weights);
  each_strip(p.shares, rank,
             [&](int strip, int first, int end) { worker.descend(strip, first, end, weights); });
}

// --- Weights ---

// The weights in the order of the registers of a warp, by lanes. depth(channel, tap), product(output, input),
// bias(output): the bits of a half.
template <int C, class Depth, class Product, class Bias>
std::vector<uint2> pack(const Depth& depth, const Product& product, const Bias& bias) {
  std::vector<uint2> to;
  const auto put = [&](int first, const auto& of) { operand::put_four(to, first, of); };
  for (int t = 0; t < 9; ++t)
    for (int i = 0; i < C / 16; ++i)
      for (int lane = 0; lane < 32; ++lane) put(16 * i + 4 * (lane & 3), [&](int c) { return depth(c, t); });
  // The outputs come out in the order of the operand of the next layer (operand.cuh).
  for (int j = 0; j < C / 16; ++j)
    for (int i = 0; i < C / 16; ++i)
      for (int q = 0; q < 2; ++q)
        for (int lane = 0; lane < 32; ++lane) {
          const int column = lane >> 2, output = 16 * j + 4 * (column >> 1) + 2 * q + (column & 1);
          put(16 * i + 4 * (lane & 3), [&](int c) { return product(output, c); });
        }
  for (int j = 0; j < C / 16; ++j)
    for (int lane = 0; lane < 32; ++lane) put(16 * j + 4 * (lane & 3), bias);
  return to;
}

}  // namespace kirari::gpu::cuda::separable
