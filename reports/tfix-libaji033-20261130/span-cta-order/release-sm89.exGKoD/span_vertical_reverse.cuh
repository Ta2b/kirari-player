#pragma once
#include "gpu/cuda/backend/span_native_wino_vertical.cuh"
#include "cta_geometry.h"
namespace kirari::gpu::cuda::span_native::vertical {
template <int C, bool Gate, bool Flat, bool Cat, bool L1Input = false, bool DirectRelu = false>
__device__ __forceinline__ void convolution_reverse_tile(Params p, Params cat) {
  static_assert(C == 48 || C == 64);
  constexpr bool Prepared = C == 48;
  constexpr bool Packed = C == 48 || Flat;
  static_assert((kWidth * kHeight * kStride<C> + C * C) * sizeof(__half) <= kShared<C>);
  extern __shared__ __align__(16) unsigned char raw[];
  auto* s = reinterpret_cast<__half*>(raw);
  const auto shared = smem_u32(s);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  static_assert(C == 64 && !Gate && Flat && !Cat && L1Input && !DirectRelu);
  const unsigned bx = span_cta::reverse_axis(blockIdx.x, gridDim.x);
  const unsigned by = span_cta::reverse_axis(blockIdx.y, gridDim.y);
  const int x0 = static_cast<int>(bx) * kWidth;
  // Aligner la tuile pour qu'elle ne franchisse jamais une frontière de masque ni une paire.
  const int y0 = (p.y0 & ~(kHeight - 1)) + static_cast<int>(by) * kHeight;
  if (p.mask != nullptr) {
    const unsigned row = static_cast<unsigned>(y0 / kTH);
    const unsigned tile = row * gridDim.x + bx;
    if (((__ldg(p.mask + (tile >> 5U)) >> (tile & 31U)) & 1U) == 0U) return;
  }
  if constexpr (Prepared)
    prepare_input<C>(s, p, x0, y0, tid);
  else
    load_halo<C, L1Input>(shared, p, x0, y0, tid);
  __syncthreads();
  constexpr int kGroups = C == 48 ? 3 : 2;
  constexpr int kInner = C / 16, kGroup = C / kGroups;
  const int local_y = (warp / kGroups) * 2, channel = (warp % kGroups) * kGroup;
  Frag<Acc::kF16> acc[2][kPoints][kGroup / 8];
#pragma unroll
  for (int f = 0; f < 2; ++f)
#pragma unroll
    for (int a = 0; a < kPoints; ++a)
#pragma unroll
      for (int n = 0; n < kGroup / 8; ++n) acc[f][a][n].clear();
  const unsigned base =
      shared +
      static_cast<unsigned>(
          (((Prepared ? 2 * local_y : local_y) * kRawWidth + (lane & 15)) * kStride<C> + (lane >> 4) * 8) *
          2);
  const auto accumulate = [&](int dx, int step) {
    std::uint32_t a[2][4][4];
    if constexpr (!Prepared) {
#pragma unroll
      for (int f = 0; f < 2; ++f)
#pragma unroll
        for (int r = 0; r < 4; ++r)
          ldmatrix4(a[f][r], base + static_cast<std::uint32_t>(
                                        ((r * kRawWidth + dx + 16 * f) * kStride<C> + step * 16) * 2));
    }
#pragma unroll
    for (int point = 0; point < kPoints; ++point) {
      constexpr int kStart[4]{0, 1, 2, 1}, kEnd[4]{2, 2, 1, 3};
      std::uint32_t v[2][4];
      if constexpr (Prepared) {
#pragma unroll
        for (int f = 0; f < 2; ++f)
          ldmatrix4(v[f], base + static_cast<std::uint32_t>(
                                     ((point * kRawWidth + dx + 16 * f) * kStride<C> + step * 16) * 2));
      } else {
#pragma unroll
        for (int f = 0; f < 2; ++f)
#pragma unroll
          for (int n = 0; n < 4; ++n)
            v[f][n] = transform_word(a[f][kStart[point]][n], a[f][kEnd[point]][n], point == 1);
      }
      const auto* weights =
          p.w + ((((dx * kPoints + point) * kInner + step) * kInner) + channel / 16) * 32 + lane;
#pragma unroll
      for (int tile = 0; tile < kGroup / 16; ++tile) {
        const uint4 w = __ldg(weights + tile * 32);
#pragma unroll
        for (int f = 0; f < 2; ++f) {
          acc[f][point][2 * tile].mma(v[f], w.x, w.y);
          acc[f][point][2 * tile + 1].mma(v[f], w.z, w.w);
        }
      }
    }
  };
  if constexpr (Flat) {
#pragma unroll 3
    for (int stage = 0; stage < 3 * kInner; ++stage) accumulate(stage / kInner, stage % kInner);
  } else {
#pragma unroll 1
    for (int dx = 0; dx < 3; ++dx) {
#pragma unroll 1
      for (int step = 0; step < kInner; ++step) accumulate(dx, step);
    }
  }
  finish_tile<C, Gate, Packed, Cat, DirectRelu>(s, p, cat, x0, y0, tid, warp, lane, acc, local_y, channel);
}

template <int C, bool Gate, bool Flat = false, bool L1Input = false, bool DirectRelu = false>
__global__ void __launch_bounds__(kWorkers<C>, 3) convolution_reverse(Params p) {
  convolution_reverse_tile<C, Gate, Flat, false, L1Input, DirectRelu>(p, {});
}
}
