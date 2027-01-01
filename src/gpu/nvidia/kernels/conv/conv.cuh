// The products of the native convolutions (first written for the native RIFE, docs/cuda-kernels.md): FP16
// mma.sync over a tile of the input in shared memory, by slices of Kc channels. Sums (Acc) in f16 (the full
// Tensor Core rate of GeForce cards), in f32 (half the rate on GeForce), or mixed: each tap summed in f16,
// the taps between them in f32. sm_80 and later: mma m16n8k16; sm_75 (Turing): two m16n8k8, same fragments.
//
// A block of 4 warps computes Rows rows per warp over 32 columns, stage() leaves them in shared memory, bias
// added, in FP16. At stride 2, the input tile is stored even columns then odd ones: the 16 rows of an A
// fragment stay neighbouring pixels in shared memory, without bank conflicts.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include "gpu/nvidia/kernels/ptx.cuh"

namespace kirari::gpu::cuda::conv_native {

// The output tile of a block: kTW columns by kWarps · Rows rows.
inline constexpr int kWarps = 4;
inline constexpr int kThreads = kWarps * 32;
inline constexpr int kTW = 32;

// Height and width of the input tile (halo included).
template <int KH, int S, int Rows>
struct Geometry {
  static constexpr int kTH = kWarps * Rows;
  static constexpr int kIR = (kTH - 1) * S + KH;
  static constexpr int kIC = (kTW - 1) * S + KH;
  static constexpr int kEven = (kIC + 1) / 2;  // stride 2: even columns, then odd ones from here
};

// The column in shared memory of column c of the input tile.
template <int S, int IC>
__device__ __forceinline__ int smem_col(int c) {
  if constexpr (S == 1) {
    return c;
  } else {
    return (c & 1) != 0 ? (IC + 1) / 2 + (c >> 1) : c >> 1;
  }
}

using ptx::cp_async16;
using ptx::cp_async_wait_all;
using ptx::ldmatrix4;
using ptx::mma_f16;
using ptx::mma_f32;
using ptx::smem_u32;
using ptx::to_half2;
using ptx::unpack_half2;

// A layer's sums: f16, mixed (f16 within a tap, f32 from one tap to the next), f32.
enum class Acc : int { kF16, kMixed, kF32 };

// Accumulator of an m16n8 tile: 2 words (4 halves) in f16, 4 floats in f32, both in mixed. promote() finishes
// a tap (nothing outside mixed); pair(h): h = 0, row g, columns 2t and 2t + 1; h = 1, row g + 8.
template <Acc A>
struct Frag;
template <>
struct Frag<Acc::kF16> {
  std::uint32_t r[2];
  __device__ __forceinline__ void clear() { r[0] = r[1] = 0U; }
  __device__ __forceinline__ void mma(const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    mma_f16(r, a, b0, b1);
  }
  __device__ __forceinline__ void mma(const std::uint32_t (&a)[2], std::uint32_t b) { mma_f16(r, a, b); }
  __device__ __forceinline__ void promote() {}
  __device__ __forceinline__ float2 pair(int h) const { return unpack_half2(r[h]); }
};
// Mixed: the tap accumulates in f16 in part (Kc products at most, at the full rate), then is added in f32 to
// r. The f16 rounding only applies to the sum of one tap, not to the 9 · cin products of the layer.
template <>
struct Frag<Acc::kMixed> {
  float r[4];
  std::uint32_t part[2];
  __device__ __forceinline__ void clear() {
    r[0] = r[1] = r[2] = r[3] = 0.F;
    part[0] = part[1] = 0U;
  }
  __device__ __forceinline__ void mma(const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    mma_f16(part, a, b0, b1);
  }
  __device__ __forceinline__ void mma(const std::uint32_t (&a)[2], std::uint32_t b) { mma_f16(part, a, b); }
  __device__ __forceinline__ void promote() {
    const float2 lo = unpack_half2(part[0]), hi = unpack_half2(part[1]);
    r[0] += lo.x, r[1] += lo.y, r[2] += hi.x, r[3] += hi.y;
    part[0] = part[1] = 0U;
  }
  __device__ __forceinline__ float2 pair(int h) const { return make_float2(r[2 * h], r[2 * h + 1]); }
};
template <>
struct Frag<Acc::kF32> {
  float r[4];
  __device__ __forceinline__ void clear() { r[0] = r[1] = r[2] = r[3] = 0.F; }
  __device__ __forceinline__ void mma(const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    mma_f32(r, a, b0, b1);
  }
  __device__ __forceinline__ void mma(const std::uint32_t (&a)[2], std::uint32_t b) { mma_f32(r, a, b); }
  __device__ __forceinline__ void promote() {}
  __device__ __forceinline__ float2 pair(int h) const { return make_float2(r[2 * h], r[2 * h + 1]); }
};

// The sums of the taps of a slice: (Kc / 16) k steps per tap, starting from slice q of the packed weights.
// The B fragments of the next step load during the mma of the current step. In mixed sums, each tap ends with
// its carry into f32. acc[f][nt]: fragment f (row f / 2 of the warp, columns 16·(f % 2) to
// + 15), n8 tile nt.
template <int Kc, int CT, int KH, int S, int Rows, Acc A>
__device__ __forceinline__ void accumulate(Frag<A> (&acc)[Rows * 2][CT / 8], const __half* s, const uint4* w,
                                           int q, int kcs, int warp, int lane) {
  using G = Geometry<KH, S, Rows>;
  constexpr int kLds = Kc + 8, kSub = Kc / 16, kNP = CT / 16, kMF = Rows * 2;
  // ldmatrix.x4: lane l gives row l % 16 of the fragment (the output column), half-K l / 16. At stride 2,
  // these 16 columns are neighbours in the even or odd half of the tile.
  const std::uint32_t base =
      smem_u32(s) + static_cast<std::uint32_t>(((lane & 15) * kLds + (lane >> 4) * 8) * 2);
  const uint4* wl = w + lane;
  const auto fetch = [&](uint4(&b)[kNP], int tap, int sub) {
    const long ks = static_cast<long>(tap) * kcs + q * kSub + sub;
#pragma unroll
    for (int np = 0; np < kNP; ++np) b[np] = __ldg(wl + (ks * kNP + np) * 32);
  };
  // Step sub of tap (dy, col0): the A fragments from the tile, then the mma on the b fragments.
  const auto step = [&](const uint4(&b)[kNP], int dy, int col0, int sub) {
    std::uint32_t a[kMF][4];
#pragma unroll
    for (int f = 0; f < kMF; ++f) {
      const int row = (warp * Rows + (f >> 1)) * S + dy;
      const int col = 16 * (f & 1) + col0;
      ldmatrix4(a[f], base + static_cast<std::uint32_t>(((row * G::kIC + col) * kLds + sub * 16) * 2));
    }
#pragma unroll
    for (int f = 0; f < kMF; ++f)
#pragma unroll
      for (int np = 0; np < kNP; ++np) {
        acc[f][2 * np].mma(a[f], b[np].x, b[np].y);
        acc[f][2 * np + 1].mma(a[f], b[np].z, b[np].w);
      }
  };
  const auto promote = [&] {
#pragma unroll
    for (int f = 0; f < kMF; ++f)
#pragma unroll
      for (int nt = 0; nt < CT / 8; ++nt) acc[f][nt].promote();
  };
  uint4 b[kNP];
  fetch(b, 0, 0);
#pragma unroll 1
  for (int tap = 0; tap < KH * KH; ++tap) {
    const int dy = tap / KH, dx = tap - dy * KH;
    const int col0 = S == 1 ? dx : ((dx & 1) != 0 ? G::kEven : 0) + (dx >> 1);
#pragma unroll
    for (int sub = 0; sub < kSub; ++sub) {
      uint4 next[kNP];
      const bool more_sub = (sub + 1 < kSub);
      const bool more_tap = !more_sub && (tap + 1 < KH * KH);
      if (more_sub)
        fetch(next, tap, sub + 1);
      else if (more_tap)
        fetch(next, tap + 1, 0);
      step(b, dy, col0, sub);
      if (more_sub || more_tap) {
#pragma unroll
        for (int np = 0; np < kNP; ++np) b[np] = next[np];
      }
    }
    promote();
  }
}

// Bias from acc to o (stride CT + 8), FP16 rounding.
template <int CT, int Rows, Acc A>
__device__ __forceinline__ void stage(const Frag<A> (&acc)[Rows * 2][CT / 8], __half* o, const float* bias,
                                      int warp, int lane) {
  constexpr int kLdo = CT + 8;
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int f = 0; f < Rows * 2; ++f) {
    const int q0 = (warp * Rows + (f >> 1)) * kTW + 16 * (f & 1) + g;
#pragma unroll
    for (int nt = 0; nt < CT / 8; ++nt) {
      const int ch = nt * 8 + 2 * t;
      const float2 b = __ldg(reinterpret_cast<const float2*>(bias + ch));
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float2 v = acc[f][nt].pair(h);
        *reinterpret_cast<__half2*>(o + (q0 + 8 * h) * kLdo + ch) = to_half2(v.x + b.x, v.y + b.y);
      }
    }
  }
}

}  // namespace kirari::gpu::cuda::conv_native
