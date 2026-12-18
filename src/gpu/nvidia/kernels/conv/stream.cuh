#pragma once
// The streamed shape of the native convolutions (Config::bands, nets/rife/plan.h): 3 × 3 at stride 1 whose
// whole input fits in one slice of Kc channels, NHWC output (residual and activation). A block goes down a
// column of bands, the input in a ring of rows (schedule: kernels/conv/stream.h); the next band loads by
// cp.async during the mma of the current one, and the two border rows are not read again.
//
// The sums are those of conv_kernel<Kc, CT, 3, 1, Rows, …> (kernels/conv/conv.cuh) with a single slice, in
// the same order (tap, then steps of 16 channels, weights of the next step loaded during the mma of the
// current one), with the same PReLU at read time, the same bias rounded to FP16 and the same end (finish8):
// the output is that shape's, to the bit. Only the addresses in shared memory (the ring's rows) and the
// timing of the loads change. On sm_75, cp_async16 reads then writes shared memory, and the ring leaves room
// for only one block per multiprocessor there (64 KB): the shape stays correct there, without overlap or a
// second block, and the bench judges it as elsewhere.
#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/kernels/conv/stream.h"
#include "gpu/nvidia/kernels/ptx.cuh"

namespace kirari::gpu::cuda::conv_stream {

namespace cn = conv_native;

static_assert(kWarps == cn::kWarps && kTW == cn::kTW && kCols == cn::Geometry<3, 1, 1>::kIC,
              "le calendrier suit la géométrie des noyaux de conv.cuh");

using ptx::cp_async_commit;
using ptx::cp_async_wait;

// The address (in elements) of pixel col of row row of the window of band band, at stride ld.
template <int TH, int Ld>
__device__ __forceinline__ int ring_at(int band, int row, int col) {
  return (window_slot(band, row, TH) * kCols + col) * Ld;
}

// Rows [first, first + count) of the window of band band, from the NHWC input (zeros outside the image); row
// 0 of band 0 is input row y_top - 1, x0 the column of pixel 0.
template <int Kc, int TH>
__device__ __forceinline__ void load_rows(__half* ring, const cn::Params& p, int band, int first, int count,
                                          int y_top, int x0) {
  constexpr int kChunks = Kc / 8, kLds = Kc + 8, kPer = kCols * kChunks;
  const std::uint32_t base = cn::smem_u32(ring);
  for (int i = static_cast<int>(threadIdx.x); i < count * kPer; i += cn::kThreads) {
    const int r = i / kPer, rest = i - r * kPer;
    const int col = rest / kChunks, c = rest - col * kChunks;
    const int y = y_top + band * TH - 1 + first + r, x = x0 + col;
    const bool ok = y >= 0 && y < p.ih && x >= 0 && x < p.iw;
    const __half* from = ok ? p.in + (static_cast<long>(y) * p.iw + x) * p.in_ld + c * 8 : p.in;
    cn::cp_async16(base + static_cast<std::uint32_t>((ring_at<TH, kLds>(band, first + r, col) + c * 8) * 2),
                   from, ok);
  }
}

// The input's PReLU (prelu_tile) on rows [first, first + count) of the window.
template <int Kc, int TH>
__device__ __forceinline__ void prelu_rows(__half* ring, int band, int first, int count, float a) {
  constexpr int kChunks = Kc / 8, kLds = Kc + 8, kPer = kCols * kChunks;
  for (int i = static_cast<int>(threadIdx.x); i < count * kPer; i += cn::kThreads) {
    const int r = i / kPer, rest = i - r * kPer;
    const int col = rest / kChunks, c = rest - col * kChunks;
    auto* v = reinterpret_cast<__half2*>(ring + ring_at<TH, kLds>(band, first + r, col) + c * 8);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __half22float2(v[j]);
      v[j] = __floats2half2_rn(f.x < 0.F ? f.x * a : f.x, f.y < 0.F ? f.y * a : f.y);
    }
  }
}

// The sums of band band (cn::accumulate without Ahead, one slice, taps 0 to 8): the A fragments of row (warp
// · Rows + f / 2) + dy of the window.
template <int Kc, int CT, int Rows, cn::Acc A>
__device__ __forceinline__ void accumulate(cn::Frag<A> (&acc)[Rows * 2][CT / 8], const __half* ring,
                                           const uint4* w, int band, int warp, int lane) {
  constexpr int kTH = kWarps * Rows, kLds = Kc + 8, kSub = Kc / 16, kNP = CT / 16, kMF = Rows * 2;
  const std::uint32_t base =
      cn::smem_u32(ring) + static_cast<std::uint32_t>(((lane & 15) * kLds + (lane >> 4) * 8) * 2);
  const uint4* wl = w + lane;
  const auto fetch = [&](uint4(&b)[kNP], int tap, int sub) {
    const long ks = static_cast<long>(tap) * kSub + sub;
#pragma unroll
    for (int np = 0; np < kNP; ++np) b[np] = __ldg(wl + (ks * kNP + np) * 32);
  };
  const auto step = [&](const uint4(&b)[kNP], const int (&at)[kMF], int sub) {
    std::uint32_t a[kMF][4];
#pragma unroll
    for (int f = 0; f < kMF; ++f)
      cn::ldmatrix4(a[f], base + static_cast<std::uint32_t>((at[f] + sub * 16) * 2));
#pragma unroll
    for (int f = 0; f < kMF; ++f)
#pragma unroll
      for (int np = 0; np < kNP; ++np) {
        acc[f][2 * np].mma(a[f], b[np].x, b[np].y);
        acc[f][2 * np + 1].mma(a[f], b[np].z, b[np].w);
      }
  };
  uint4 b[kNP];
  fetch(b, 0, 0);
#pragma unroll 1
  for (int tap = 0; tap < 9; ++tap) {
    const int dy = tap / 3, dx = tap - dy * 3;
    int at[kMF];
#pragma unroll
    for (int f = 0; f < kMF; ++f)
      at[f] = ring_at<kTH, kLds>(band, warp * Rows + (f >> 1) + dy, 16 * (f & 1) + dx);
#pragma unroll
    for (int sub = 0; sub < kSub; ++sub) {
      uint4 next[kNP];
#pragma unroll
      for (int np = 0; np < kNP; ++np) next[np] = b[np];
      if (sub + 1 < kSub)
        fetch(next, tap, sub + 1);
      else if (tap + 1 < 9)
        fetch(next, tap + 1, 0);
      step(b, at, sub);
#pragma unroll
      for (int np = 0; np < kNP; ++np) b[np] = next[np];
    }
#pragma unroll
    for (int f = 0; f < kMF; ++f)
#pragma unroll
      for (int nt = 0; nt < CT / 8; ++nt) acc[f][nt].promote();
  }
}

// cn::stage, output row r stored in row r of the window, at stride CT + 8.
template <int Kc, int CT, int Rows, cn::Acc A>
__device__ __forceinline__ void stage(const cn::Frag<A> (&acc)[Rows * 2][CT / 8], __half* ring, int band,
                                      const float* bias, int warp, int lane) {
  constexpr int kTH = kWarps * Rows, kLdo = CT + 8;
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int f = 0; f < Rows * 2; ++f) {
    __half* row = ring + ring_at<kTH, Kc + 8>(band, warp * Rows + (f >> 1), 0);
    const int x0 = 16 * (f & 1) + g;
#pragma unroll
    for (int nt = 0; nt < CT / 8; ++nt) {
      const int ch = nt * 8 + 2 * t;
      const float2 b = __ldg(reinterpret_cast<const float2*>(bias + ch));
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float2 v = acc[f][nt].pair(h);
        *reinterpret_cast<__half2*>(row + (x0 + 8 * h) * kLdo + ch) = cn::to_half2(v.x + b.x, v.y + b.y);
      }
    }
  }
}

// cn::store in NHWC (residual then activation, finish8), from the window's rows.
template <int Kc, int CT, int Rows>
__device__ __forceinline__ void store(const __half* ring, int band, const cn::Params& p, int ty0, int tx0,
                                      int n0) {
  constexpr int kTH = kWarps * Rows, kLdo = CT + 8, kChunks = CT / 8;
  for (int i = static_cast<int>(threadIdx.x); i < kTH * kTW * kChunks; i += cn::kThreads) {
    const int q = i / kChunks, c = i - q * kChunks;
    const int r = q / kTW, col = q - r * kTW;
    const int y = ty0 + r, x = tx0 + col;
    const int n = n0 + c * 8;
    if (y >= p.oh || x >= p.ow || n >= p.out_ch) continue;
    const __half* row = ring + ring_at<kTH, Kc + 8>(band, r, 0);
    const long pixel = static_cast<long>(y) * p.ow + x;
    const uint4 v = cn::finish8(*reinterpret_cast<const uint4*>(row + col * kLdo + c * 8), p, pixel, n);
    *reinterpret_cast<uint4*>(p.out + pixel * p.out_ld + n) = v;
  }
}

// A 3 × 3 stride-1 convolution, p.cin == Kc: blockIdx.x the column of 32 pixels, blockIdx.y the column of
// bands (strip_of over gridDim.y), blockIdx.z the tile of CT outputs. Neither split K nor phases.
template <int Kc, int CT, int Rows, cn::Acc A>
__global__ void __launch_bounds__(cn::kThreads, 2) stream_kernel(cn::Params p) {
  static_assert(Kc % 16 == 0 && CT % 16 == 0, "canaux par 16");
  static_assert(stages_in_slot(Kc, CT), "la sortie d'une ligne tient dans un emplacement de l'anneau");
  constexpr int kTH = kWarps * Rows;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto* ring = reinterpret_cast<__half*>(smem_raw);
  const int tiles = (p.oh + kTH - 1) / kTH;
  const Strip strip = strip_of(tiles, static_cast<int>(gridDim.y), static_cast<int>(blockIdx.y));
  if (strip.count <= 0 || p.cin != Kc) return;  // one column too many; an input of another width
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int y_top = strip.first * kTH, tx0 = static_cast<int>(blockIdx.x) * kTW;
  const int n0 = static_cast<int>(blockIdx.z) * CT;
  const uint4* w = p.w + static_cast<long>(blockIdx.z) * 9 * (Kc / 16) * (CT / 16) * 32;

  load_rows<Kc, kTH>(ring, p, 0, 0, kTH + 2, y_top, tx0 - 1);
  cp_async_commit();
#pragma unroll 1
  for (int band = 0; band < strip.count; ++band) {
    // The band's window has arrived; the previous band's output has left: its rows receive the next band, in
    // flight during the mma.
    cp_async_wait<0>();
    __syncthreads();
    if (band + 1 < strip.count) load_rows<Kc, kTH>(ring, p, band + 1, 2, kTH, y_top, tx0 - 1);
    cp_async_commit();
    if (p.in_slope != 1.F) {
      prelu_rows<Kc, kTH>(ring, band, band == 0 ? 0 : 2, band == 0 ? kTH + 2 : kTH, p.in_slope);
      __syncthreads();
    }
    cn::Frag<A> acc[Rows * 2][CT / 8];
#pragma unroll
    for (int f = 0; f < Rows * 2; ++f)
#pragma unroll
      for (int nt = 0; nt < CT / 8; ++nt) acc[f][nt].clear();
    accumulate<Kc, CT, Rows, A>(acc, ring, w, band, warp, lane);
    __syncthreads();  // the window is no longer read: its first kTH rows receive the output
    stage<Kc, CT, Rows, A>(acc, ring, band, p.bias + n0, warp, lane);
    __syncthreads();
    store<Kc, CT, Rows>(ring, band, p, y_top + band * kTH, tx0, n0);
  }
}

}  // namespace kirari::gpu::cuda::conv_stream
