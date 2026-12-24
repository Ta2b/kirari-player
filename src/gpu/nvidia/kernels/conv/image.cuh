// The first layer of a network that reads an image: a 3×3 of stride 2, three planes to Cout channels, in f16
// (docs/cuda-kernels.md). The 27 values an output pixel reads are the columns of the products: two steps of
// 16 inputs, against nine for a kernel that takes the image as sixteen channels. The memory then takes longer
// than the products: the output is written 16 bytes at a time.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <vector>

#include "gpu/nvidia/kernels/conv/bands.h"
#include "gpu/nvidia/kernels/conv/resident.cuh"

namespace kirari::gpu::cuda::image {

using resident::as_half2;
using resident::as_word;
using resident::Ring;
using resident::Stride;
using resident::within;

// --- Geometry ---

inline constexpr int kWarps = 8, kThreads = kWarps * 32;
inline constexpr int kPlanes = 3, kRows = 3 * kPlanes;  // the rows a pixel reads, of the three planes
// A warp does sixteen pixels of a row: the seventeen words of each row it reads, from column 2x − 2 on.
inline constexpr int kPixels = 16, kWords = kPixels + 1, kLoads = (kRows * kWords + 31) / 32;
inline constexpr int kIn = 2;                     // k steps: 27 values, five zeros
inline constexpr int kArea = kPixels * kIn * 32;  // of a warp, bytes
inline constexpr int kShared = kWarps * kArea;

// The columns of the products: row by row, what the pixel reads at 2x and 2x + 1, one word of the image; then
// what it reads at 2x − 1.
__host__ __device__ constexpr int column(int row, int tap) {
  return tap == 0 ? 2 * kRows + row : 2 * row + tap - 1;
}
// Where a warp keeps the 16-byte piece c of a pixel: the eight rows an ldmatrix reads on distinct banks.
__host__ __device__ constexpr int at(int pixel, int c) {
  return (pixel >> 1) * 128 + ((pixel & 1) * 4 + ((c + (pixel >> 1)) & 3)) * 16;
}
// The outputs in the order of the columns of the products: the four pairs of a lane, in four n8 tiles, follow
// each other.
__host__ __device__ constexpr int channel(int place) {
  return place / 32 * 32 + place % 8 / 2 * 8 + place % 32 / 8 * 2 + place % 2;
}

struct Params {
  const char* in = nullptr;  // three planes of ih × iw halves
  char* out = nullptr;
  Ring out_ring;
  Stride out_at;
  const uint2* w = nullptr;  // pack
  const float* bias = nullptr;
  int ih = 0, iw = 0, ow = 0;  // zeros around the image
  int y0 = 0, y1 = 0;          // the rows of the output to write
  float in_slope = 1.F, out_slope = 1.F;
};

// --- Kernel ---

struct Cell {
  int x, y;
};

template <int Cout, bool In, bool Out>
struct Worker {
  static constexpr int kTiles = Cout / 8;  // n8
  static_assert(Cout % 32 == 0);
  const Params& p;
  const std::uint32_t base;  // of the warp
  const int lane;

  // The words of the rows a lane reads: they come while the pixels before them are multiplied.
  __device__ __forceinline__ void load(std::uint32_t (&words)[kLoads], Cell c) const {
    const long plane = static_cast<long>(p.ih) * p.iw * 2;
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int rank = i * 32 + lane, row = rank / kWords, x = 2 * (c.x + rank % kWords - 1),
                y = 2 * c.y - 1 + row % 3;
      const bool ok = row < kRows && within(x, p.iw) && within(y, p.ih);
      words[i] = ok ? *reinterpret_cast<const std::uint32_t*>(p.in + row / 3 * plane +
                                                              (static_cast<long>(y) * p.iw + x) * 2)
                    : 0U;
    }
  }
  // Each word goes to the pixel it is the centre of, and its second half to the next one.
  __device__ __forceinline__ void spread(const std::uint32_t (&words)[kLoads]) const {
    const __half2 slope = __float2half2_rn(p.in_slope);
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int rank = i * 32 + lane, row = rank / kWords, n = rank % kWords;
      if (row >= kRows) break;
      const std::uint32_t word = In ? as_word(resident::rectified(as_half2(words[i]), slope)) : words[i];
      if (n > 0) {
        const int c = column(row, 1);
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(base + at(n - 1, c / 8) + c % 8 * 2), "r"(word)
                     : "memory");
      }
      if (n < kPixels) {
        const int c = column(row, 0);
        asm volatile("st.shared.u16 [%0], %1;" ::"r"(base + at(n, c / 8) + c % 8 * 2),
                     "h"(static_cast<std::uint16_t>(word >> 16))
                     : "memory");
      }
    }
  }
  __device__ __forceinline__ void store(const std::uint32_t (&sum)[kTiles][2],
                                        const std::uint32_t (&b)[kTiles], Cell c) const {
    const __half2 slope = __float2half2_rn(p.out_slope);
    char* const row =
        p.out + static_cast<unsigned long>(p.out_ring.at(c.y)) * static_cast<unsigned>(p.out_at.row);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int x = c.x + (lane >> 2) + 8 * h;
      if (x >= p.ow) continue;
#pragma unroll
      for (int nt = 0; nt < kTiles; nt += 4) {
        const auto value = [&](int i) {
          const __half2 v = __hadd2(as_half2(sum[nt + i][h]), as_half2(b[nt + i]));
          return as_word(Out ? resident::rectified(v, slope) : v);
        };
        *reinterpret_cast<uint4*>(
            row + static_cast<unsigned>(x * p.out_at.pixel + (nt + (lane & 3)) * p.out_at.piece)) =
            make_uint4(value(0), value(1), value(2), value(3));
      }
    }
  }
  __device__ __forceinline__ void run(int first, int count, int warp) const {
    const int across = (p.ow + kPixels - 1) / kPixels;
    const auto cell = [&](int i) {
      return Cell{(first + i) % across * kPixels, p.y0 + (first + i) / across};
    };
#pragma unroll
    for (int i = 0; i < 2; ++i)
      ptx::sts128(base + static_cast<std::uint32_t>((i * 32 + lane) * 16), make_uint4(0, 0, 0, 0));
    std::uint32_t w[kIn][kTiles][2], b[kTiles];
#pragma unroll
    for (int nt = 0; nt < kTiles; ++nt) {
#pragma unroll
      for (int k = 0; k < kIn; ++k) {
        const uint2 v = __ldg(p.w + (nt * kIn + k) * 32 + lane);
        w[k][nt][0] = v.x;
        w[k][nt][1] = v.y;
      }
      const float* const from = p.bias + channel(nt * 8 + 2 * (lane & 3));
      b[nt] = as_word(__floats2half2_rn(__ldg(from), __ldg(from + 1)));
    }
    std::uint32_t next[kLoads];
    if (warp < count) load(next, cell(warp));
#pragma unroll 1
    for (int i = warp; i < count; i += kWarps) {
      spread(next);
      if (i + kWarps < count) load(next, cell(i + kWarps));
      __syncwarp();
      std::uint32_t sum[kTiles][2];
#pragma unroll
      for (auto& s : sum) s[0] = s[1] = 0U;
#pragma unroll
      for (int k = 0; k < kIn; ++k) {
        std::uint32_t a[4];
        ptx::ldmatrix4(a, base + static_cast<std::uint32_t>(at(lane & 15, 2 * k + (lane >> 4))));
#pragma unroll
        for (int nt = 0; nt < kTiles; ++nt) ptx::mma_f16(sum[nt], a, w[k][nt][0], w[k][nt][1]);
      }
      __syncwarp();
      store(sum, b, cell(i));
    }
  }
};

template <int Cout, bool In, bool Out>
__global__ void __launch_bounds__(kThreads, 2) convolution(Params p) {
  extern __shared__ __align__(128) unsigned char raw[];
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const resident::Share mine = resident::share((p.ow + kPixels - 1) / kPixels * (p.y1 - p.y0));
  const Worker<Cout, In, Out> worker{p, ptx::smem_u32(raw + warp * kArea),
                                     static_cast<int>(threadIdx.x & 31)};
  worker.run(static_cast<int>(mine.first), static_cast<int>(mine.count), warp);
}

using Kernel = void (*)(Params);
template <int Cout>
Kernel kernel(bool in, bool out) {
  if (in) return out ? convolution<Cout, true, true> : convolution<Cout, true, false>;
  return out ? convolution<Cout, false, true> : convolution<Cout, false, false>;
}

// The weights weight(output, tap, plane), tap = 3 · row + column.
template <int Cout, class Weight>
inline std::vector<std::uint32_t> pack(const Weight& weight) {
  std::vector<std::uint32_t> out(static_cast<std::size_t>(Cout) / 8 * kIn * 32 * 2, 0U);
  std::vector<std::uint16_t> lines(static_cast<std::size_t>(Cout) * kIn * 16, 0);  // [place][column]
  for (int place = 0; place < Cout; ++place)
    for (int plane = 0; plane < kPlanes; ++plane)
      for (int tap = 0; tap < 9; ++tap)
        lines[static_cast<std::size_t>(place * kIn * 16 + column(plane * 3 + tap / 3, tap % 3))] =
            weight(channel(place), tap, plane);
  for (int nt = 0; nt < Cout / 8; ++nt)
    for (int k = 0; k < kIn; ++k)
      for (int lane = 0; lane < 32; ++lane)
        for (int i = 0; i < 2; ++i) {
          const auto from =
              static_cast<std::size_t>((nt * 8 + (lane >> 2)) * kIn * 16 + 16 * k + 2 * (lane & 3) + 8 * i);
          out[static_cast<std::size_t>(((nt * kIn + k) * 32 + lane) * 2 + i)] =
              static_cast<std::uint32_t>(lines[from]) | static_cast<std::uint32_t>(lines[from + 1]) << 16U;
        }
  return out;
}

}  // namespace kirari::gpu::cuda::image
