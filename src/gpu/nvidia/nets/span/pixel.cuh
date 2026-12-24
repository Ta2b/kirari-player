// to_pixel, the last layer of the native SPAN, by the resident Winograd (kernels/conv/winograd.cuh;
// docs/cuda-kernels.md): the form for the cards that sum in f32 at half the rate. A third of the products of
// the direct 3×3, in f16, on values around a middle (nets/span/centred.h). The sums go back to pixels in f32:
// in f16, the last additions of the transform would round the picture itself, and lose 10 dB.
//
// A lane has the three colours of two neighbours, for four rows of the picture: they go from its registers
// to the ring, 16 bytes at a time.

#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <vector>

#include "gpu/nvidia/io/pixel_kernels.cuh"
#include "gpu/nvidia/io/ring_surface.h"
#include "gpu/nvidia/kernels/conv/winograd.cuh"
#include "gpu/nvidia/nets/span/native.cuh"

namespace kirari::gpu::cuda::span_native::pixel {

using winograd::kCellH;
using winograd::kPx;
using winograd::kPy;
using winograd::kThreads;

template <int C>
using Shape = winograd::Shape<C, 3, kPixel>;

struct Params : winograd::Params {  // in: NHWC, C halves per pixel, the whole image
  const char* outside = nullptr;    // the pixel around it, C halves (centred.h)
  __half* out = nullptr;            // NCHW, 3 × 4fh × 4fw, or null
  RingSurface surface{};            // object 0: none
  int surf_w = 0, surf_h = 0;
};

// The output that place i of a line stands for. Those of a pixel, 16 · plane + 4 · row + column, make 4 × 4
// pixels of the picture; one of their rows takes 24 bytes of the line: red and green of its left half, blue
// of both halves, red and green of its right half.
__host__ __device__ constexpr int output(int i) {
  const int row = i / 12, j = i % 12, half = j / 6;
  const int k = j < 4 ? j : j < 8 ? 4 + j % 2 : j - 8;  // of the six of a half: two of each plane
  return 16 * (k / 2) + 4 * row + 2 * half + k % 2;
}

template <int C>
struct Block : winograd::Worker<C, Block<C>, Params, 3, kPixel> {
  using Base = winograd::Worker<C, Block<C>, Params, 3, kPixel>;
  using S = Shape<C>;
  using Base::base;
  using Base::p;
  using Base::raw;
  using Base::self;
  using Base::tid;
  static constexpr bool kFree = true, kCloses = false;
  static constexpr int kSums = 2;

  __device__ __forceinline__ Block(const Params& params, unsigned char* shared, int thread)
      : Base(params, shared, thread) {}

  // --- Inputs ---
  __device__ __forceinline__ const char* source(int x, int y, int piece) const {
    const auto row = static_cast<unsigned long>(static_cast<unsigned>(y) * static_cast<unsigned>(p.fw));
    return p.in + (row + static_cast<unsigned>(x)) * S::kLine + 16 * piece;
  }
  __device__ __forceinline__ static winograd::Four entered(winograd::Four v) { return v; }
  __device__ __forceinline__ const char* outside() const { return p.outside + 16 * (self().lane & 7); }
  // In f32, like what they are added to.
  __device__ __forceinline__ float ask_constants() const { return tid < kPixel ? __ldg(p.bias + tid) : 0.F; }
  __device__ __forceinline__ void put_constants(float read) const {
    if (tid < kPixel) *reinterpret_cast<float*>(raw + S::kBias + 4 * tid) = read;
  }

  // --- Outputs ---
  __device__ __forceinline__ void leave(std::uint32_t m, int2 at) const {
    const winograd::Self me = self();
    // Of the picture, two columns of a pixel and a row; of the cells of the warp, a column of pixels.
    const int half = me.lane & 1, low = me.lane >> 1 & 3, column = me.lane >> 3 & 1, second = me.lane >> 4;
    const int four = 24 * low + 16 * half, two = 24 * low + 8 + 4 * half;  // red and green, blue: output
    const int cell = 2 * me.warp + second;
    const std::uint32_t at_four = m + static_cast<std::uint32_t>(S::out(cell, four / 32) + four % 32);
    const std::uint32_t at_two = m + static_cast<std::uint32_t>(S::out(cell, two / 32) + two % 32);
    // The columns first: the left pixel is the sum at 0, 1 and −1, the right one that at 1, less those at −1
    // and at infinity.
    const float sign = column == 0 ? 1.F : -1.F;
    const auto end = static_cast<std::uint32_t>(column * (kPx - 1) * S::kPlane);
    float r[kPy][6];
#pragma unroll
    for (int k = 0; k < kPy; ++k) {
      const auto row = static_cast<std::uint32_t>(k * kPx * S::kPlane);
      const std::uint32_t point[3]{row + S::kPlane, row + 2 * S::kPlane, row + end};
      std::uint32_t v[3][3];
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const uint2 colours = winograd::lds64_words(at_four + point[j]);
        v[j][0] = colours.x;
        v[j][1] = colours.y;
        v[j][2] = lds32(at_two + point[j]);
      }
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        const float2 a = unpack_half2(v[0][c]), b = unpack_half2(v[1][c]), d = unpack_half2(v[2][c]);
        r[k][2 * c] = fmaf(sign, b.x + d.x, a.x);
        r[k][2 * c + 1] = fmaf(sign, b.y + d.y, a.y);
      }
    }
    // Then the rows, as in Worker::turn_back.
    const std::uint32_t biases = base + S::kBias;
    const uint2 red = winograd::lds64_words(biases + static_cast<std::uint32_t>(2 * four));
    const uint2 green = winograd::lds64_words(biases + static_cast<std::uint32_t>(2 * four + 8));
    const uint2 blue = winograd::lds64_words(biases + static_cast<std::uint32_t>(2 * two));
    const std::uint32_t bias[6]{red.x, red.y, green.x, green.y, blue.x, blue.y};
    float o[kCellH][6];
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      using namespace winograd;
      const float s1 = r[1][i] + r[2][i], d1 = r[1][i] - r[2][i];
      const float s2 = r[3][i] + r[4][i], d2 = r[3][i] - r[4][i], b = __uint_as_float(bias[i]);
      o[0][i] = r[0][i] + s1 + s2 + b;
      o[1][i] = fmaf(kB, d2, fmaf(kA, d1, b));
      o[2][i] = fmaf(kB2, s2, fmaf(kA2, s1, b));
      o[3][i] = fmaf(kB * kB2, d2, fmaf(kA * kA2, d1, r[5][i] + b));
    }
    const int x = at.x + 4 * me.warp + 2 * second + column;
    if (x >= p.fw) return;
#pragma unroll
    for (int k = 0; k < kCellH; ++k)
      if (at.y + k < p.fh) store(o[k], 4 * x + 2 * half, 4 * (at.y + k) + low);
  }
  // Two neighbours of the row y of the picture.
  __device__ __forceinline__ void store(const float (&v)[6], int x, int y) const {
    const __half2 r = to_half2(v[0], v[1]), g = to_half2(v[2], v[3]), b = to_half2(v[4], v[5]);
    if (p.out != nullptr) {
      const long plane = 16L * p.fh * p.fw;
      __half* const to = p.out + 4L * y * p.fw + x;
      *reinterpret_cast<__half2*>(to) = r;
      *reinterpret_cast<__half2*>(to + plane) = g;
      *reinterpret_cast<__half2*>(to + 2 * plane) = b;
    }
    if (p.surface.object == 0 || y >= p.surf_h) return;
    if (x + 1 < p.surf_w)
      store_ring_two(p.surface, x, y, r, g, b);
    else if (x < p.surf_w)
      store_ring(p.surface, x, y, __low2half(r), __low2half(g), __low2half(b));
  }
  __device__ __forceinline__ static std::uint32_t lds32(std::uint32_t at) {
    std::uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(at));
    return v;
  }
};

template <int C>
__global__ void __launch_bounds__(kThreads, 1) convolution(Params p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800  // sm_75 has neither cp.async nor the shared memory
  extern __shared__ __align__(128) unsigned char raw[];
  Block<C> block(p, raw, static_cast<int>(threadIdx.x));
  winograd::run<1113, 3334>(block);  // the plan of the blocks' plain 3×3 (nets/span/resident.cuh)
#endif
}

// --- Weights ---

// The weights [output][tap][input] and the biases, the outputs in their places.
template <int C>
inline std::vector<std::uint32_t> pack(const std::uint16_t* w) {
  return winograd::pack<C, 3, kPixel>(
      [w](int o, int tap, int c) { return static_cast<std::uint32_t>(w[(o * 9 + tap) * C + c]); }, output);
}
inline std::vector<float> pack_bias(const float* bias) {
  std::vector<float> to(kPixel);
  for (int i = 0; i < kPixel; ++i) to[i] = bias[output(i)];
  return to;
}

}  // namespace kirari::gpu::cuda::span_native::pixel
