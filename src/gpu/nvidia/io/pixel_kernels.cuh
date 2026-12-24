// Rules shared by the pixel kernels of the CUDA backend: blocks of 256 threads (16 × 16, measurement
// included), at least four resident blocks per SM, that is 64 registers at most per thread; three for the
// heavy kernels (warp, Area: 85 registers, half the threads of an Ada SM). ptxas refuses any register spill
// (--warn-on-spills as an error, CMakeLists.txt). Block reductions by register shuffles, without a tree in
// shared memory.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "gpu/nvidia/io/ring_surface.h"

namespace kirari::gpu::cuda {

inline constexpr int kPixelThreads = 256;
inline constexpr int kPixelBlocksPerSm = 4;
inline constexpr int kHeavyBlocksPerSm = 3;
inline constexpr int kWarpSize = 32;

// Combines value over the whole block (associative op, neutral identity); the result holds in thread 0. Each
// thread of the block must call it, including outside the image (with identity). Reentrant: the final barrier
// keeps warps as long as the leading threads read it, two calls in a row in the same kernel (sum then
// maximum) do not step on each other.
template <typename Op>
__device__ float block_reduce(float value, float identity, Op op) {
  __shared__ float warps[kPixelThreads / kWarpSize];
  const int t = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2)
    value = op(value, __shfl_down_sync(0xFFFFFFFFU, value, offset));
  if (t % kWarpSize == 0) warps[t / kWarpSize] = value;
  __syncthreads();
  const int count = static_cast<int>(blockDim.x * blockDim.y) / kWarpSize;
  value = t < count ? warps[t] : identity;
  if (t < kWarpSize) {
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2)
      value = op(value, __shfl_down_sync(0xFFFFFFFFU, value, offset));
  }
  __syncthreads();
  return value;
}

// Half-sample mirror, then clamp (kernels/spec/resample.h, mirror_index).
__device__ inline int mirror_index(int i, int n) {
  i = i < 0 ? -i - 1 : i;
  i = i >= n ? 2 * n - 1 - i : i;
  return i < 0 ? 0 : (i >= n ? n - 1 : i);
}

// kernels/spec/color.h unorm16: clamp, × 65535, + 0.5, truncation.
__device__ inline unsigned short unorm16(float v) {
  v = v != v ? 0.0F : fminf(fmaxf(v, 0.0F), 1.0F);  // NaN gives 0
  return static_cast<unsigned short>(v * 65535.0F + 0.5F);
}

// kernels/spec/ring_pack.h, with the same roundings (without contraction into FMA): unorm10, ring_hash,
// ring_tpdf, unorm10_dithered.
__device__ inline float clamp_unit(float v) {
  return v != v ? 0.0F : fminf(fmaxf(v, 0.0F), 1.0F);  // NaN gives 0
}
__device__ inline std::uint32_t unorm10(float v) {
  return static_cast<std::uint32_t>(__fadd_rn(__fmul_rn(clamp_unit(v), 1023.0F), 0.5F));
}
__device__ inline std::uint32_t ring_hash(std::uint32_t x, std::uint32_t y, std::uint32_t salt) {
  std::uint32_t v = x * 0x9E3779B1U ^ y * 0x85EBCA77U ^ salt * 0xC2B2AE3DU;
  v = v * 747796405U + 2891336453U;
  v = ((v >> ((v >> 28U) + 4U)) ^ v) * 277803737U;
  return (v >> 22U) ^ v;
}
__device__ inline float ring_uniform(std::uint32_t x, std::uint32_t y, std::uint32_t salt) {
  return __fmul_rn(static_cast<float>(ring_hash(x, y, salt) >> 8U), 1.0F / 16777216.0F);
}
__device__ inline std::uint32_t unorm10_dithered(float v, int x, int y) {
  const auto ux = static_cast<std::uint32_t>(x);
  const auto uy = static_cast<std::uint32_t>(y);
  const float noise = __fadd_rn(__fadd_rn(ring_uniform(ux, uy, 5U), ring_uniform(ux, uy, 6U)), -1.0F);
  const float biased = __fadd_rn(__fadd_rn(__fmul_rn(clamp_unit(v), 1023.0F), 0.5F), noise);
  if (!(biased > 0.0F)) return 0U;
  return biased >= 1023.0F ? 1023U : static_cast<std::uint32_t>(biased);
}

// An RGB pixel into a ring slot, opaque alpha (only store_ring_two and store_ring_four, below, write there
// too). RGBA16: unorm16 of each channel; RGB10A2: r | g << 10 | b << 20 | 3 << 30 (kernels/spec/ring_pack.h),
// dithered if surface.dither.
__device__ inline void store_ring(const RingSurface& surface, int x, int y, float fr, float fg, float fb) {
  if (surface.packing == RingPacking::Rgb10a2) {
    const std::uint32_t pr = surface.dither ? unorm10_dithered(fr, x, y) : unorm10(fr);
    const std::uint32_t pg = surface.dither ? unorm10_dithered(fg, x, y) : unorm10(fg);
    const std::uint32_t pb = surface.dither ? unorm10_dithered(fb, x, y) : unorm10(fb);
    const std::uint32_t pixel = pr | (pg << 10U) | (pb << 20U) | (3U << 30U);
    surf2Dwrite(pixel, surface.object, x * static_cast<int>(sizeof(std::uint32_t)), y);
    return;
  }
  const ushort4 pixel = make_ushort4(unorm16(fr), unorm16(fg), unorm16(fb), 65535);
  surf2Dwrite(pixel, surface.object, x * static_cast<int>(sizeof(ushort4)), y);
}

// The same from the FP16 of a tensor: RGBA16 bit-identical to what write_rgba16 wrote (ref::to_rgba16).
__device__ inline void store_ring(const RingSurface& surface, int x, int y, __half r, __half g, __half b) {
  store_ring(surface, x, y, __half2float(r), __half2float(g), __half2float(b));
}

// unorm16 in the low half of a word, the other half to be thrown away: it comes out of the mantissa of a sum
// rounded down, as an SM converts few floats to integers at a time.
__device__ inline std::uint32_t unorm16_word(float v) {
  return __float_as_uint(__fadd_rd(fmaf(__saturatef(v), 65535.0F, 0.5F), 8388608.0F));
}

// The same for two neighbours of a row, the first one even: 16 bytes at a time in RGBA16.
__device__ inline void store_ring_two(const RingSurface& surface, int x, int y, __half2 r, __half2 g,
                                      __half2 b) {
  if (surface.packing == RingPacking::Rgb10a2) {
    store_ring(surface, x, y, __low2half(r), __low2half(g), __low2half(b));
    store_ring(surface, x + 1, y, __high2half(r), __high2half(g), __high2half(b));
    return;
  }
  const auto red_green = [](__half first, __half second) {
    return __byte_perm(unorm16_word(__half2float(first)), unorm16_word(__half2float(second)), 0x5410);
  };
  const auto blue_one = [](__half first) { return unorm16_word(__half2float(first)) | 0xFFFF0000U; };
  surf2Dwrite(make_uint4(red_green(__low2half(r), __low2half(g)), blue_one(__low2half(b)),
                         red_green(__high2half(r), __high2half(g)), blue_one(__high2half(b))),
              surface.object, x * static_cast<int>(sizeof(ushort4)), y);
}

// The same for four neighbours of a row, the first one at a multiple of four: 16 bytes at a time.
__device__ inline void store_ring_four(const RingSurface& surface, int x, int y, const __half2 (&r)[2],
                                       const __half2 (&g)[2], const __half2 (&b)[2]) {
  const auto at = [](const __half2(&v)[2], int k) {
    return __half2float((k & 1) == 0 ? __low2half(v[k >> 1]) : __high2half(v[k >> 1]));
  };
  if (surface.packing == RingPacking::Rgb10a2) {
    const auto store = [&](auto code) {
      std::uint32_t pixel[4];
#pragma unroll
      for (int k = 0; k < 4; ++k)
        pixel[k] = code(at(r, k), x + k) | (code(at(g, k), x + k) << 10U) | (code(at(b, k), x + k) << 20U) |
                   (3U << 30U);
      surf2Dwrite(make_uint4(pixel[0], pixel[1], pixel[2], pixel[3]), surface.object,
                  x * static_cast<int>(sizeof(std::uint32_t)), y);
    };
    if (surface.dither)
      store([y](float v, int px) { return unorm10_dithered(v, px, y); });
    else
      store([](float v, int) { return unorm10(v); });
    return;
  }
  std::uint32_t two[4][2];  // red and green, blue and one
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    two[k][0] = __byte_perm(unorm16_word(at(r, k)), unorm16_word(at(g, k)), 0x5410);
    two[k][1] = unorm16_word(at(b, k)) | 0xFFFF0000U;
  }
#pragma unroll
  for (int k = 0; k < 4; k += 2)
    surf2Dwrite(make_uint4(two[k][0], two[k][1], two[k + 1][0], two[k + 1][1]), surface.object,
                (x + k) * static_cast<int>(sizeof(ushort4)), y);
}

struct Sum {
  __device__ float operator()(float a, float b) const { return a + b; }
};
struct Max {
  __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

}  // namespace kirari::gpu::cuda
