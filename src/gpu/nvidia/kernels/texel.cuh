// The texels of texel.h in the kernels: how colours are packed, and what the texture units return at a
// position, bilinear: halves, four channels in two words. A Blackwell card has no fetch in halves: the values
// stay floats until they are packed, once they are there.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include "gpu/nvidia/kernels/conv/resident.cuh"

namespace kirari::gpu::cuda {

// Ten bits per colour, red in the low ones; a NaN gives a zero.
__device__ __forceinline__ std::uint32_t ten_bits(float3 v) {
  const auto bits = [](float c) { return static_cast<std::uint32_t>(__saturatef(c) * 1023.F + .5F); };
  return bits(v.x) | bits(v.y) << 10U | bits(v.z) << 20U | 3U << 30U;
}

// The same of two pixels: a sum with 2^23 has the rounded value in its low bits, without the detour of a
// conversion to an integer. Colours between zero and one.
__device__ __forceinline__ uint2 ten_bits_within(float2 r, float2 g, float2 b) {
  const auto bits = [](float r, float g, float b) {
    const auto of = [](float c) { return __float_as_uint(fmaf(c, 1023.F, 8388608.F)); };
    // The bits of 2^23 in the three places, taken away, and those of the alpha.
    constexpr std::uint32_t kRest = (3U << 30U) - 0x4b000000U * (1U + (1U << 10U) + (1U << 20U));
    return of(r) + (of(g) << 10U) + (of(b) << 20U) + kRest;
  };
  return {bits(r.x, g.x, b.x), bits(r.y, g.y, b.y)};
}
// Any colours, a word for the two pixels.
__device__ __forceinline__ uint2 ten_bits_by_two(std::uint32_t r, std::uint32_t g, std::uint32_t b) {
  const auto within = [](std::uint32_t two) {
    std::uint32_t v;
    asm("add.sat.f16x2 %0, %1, %2;" : "=r"(v) : "r"(two), "r"(0U));
    return __half22float2(resident::as_half2(v));
  };
  return ten_bits_within(within(r), within(g), within(b));
}
__device__ __forceinline__ uint2 ten_bits_by_two(float2 r, float2 g, float2 b) {
  const auto within = [](float2 v) { return float2{__saturatef(v.x), __saturatef(v.y)}; };
  return ten_bits_within(within(r), within(g), within(b));
}

struct Texel {
#if __CUDA_ARCH__ >= 1200
  float v[4];
  // The channels 2h and 2h + 1.
  __device__ __forceinline__ std::uint32_t pair(int h) const {
    return resident::as_word(__floats2half2_rn(v[2 * h], v[2 * h + 1]));
  }
#else
  std::uint32_t v[2];
  __device__ __forceinline__ std::uint32_t pair(int h) const { return v[h]; }
#endif
};

// (x, y) in texels, the centre of the first at (½, ½).
__device__ __forceinline__ Texel texel(cudaTextureObject_t texture, float x, float y) {
#if __CUDA_ARCH__ >= 1200
  const float4 f = tex2D<float4>(texture, x, y);
  return {f.x, f.y, f.z, f.w};
#else
  Texel t;
  asm("{ .reg .f16 a, b, c, d;\n tex.2d.v4.f16.f32 {a, b, c, d}, [%2, {%3,%4}];\n mov.b32 %0, {a, b};\n"
      " mov.b32 %1, {c, d}; }"
      : "=r"(t.v[0]), "=r"(t.v[1])
      : "l"(texture), "f"(x), "f"(y));
  return t;
#endif
}

}  // namespace kirari::gpu::cuda
