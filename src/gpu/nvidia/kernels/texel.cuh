// What the texture units return at a position, bilinear, borders repeated: halves, four channels in two
// words. A Blackwell card has no fetch in halves: the values stay floats until they are packed, once they are
// there.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include "gpu/nvidia/kernels/conv/resident.cuh"

namespace kirari::gpu::cuda {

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
