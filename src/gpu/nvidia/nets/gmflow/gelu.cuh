// The GELU of GMFlow's MLP on halves by pairs: x · (erf(x / √2) + 1) / 2, the products and the sum in f16,
// erf in f32 by the approximation 7.1.25 of Abramowitz and Stegun (error below 3e−5).
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/ptx.cuh"

namespace kirari::gpu::cuda::gmflow_mlp {

__device__ __forceinline__ float erf_fast(float z) {
  const float t = ptx::inverse_fast(fmaf(fabsf(z), 0.470470011F, 1.F));
  const float exp = ptx::exp2_fast((z * z) * (-1.4426950216F));
  const float polynomial = fmaf(t, fmaf(t, -0.7478556037F, 0.09587980062F), -0.3480240107F);
  return copysignf(fmaf(t * polynomial, exp, 1.F), z);
}

__device__ __forceinline__ std::uint32_t gelu_half2(std::uint32_t bits) {
  const __half2 x = *reinterpret_cast<const __half2*>(&bits);
  const auto splat = [](float v) { return __floats2half2_rn(v, v); };
  const float2 z = __half22float2(__hmul2_rn(x, splat(0.70703125F)));
  const __half2 e = __floats2half2_rn(erf_fast(z.x), erf_fast(z.y));
  const __half2 a = __hadd2_rn(splat(1.F), e);
  const __half2 scaled = __hmul2_rn(x, splat(.5F));
  const __half2 product = __hmul2_rn(scaled, a);
  const __half2 clamped = __hmax2(__hmin2(product, splat(65504.F)), splat(-65504.F));
  return *reinterpret_cast<const std::uint32_t*>(&clamped);
}

}  // namespace kirari::gpu::cuda::gmflow_mlp
