// The GELU of GMFlow's MLP on halves by pairs: x · (1 + erf(x / √2)) / 2 is max(x, 0) less |x| · Q(|x|), Q
// the tail of the normal law. 2 Q(a) is 2 to the power of a polynomial fitted for the error of the GELU to be
// the smallest: 9e−6 at most, before the result is rounded to halves.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/ptx.cuh"

namespace kirari::gpu::cuda::gmflow_mlp {

__device__ __forceinline__ std::uint32_t gelu_half2(std::uint32_t bits) {
  const __half2 x = *reinterpret_cast<const __half2*>(&bits);
  // Beyond 7 there is nothing to take off, and the polynomial would grow again.
  const auto tail = [](float v) {
    float power = fmaf(4.160934e-3F, v, -4.5732595e-2F);
    power = fmaf(power, v, -0.46493378F);
    power = fmaf(power, v, -1.1495658F);
    return v * ptx::exp2_fast(fmaf(power, v, -1.F));
  };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  // Without a largest of two halves, sm_75 would go to floats and back for each of them.
  const float2 v = __half22float2(x);
  const __half2 out = __floats2half2_rn(fmaxf(v.x, 0.F) - tail(fminf(fabsf(v.x), 7.F)),
                                        fmaxf(v.y, 0.F) - tail(fminf(fabsf(v.y), 7.F)));
#else
  const float2 a = __half22float2(__hmin2(__habs2(x), __float2half2_rn(7.F)));
  const __half2 out = __hsub2(__hmax2(x, __float2half2_rn(0.F)), __floats2half2_rn(tail(a.x), tail(a.y)));
#endif
  return *reinterpret_cast<const std::uint32_t*>(&out);
}

}  // namespace kirari::gpu::cuda::gmflow_mlp
