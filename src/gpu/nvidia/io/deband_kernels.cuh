// The debanding draw (deband_kernels.cu), shared with the ingestion that debands at the same size
// (slice_kernels.cu): same cross points, same rule, hence the same result.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

#include "gpu/nvidia/io/deband_kernels.h"
#include "gpu/nvidia/io/pixel_kernels.cuh"

namespace kirari::gpu::cuda {

// The offset (dx, dy) of pixel (x, y): the four points are (±dx, ±dy) and (∓dy, ±dx). Its draw comes from an
// integer hash (PCG, ring_uniform) of the pixel: fixed from one frame to the next, so that a still flat area
// does not flicker.
__device__ __forceinline__ int2 deband_offset(int x, int y) {
  const auto ux = static_cast<std::uint32_t>(x);
  const auto uy = static_cast<std::uint32_t>(y);
  const float distance = kDebandRadius * ring_uniform(ux, uy, 1U);
  float s = 0.0F;
  float c = 1.0F;
  sincosf(6.2831853F * ring_uniform(ux, uy, 2U), &s, &c);
  return make_int2(__float2int_rn(distance * c), __float2int_rn(distance * s));
}

// The rule: the mean of the four points, unless it strays from the value by more than the threshold.
__device__ __forceinline__ float deband_rule(float value, float a, float b, float d, float e) {
  const float average = 0.25F * (a + b + d + e);
  return fabsf(average - value) > kDebandThreshold ? value : average;
}

}  // namespace kirari::gpu::cuda
