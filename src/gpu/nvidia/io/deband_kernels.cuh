// The debanding draw (deband_kernels.cu), shared with the ingestion that debands at the same size
// (slice_kernels.cu): same cross points, same rule, hence the same result.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

#include "gpu/nvidia/io/deband_kernels.h"

namespace kirari::gpu::cuda {

// Uniform noise in [0, 1) drawn from an integer hash (PCG) of the pixel: fixed from one frame to the next, so
// that a still flat area does not flicker.
__device__ __forceinline__ float deband_uniform(std::uint32_t x, std::uint32_t y, std::uint32_t salt) {
  std::uint32_t v = x * 0x9E3779B1U ^ y * 0x85EBCA77U ^ salt * 0xC2B2AE3DU;
  v = v * 747796405U + 2891336453U;
  v = ((v >> ((v >> 28U) + 4U)) ^ v) * 277803737U;
  v = (v >> 22U) ^ v;
  return static_cast<float>(v >> 8U) * (1.0F / 16777216.0F);
}

// The offset (dx, dy) of pixel (x, y): the four points are (±dx, ±dy) and (∓dy, ±dx).
__device__ __forceinline__ int2 deband_offset(int x, int y) {
  const auto ux = static_cast<std::uint32_t>(x);
  const auto uy = static_cast<std::uint32_t>(y);
  const float distance = kDebandRadius * deband_uniform(ux, uy, 1U);
  float s = 0.0F;
  float c = 1.0F;
  sincosf(6.2831853F * deband_uniform(ux, uy, 2U), &s, &c);
  return make_int2(__float2int_rn(distance * c), __float2int_rn(distance * s));
}

// The rule: the mean of the four points, unless it strays from the value by more than the threshold.
__device__ __forceinline__ float deband_rule(float value, float a, float b, float d, float e) {
  const float average = 0.25F * (a + b + d + e);
  return fabsf(average - value) > kDebandThreshold ? value : average;
}

}  // namespace kirari::gpu::cuda
