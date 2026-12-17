// Packing of a ring pixel: RGBA16 UNORM (color.h, unorm16) or RGB10A2 UNORM,
// r | g << 10 | b << 20 | 3 << 30 (VK_FORMAT_A2B10G10R10_UNORM_PACK32: red in the low bits).
// The 10-bit code follows unorm16's rule: clamp(v, 0, 1) × 1023 + 0.5, truncated; NaN gives 0. Optional TPDF
// dithering: triangular noise in ]−1, 1[ code, fixed per pixel (same hash from one image to the next, a still
// flat area does not flicker), added before truncation. The CUDA kernels (pixel_kernels.cuh, store_ring) are
// its copy, with the same roundings.
#pragma once

#include <cstdint>

#include "kernels/spec/color.h"
#include "kernels/spec/fp_off_begin.h"  // IWYU pragma: keep

namespace kirari::kernels {

inline constexpr float kUnorm10Max = 1023.0F;
inline constexpr std::uint32_t kOpaqueAlpha2 = 3U;

constexpr std::uint32_t unorm10(float v) {
  return static_cast<std::uint32_t>(clamp_unit(v) * kUnorm10Max + 0.5F);
}

// Integer hash (PCG) of the pixel, the debanding one (deband_kernels.cuh) with other salts.
constexpr std::uint32_t ring_hash(std::uint32_t x, std::uint32_t y, std::uint32_t salt) {
  std::uint32_t v = x * 0x9E3779B1U ^ y * 0x85EBCA77U ^ salt * 0xC2B2AE3DU;
  v = v * 747796405U + 2891336453U;
  v = ((v >> ((v >> 28U) + 4U)) ^ v) * 277803737U;
  return (v >> 22U) ^ v;
}

constexpr float ring_uniform(std::uint32_t x, std::uint32_t y, std::uint32_t salt) {
  return static_cast<float>(ring_hash(x, y, salt) >> 8U) * (1.0F / 16777216.0F);  // [0, 1)
}

// TPDF noise of pixel (x, y), in codes: sum of two uniforms minus 1, in ]−1, 1[.
constexpr float ring_tpdf(std::uint32_t x, std::uint32_t y) {
  return ring_uniform(x, y, 5U) + ring_uniform(x, y, 6U) - 1.0F;
}

// Dithered 10-bit code: clamp(v, 0, 1) × 1023 + 0.5 + noise, brought into [0, 1023], truncated.
constexpr std::uint32_t unorm10_dithered(float v, float noise) {
  const float biased = clamp_unit(v) * kUnorm10Max + 0.5F + noise;
  if (!(biased > 0.0F)) return 0U;
  return biased >= kUnorm10Max ? 1023U : static_cast<std::uint32_t>(biased);
}

constexpr std::uint32_t pack_rgb10a2(std::uint32_t r, std::uint32_t g, std::uint32_t b) {
  return r | (g << 10U) | (b << 20U) | (kOpaqueAlpha2 << 30U);
}

}  // namespace kirari::kernels

#include "kernels/spec/fp_off_end.h"  // IWYU pragma: keep
