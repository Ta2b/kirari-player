// Reference of the source debanding before SPAN (KernelOps::deband), as the CUDA kernel
// (gpu/nvidia/io/deband_kernels.cuh) and the Vulkan shader (kernels/glsl/deband.comp) do it. It follows
// libplacebo's rule (pl_shader_deband, one iteration, without grain: the mean of four points unless it
// departs by more than the threshold) and its radius and threshold, but not its points: libplacebo reads the
// four corners of a rectangle (±dx, ±dy) drawn again at each frame; here a cross ((±dx, ±dy) and (∓dy, ±dx)),
// rounded to the pixel and fixed per pixel, so the smoothing does not flicker from one frame to the next. The
// threshold applies to the ingested RGB, not to the source plane as in mpv. The smoothing therefore differs
// from mpv's on gradients; that difference is not measured. Here rather than in spec/: debanding does not
// cross the engines' boundary (KernelOps::deband only takes a tensor), and one more spec/ header would change
// the boundary's fingerprint.
//
// A port reads the same four points in a cross and follows the same rule; only the offset draw goes through
// sin and cos, which GLSL does not pin down to the bit: an offset can land one pixel off on a half unit, and
// the pixel then takes the mean of other points, within two thresholds of the reference (kDebandSpread).
// Tests: tests/unit/kernels/deband_test.cpp, tests/unit/vk_backend/deband_test.cpp.
#pragma once

#include <cstdint>

#include "kernels/image.h"

namespace kirari::kernels::ref {

// libplacebo's radius and threshold (pl_deband_default_params: 16 pixels, 3 / 1000 of the code), the values
// of gpu/nvidia/io/deband_kernels.h: a pixel takes the mean of four points drawn within its radius as long as
// it stays under the threshold, channel by channel; a real line departs from it further and stays sharp.
inline constexpr float kDebandRadius = 16.0F;
inline constexpr float kDebandThreshold = 3.0F / 1000.0F;
// A port's deviation from the reference when its offset differs: both values stay within one threshold of the
// source.
inline constexpr float kDebandSpread = 2.0F * kDebandThreshold;

// Uniform noise in [0, 1) drawn from an integer hash (PCG) of the pixel: fixed from one image to the next, so
// that a still flat area does not flicker.
constexpr float deband_uniform(std::uint32_t x, std::uint32_t y, std::uint32_t salt) {
  std::uint32_t v = (x * 0x9E3779B1U) ^ (y * 0x85EBCA77U) ^ (salt * 0xC2B2AE3DU);
  v = (v * 747796405U) + 2891336453U;
  v = ((v >> ((v >> 28U) + 4U)) ^ v) * 277803737U;
  v = (v >> 22U) ^ v;
  return static_cast<float>(v >> 8U) * (1.0F / 16777216.0F);
}

struct DebandOffset {
  int dx = 0;
  int dy = 0;
};

// The offset of pixel (x, y): the four points are (±dx, ±dy) and (∓dy, ±dx), rounded to nearest (half to
// even, like __float2int_rn and roundEven).
DebandOffset deband_offset(int x, int y);

// The rule: the mean of the four points, unless it departs from the value by more than the threshold.
float deband_rule(float value, float a, float b, float d, float e);

// The debanded image, the size of the source; points outside the image are brought back to the edge.
Result<RgbImage> deband(const RgbImage& image);

}  // namespace kirari::kernels::ref
