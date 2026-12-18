// Reference ONNX models of the Vulkan backend tests, written by lower's model builder: SPAN and RIFE in
// small, in float or float16, with deterministic weights. Shared between the network engine tests and those
// of the vendor runtimes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "../lower/onnx_builder.h"

namespace kirari::gpu::vk::test {

// count deterministic values in [-scale, scale[.
std::vector<float> weights(std::size_t count, std::size_t seed, float scale = 0.3F);

// Weights and bias of a Conv or ConvTranspose, in float or float16 depending on the model.
void add_weight(kirari::lower::test::ModelBuilder& m, const std::string& name,
                const std::vector<std::int64_t>& dims, bool half, std::size_t seed, float scale = 0.3F);

// SPAN in small: conv 3x3 + PRelu, twice, conv 3x3 to 12 channels, pixel shuffle x2. Input x of 1 × 3 × 24 ×
// 32, output y of 1 × 3 × 48 × 64.
kirari::lower::test::ModelBuilder span_like(bool half);

// RIFE in small: two images, linear reduction, conv, ConvTranspose to a flow, grid through Transpose,
// GridSample with border and aligned corners, blend by a sigmoid mask. Input x of 1 × 6 × 16 × 24, output y
// of 1 × 3 × 16 × 24.
kirari::lower::test::ModelBuilder rife_like(bool half = false);

}  // namespace kirari::gpu::vk::test
