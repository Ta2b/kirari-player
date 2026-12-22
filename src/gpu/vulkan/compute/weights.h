// Data the host prepares for the kernels: weight tables of the separable resampling, returned by the
// reference (kernels/ref): the kernels do not recompute them, and they are bit for bit those of the parity
// tests.
#pragma once

#include <cstdint>
#include <expected>
#include <vector>

#include "core/types.h"
#include "kernels/spec/resample.h"

namespace kirari::gpu::vk {

// Table of dst outputs over src inputs: start[i] first source index (before mirroring), w[i × taps + j]
// normalized weights. Same content, bit for bit, as kernels/ref compute_weights.
struct WeightTable {
  std::uint32_t taps = 0;
  std::uint32_t src = 0;
  std::uint32_t dst = 0;
  std::vector<std::int32_t> start;
  std::vector<float> w;
};

// Refusal: InputMismatch (dimensions outside [1, kMaxDimension], Area that would upscale), FieldOutOfRange
// (offset not finite or outside [−1, 1], shifted Area).
std::expected<WeightTable, Refusal> compute_weights(int src, int dst, double shift, kernels::Filter filter);

}  // namespace kirari::gpu::vk
