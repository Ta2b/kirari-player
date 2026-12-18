// Data the host prepares for the kernels: weight tables of the separable resampling and display parameters of
// the transfer functions, returned by the reference (kernels/ref): the kernels do not recompute them, and
// they are bit for bit those of the parity tests.
#pragma once

#include <cstdint>
#include <expected>
#include <vector>

#include "core/types.h"
#include "kernels/ref/transfer.h"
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

// HLG (peak Lw in [400, 2000] cd/m²) and BT.1886 (white Lw > black Lb ≥ 0) displays: those of the reference.
using HlgDisplay = kernels::ref::HlgDisplay;
using Bt1886Display = kernels::ref::Bt1886Display;
std::expected<HlgDisplay, Refusal> hlg_display(float peak_nits);                 // FieldOutOfRange refusal
std::expected<Bt1886Display, Refusal> bt1886_display(float white, float black);  // FieldOutOfRange refusal

}  // namespace kirari::gpu::vk
