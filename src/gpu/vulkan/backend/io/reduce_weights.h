// Weight tables of the reduction fused into ingestion (gpu/kernel_ops.h, IngestSpec.reduce), for the
// separable passes of vk_compute: the same filter as the CUDA backend (gpu/nvidia/io/slice_kernels.cu,
// reduce_weight and area_at), computed once on the host.
#pragma once

#include <expected>

#include "core/types.h"
#include "gpu/kernel_ops.h"
#include "gpu/vulkan/compute/weights.h"

namespace kirari::gpu::vk {

// dst outputs over src inputs, dst ≤ src. Area: exact mean of the footprint (compute_weights). Triangle,
// Cubic (B, C) and Spline36: kernel stretched by the scale s = src / dst around the centre (x + 0.5) s − 0.5,
// radius 1, 2 or 3 × s, normalized weights, clamped borders. The clamped indices are folded into a contiguous
// window of the source: the passes' mirror never acts. Refusal: ShapeInvalid (dst outside [1, src]),
// FieldOutOfRange (B or C not finite).
std::expected<WeightTable, Refusal> reduction_weights(int src, int dst, const Reduction& reduction);

}  // namespace kirari::gpu::vk
