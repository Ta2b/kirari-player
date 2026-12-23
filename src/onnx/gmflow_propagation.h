// The two projections of GMFlow's flow propagation, read by their names in the ONNX pair for the native
// kernel of the CUDA backend (docs/engines.md).
#pragma once

#include <cstddef>
#include <expected>
#include <span>

#include "core/types.h"
#include "onnx/gmflow_propagation_plan.h"

namespace kirari::onnx {

// Reads the constants of the MatMul + Add in the ONNX pair and checks that they are shared between scales. At
// the eighth k is projected from q, at the quarter from the features, like q.
std::expected<GmflowPropagation, Refusal> gmflow_propagation(std::span<const std::byte> pair);

}  // namespace kirari::onnx
