// FP32 CPU interpreter of the IR: the correctness reference of the Vulkan engine.
//
// It executes the nodes in graph order with the computations of ops.h, and frees each activation after its
// last read. F16 tensors are computed in FP32; only a Cast to F16 rounds.
#pragma once

#include <expected>
#include <span>
#include <string>
#include <vector>

#include "core/types.h"
#include "lower/ir.h"

namespace kirari::lower {

struct NamedValue {
  std::string name;
  Value value;
};

// Each graph input is given once, with its type and shape. The outputs come back in the order of
// graph.outputs.
std::expected<std::vector<NamedValue>, Refusal> run(const Graph& graph, std::span<const NamedValue> inputs);

}  // namespace kirari::lower
