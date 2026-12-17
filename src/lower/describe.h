// Readable descriptions of the IR, for kirari_onnx_info and the logs.
#pragma once

#include <cstdint>
#include <string>

#include "lower/ir.h"
#include "lower/memory_plan.h"
#include "lower/passes.h"

namespace kirari::lower {

std::string format_bytes(std::uint64_t bytes);

// "Conv 23, Relu 10, …", from most to least frequent.
std::string describe_ops(const Graph& graph);

// Inputs and outputs with type and shape, one per line.
std::string describe_interface(const Graph& graph);

// One line per node: operation, parameters, outputs with shape and layout.
std::string describe_nodes(const Graph& graph);

std::string describe_stats(const PassStats& stats);
std::string describe_memory(const MemoryPlan& plan);

}  // namespace kirari::lower
