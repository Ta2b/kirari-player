// Changing the outputs of an ONNX graph, at the protobuf format level, without an onnx dependency: used to
// derive from RIFE its "motion" variant, which outputs the flow and the mask instead of the image
// (kernels/spec/warp.h). All the rest of the model (nodes, weights, metadata) is copied byte for byte; nodes
// that became useless remain, and the readers that walk back from the outputs never reach them.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

#include "core/types.h"

namespace kirari::onnx {

struct OnnxOutput {
  std::string name;             // tensor produced by a node of the main graph
  std::int32_t elem_type = 10;  // TensorProto.DataType: 10 = FLOAT16, 1 = FLOAT
};

// The names of the tensors produced by the main graph's nodes.
std::expected<std::vector<std::string>, Refusal> onnx_node_outputs(std::span<const std::byte> model);

// A node of the main graph: its operator and the names of its tensors.
struct OnnxNode {
  std::string op_type;
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
};
std::expected<std::vector<OnnxNode>, Refusal> onnx_nodes(std::span<const std::byte> model);

// The model whose main graph outputs exactly outputs, in this order. Refused: ModelUnreadable (malformed
// protobuf, no graph), FieldMissing (a requested tensor is produced by no node).
std::expected<std::vector<std::byte>, Refusal> with_outputs(std::span<const std::byte> model,
                                                            std::span<const OnnxOutput> outputs);

}  // namespace kirari::onnx
