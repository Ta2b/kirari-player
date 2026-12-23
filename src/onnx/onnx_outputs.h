// Changing the outputs of an ONNX graph, at the protobuf format level: used to derive from DistilDRBA its
// variant that outputs the flow and the mask instead of the image (kernels/spec/warp.h). All the rest of the
// model (nodes, weights, metadata) is copied byte for byte; nodes that became useless remain, and the readers
// that walk back from the outputs never reach them.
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

// The model whose main graph outputs exactly outputs, in this order. Refused: those of read_onnx_graph,
// ModelMismatch (a requested tensor is produced by no node).
std::expected<std::vector<std::byte>, Refusal> with_outputs(std::span<const std::byte> model,
                                                            std::span<const OnnxOutput> outputs);

}  // namespace kirari::onnx
