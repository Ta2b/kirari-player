// Setting the variable dimensions of an ONNX graph, at the protobuf format level, without an onnx dependency:
// a graph exported for any size ("H", "W/8"…) becomes the static graph of one size, input by input, which
// the native readers and the Vulkan lowering take without shape inference. The nodes and the weights are
// copied byte for byte.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

#include "core/types.h"

namespace kirari::onnx {

struct NamedDim {
  std::string name;  // the graph's dim_param
  std::int64_t value = 0;
};

// The model where each named dimension of dims takes its value, in the inputs, the outputs and the value_info
// of the main graph. Refused: ModelUnreadable (malformed protobuf, no graph), ModelMismatch (an input or an
// output keeps a named dimension absent from dims), FieldOutOfRange (a zero or negative value).
std::expected<std::vector<std::byte>, Refusal> with_fixed_dims(std::span<const std::byte> model,
                                                               std::span<const NamedDim> dims);

}  // namespace kirari::onnx
