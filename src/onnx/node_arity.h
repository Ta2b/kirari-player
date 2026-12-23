// The least a node of a known operator carries: its required inputs and one output. The graph readers find
// nodes by name and operator in a file the user can replace; a node of the right name but without its inputs
// or its output is refused at lookup rather than indexed out of its lists.
#pragma once

#include <array>
#include <cstddef>
#include <string_view>

namespace kirari::onnx {

// The required inputs of the operators whose inputs the readers index without checking (ONNX operator
// specifications): the binary ones, and the data of those that carry or reshape a tensor. The readers check
// the other inputs themselves.
constexpr std::size_t required_inputs(std::string_view op) {
  constexpr std::array<std::string_view, 6> kBinary{"Add", "Sub", "Mul", "Div", "Pow", "MatMul"};
  constexpr std::array<std::string_view, 8> kData{"Resize",  "Tile",      "Expand",    "Shape",
                                                  "Reshape", "Transpose", "Unsqueeze", "Cast"};
  for (const std::string_view name : kBinary)
    if (name == op) return 2;
  for (const std::string_view name : kData)
    if (name == op) return 1;
  return 0;
}

template <class Node>
bool has_arity(const Node& node) {
  return !node.outputs.empty() && node.inputs.size() >= required_inputs(node.op_type);
}

}  // namespace kirari::onnx
