// Constants of a graph by content: the first tensor met with a type, a shape and values stands for the ones
// that repeat them, to the bit.
#pragma once

#include <cstdint>
#include <unordered_map>

#include "lower/ir.h"

namespace kirari::lower {

class ConstantPool {
 public:
  explicit ConstantPool(const Graph& graph) : graph_(&graph) {}
  // The tensor that stands for id: id itself the first time, or when it is not a constant.
  TensorId canonical(TensorId id);

 private:
  const Graph* graph_;
  std::unordered_map<TensorId, TensorId> seen_;  // a constant's values are hashed once
  std::unordered_multimap<std::uint64_t, TensorId> by_content_;
};

}  // namespace kirari::lower
