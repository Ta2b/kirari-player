// Shape inference: fixes the symbolic dimensions of the inputs, then deduces the type and shape of each
// tensor, node after node.
#pragma once

#include <expected>
#include <span>
#include <string>

#include "core/types.h"
#include "lower/ir.h"

namespace kirari::lower {

struct InputShape {
  std::string name;
  Dims dims;
};

// Shape integers (Shape, Gather, Concat…) are propagated during inference, to know the parameters of Reshape,
// Slice, Pad or Resize. An already known shape must equal the given one; an input whose dimension stays
// unknown is refused (ShapeInvalid).
std::expected<void, Refusal> infer_shapes(Graph& graph, std::span<const InputShape> inputs = {});

}  // namespace kirari::lower
