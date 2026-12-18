// The two 128 → 128 projections of FeatureFlowAttention, shared by GMFlow's two scales.
#pragma once

#include <vector>

namespace kirari::onnx {

struct GmflowProjection {
  std::vector<float> weights;  // [output][input], bias in float
  std::vector<float> bias;

  bool operator==(const GmflowProjection&) const = default;
};

struct GmflowPropagation {
  GmflowProjection query;
  GmflowProjection keys;
};

}  // namespace kirari::onnx
