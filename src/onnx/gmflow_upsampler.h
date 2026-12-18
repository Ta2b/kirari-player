// The convolutions that produce the 144 logits of GMFlow's convex upsampling.
#pragma once

#include "onnx/gmflow_backbone.h"

namespace kirari::onnx {

struct GmflowUpsampler {
  GmflowConv first;  // 3 × 3, 130 → 256, followed by a Relu
  GmflowConv mask;   // 1 × 1, 256 → 144
};

}  // namespace kirari::onnx
