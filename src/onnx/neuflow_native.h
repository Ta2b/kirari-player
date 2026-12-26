// NeuFlow v2's weights read in a GMFSS pair exported with it (tools/gmfss/export_gmfss.py --neuflow), as the
// native kernels take them (neuflow.h).
#pragma once

#include <expected>

#include "core/types.h"
#include "onnx/gmflow_onnx_view.h"
#include "onnx/neuflow.h"

namespace kirari::onnx {

// Whether the pair's motion comes from NeuFlow rather than from GMFlow.
bool has_neuflow(const OnnxView& pair);

// Refused: ModelMismatch (a weight missing, or without the shape expected, with its name).
std::expected<NeuflowWeights, Refusal> neuflow_weights(const OnnxView& pair);

}  // namespace kirari::onnx
