// The shifted-window mask of one scale of GMFlow's transformer, read in the ONNX exported for native
// attention (onnx/gmflow_attention_native.h, docs/engines.md).
#pragma once

#include <array>
#include <string>

#include "onnx/gmflow_onnx_view.h"

namespace kirari::onnx {

// The mask of the scale whose nodes start with top ("/flownet/transformer/" at an eighth,
// "/flownet/transformer_1/" at a quarter): window, the tensors of the window in height then in width; shift,
// those of the shifts. Empty, with value filled in (the mask between two regions, negative), if it is Swin's:
// regions of the shifted image (row · 3 + column, counted at the edge minus a window and at the edge minus a
// shift), cut into windows, value where two regions differ, 0 where they are equal. Otherwise what is
// missing.
const char* gmflow_mask_problem(const OnnxView& g, const std::string& top,
                                const std::array<std::string, 2>& window,
                                const std::array<std::string, 2>& shift, float& value);

}  // namespace kirari::onnx
