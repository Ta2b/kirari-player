// The ONNX operator shapes the native readers (GMFlow, GMFSS) check before taking weights: the square
// convolution and its attributes (ONNX Conv and ConvTranspose, opset 11 and later), the sum of a residual,
// and the single-slope PReLU as torch.onnx exports it, decomposed into Sub(Relu(x), Mul(slope,
// Relu(Neg(x)))).
#pragma once

#include <optional>
#include <string_view>
#include <vector>

#include "lower/onnx_model.h"
#include "onnx/gmflow_onnx_view.h"

namespace kirari::onnx {

// Is convolution node (Conv, or ConvTranspose) square kernel × kernel, with stride stride and edge pad on all
// four sides, without groups, dilation, auto_pad or (transposed) output_padding or output_shape? Nothing:
// yes; otherwise the attribute at fault.
const char* onnx_conv_problem(const lower::onnx::Node& node, int kernel, int stride, int pad);

// The op nodes that read weight weight: each takes (x, weight, bias) and writes a tensor. Empty if a reader
// of the weight is something else.
std::vector<const lower::onnx::Node*> onnx_convs_of(const OnnxView& view, std::string_view weight,
                                                    std::string_view bias, std::string_view op);

// The sum (Add) that reads a convolution's output out and the residual skip, in either order, the only reader
// of out; otherwise null.
const lower::onnx::Node* onnx_sum_of(const OnnxView& view, std::string_view out, std::string_view skip);

// The PReLU that writes tensor: its slope and the tensor it reads; nothing if tensor comes from something
// else.
struct OnnxPrelu {
  float slope = 0.0F;
  std::string_view input;
};
std::optional<OnnxPrelu> onnx_prelu(const OnnxView& view, std::string_view tensor);

}  // namespace kirari::onnx
