// ONNX INT8 Q/DQ (models quantized by Model Optimizer, tools/span/quantize_span.py): each QuantizeLinear →
// DequantizeLinear pair with a zero INT8 zero point and the same scalar scale becomes a single
// FakeQuantInt8(x, scale) node, which rounds x / scale to the grid then multiplies back; per channel, on
// constant weights, a rounded initializer; a lone INT8 DequantizeLinear of integer weights, the initializer q
// × scale. No INT8 tensor enters the IR: the INT8 kernels re-read the pattern when fusing with the Conv that
// consumes the pair. An FP8 model is refused at read time (FLOAT8E4M3FN, onnx_tensor.cpp).
#pragma once

#include <cstddef>

#include "lower/onnx_model.h"

namespace kirari::lower::onnx {

// Replaces the fusable pairs in place; returns their count. The remaining Q/DQ (different scales, per axis,
// zero point absent or of another type) keep their operator name, which the import refuses (OperatorUnknown).
// INT8 zero points that became useless leave the initializers.
std::size_t fuse_int8_quant_pairs(Graph& graph);

}  // namespace kirari::lower::onnx
