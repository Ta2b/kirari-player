// Shape rules and computations of each operation family (internal to the module). One family per op_*.cpp
// file; the table in ops.cpp links them to the OpKind values.
#pragma once

#include <span>

#include "lower/ops.h"

namespace kirari::lower::detail {

#define KIRARI_IR_OP(fn)                                      \
  Inferred infer_##fn(const Node&, std::span<const Operand>); \
  Evaluated eval_##fn(const Node&, std::span<const Value* const>, std::span<const OutputInfo>)

// op_elementwise.cpp
KIRARI_IR_OP(binary);      // Add, Sub, Mul, Div, Mod, PRelu
KIRARI_IR_OP(unary);       // Relu, LeakyRelu, Sigmoid, Tanh, Clip, Reciprocal, Abs, Neg, Identity, Cast
KIRARI_IR_OP(quantize);    // QuantizeLinear (symmetric INT8, zero_point = 0)
KIRARI_IR_OP(dequantize);  // DequantizeLinear (symmetric INT8, zero_point = 0)

// op_window.cpp
KIRARI_IR_OP(conv);
KIRARI_IR_OP(conv_transpose);
KIRARI_IR_OP(average_pool);

// op_shape.cpp
KIRARI_IR_OP(shape);
KIRARI_IR_OP(gather);
KIRARI_IR_OP(reshape);  // Reshape, Unsqueeze, Squeeze
KIRARI_IR_OP(transpose);
KIRARI_IR_OP(range);

// op_slice.cpp
KIRARI_IR_OP(concat);
KIRARI_IR_OP(split);
KIRARI_IR_OP(slice);
KIRARI_IR_OP(pad);

// op_pixel.cpp
KIRARI_IR_OP(depth_to_space);
KIRARI_IR_OP(space_to_depth);
KIRARI_IR_OP(reduce);  // ReduceMean, ReduceSum, ReduceL2

// op_logic.cpp
KIRARI_IR_OP(equal);  // Equal, Greater, Less, GreaterOrEqual, And
KIRARI_IR_OP(where);
KIRARI_IR_OP(expand);
KIRARI_IR_OP(constant_of_shape);
KIRARI_IR_OP(cum_sum);
KIRARI_IR_OP(tile);
KIRARI_IR_OP(not);  // Not of booleans (I64)

// op_matrix.cpp
KIRARI_IR_OP(mat_mul);
KIRARI_IR_OP(normalize);  // Softmax, LayerNormalization, InstanceNormalization

// op_sample.cpp
KIRARI_IR_OP(resize);
KIRARI_IR_OP(grid_sample);
KIRARI_IR_OP(luma_chroma);  // LumaChroma, the color Resize of luma models

#undef KIRARI_IR_OP

}  // namespace kirari::lower::detail
