// Symmetric INT8 of ONNX's Q/DQ (QuantizeLinear with a zero INT8 zero point): q = x / scale rounded to
// nearest, ties to even, saturated to [−128, 127]; the value returned is q × scale.
#pragma once

#include <algorithm>
#include <cmath>

namespace kirari::lower {

inline constexpr float kInt8Max = 127.0F;
inline constexpr float kInt8Min = -128.0F;

// q of x (already divided by the scale), as an exact float; NaN returns 0 (like TensorRT's saturation).
inline float round_to_int8(float value) {
  if (std::isnan(value)) return 0.0F;
  return std::clamp(std::nearbyint(value), kInt8Min, kInt8Max);  // ties to even (default mode)
}

// The value returned by a Conv's rounding: v on the INT8 grid of scale scale.
inline float quant_round(float v, float scale) {
  return round_to_int8(v / scale) * scale;
}

}  // namespace kirari::lower
