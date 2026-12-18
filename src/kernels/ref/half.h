// fp16 rounding of the networks' tensors: the ports write their RGB planes in binary16 through __float2half
// (CUDA), the float16_t(x) conversion (GLSL, whose rounding mode is the implementation's: to nearest in
// practice, without an RTE decoration) or half (Metal), to nearest, ties to even. The reference computes in
// float; these functions reproduce a port's rounding so that a golden compares comparable values. Tests:
// tests/unit/kernels/half_test.cpp.
#pragma once

#include <cstdint>

#include "kernels/image.h"

namespace kirari::kernels::ref {

// float → binary16 bits: to nearest, ties to even; ≥ 65520 in absolute value gives infinity, NaN stays NaN
// (quiet), subnormals are kept.
std::uint16_t float_to_half(float value);
float half_to_float(std::uint16_t bits);

// The value a port reads back after storing it in fp16.
float round_to_half(float value);

// Each sample of the image rounded to fp16.
RgbImage round_to_half(const RgbImage& image);

}  // namespace kirari::kernels::ref
