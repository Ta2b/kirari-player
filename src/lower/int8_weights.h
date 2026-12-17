// Weights already rounded to the INT8 grid (import of INT8 Q/DQ, onnx_int8.h): recover their integers in
// [-128, 127] and each output channel's scale, for the INT8 kernels (cooperative matrices, dot4). The IR only
// keeps the values q × scale.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "lower/ir.h"

namespace kirari::lower {

struct Int8Weights {
  std::vector<std::uint8_t> bytes;  // INT8 integers in two's complement, in weight order
  std::vector<float> scale;         // one scale per output channel
};

// nullopt if the weights are not stored on an INT8 grid with a per-channel scale (up to a float16 rounding),
// or if they are not of rank 4. A channel's scale is its absolute maximum / k, k an integer from 1 to 128:
// 127 usually (symmetric calibration by amax), smaller when the channel's largest integer is (per-tensor
// scale, or a channel of small weights).
std::optional<Int8Weights> recover_int8_weights(const Value& weights);

}  // namespace kirari::lower
