// The weight layout of the native convolution kernels (conv_weights.h).
#include "onnx/conv_weights.h"

#include <cstddef>

namespace kirari::onnx {

std::vector<float> conv_weights_tap_major(std::span<const float> from, int cout, int cin, int taps,
                                          bool transposed) {
  if (cout < 1 || cin < 1 || taps < 1) return {};
  const auto co = static_cast<std::size_t>(cout);
  const auto ci = static_cast<std::size_t>(cin);
  const auto ta = static_cast<std::size_t>(taps);
  if (from.size() != co * ci * ta) return {};
  std::vector<float> out(from.size());
  for (std::size_t o = 0; o < co; ++o)
    for (std::size_t c = 0; c < ci; ++c)
      for (std::size_t t = 0; t < ta; ++t) {
        const std::size_t at = transposed ? (c * co + o) * ta + t : (o * ci + c) * ta + t;
        out[(o * ta + t) * ci + c] = from[at];
      }
  return out;
}

}  // namespace kirari::onnx
