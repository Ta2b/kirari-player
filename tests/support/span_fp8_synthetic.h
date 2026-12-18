// A ".span8" package with the shape of the real one, filled with regular values: for the tests without a
// model. Header only, included by relative path from tests/unit/<module>/ and tests/fuzz/.
#pragma once

#include <cstddef>
#include <cstdint>

#include "gpu/span_fp8/package.h"

namespace kirari::gpu::span_fp8::testing {

// FP16 weights all equal (0x211E: 0.01 in half precision; the exact value does not matter to the tests, only
// that it is finite) when fill is positive, zero otherwise; biases at fill.
inline Conv filled(std::size_t weights, std::size_t bias, float fill) {
  Conv conv;
  conv.weights.assign(weights, fill > 0.0F ? std::uint16_t{0x211E} : std::uint16_t{0});
  conv.bias.assign(bias, fill);
  return conv;
}

inline Package synthetic(float fill = 0.01F, int blocks = kBlocks) {
  constexpr std::size_t channels = kChannels;
  Package package;
  package.blocks.resize(static_cast<std::size_t>(blocks));
  package.scales.fill(0.05F);
  package.first = filled(channels * 3 * 3 * kUnshuffledPadded, channels, fill);
  for (Block& block : package.blocks) {
    for (Conv& conv : block.conv) conv = filled(channels * 3 * 3 * channels, channels, fill);
    block.attention = filled(channels * channels, channels, fill);
  }
  package.concat = filled(channels * kConcatChannels, channels, fill);
  package.pixel = filled(std::size_t{kPixelChannels} * 3 * 3 * channels, kPixelChannels, fill);
  return package;
}

}  // namespace kirari::gpu::span_fp8::testing
