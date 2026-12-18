// SPAN packages with fixed random weights for the native kernel tests (span_native16_test.cpp): a
// congruential draw, the same weights from one run to the next.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda_fp16.h>

#include "../../support/span_fp8_synthetic.h"
#include "gpu/span_fp8/package.h"

namespace kirari::gpu::cuda {

inline constexpr int kRandomStored = span_fp8::kChannels;

class Random {
 public:
  float next() {  // [-0,5, 0,5)
    state_ = state_ * 1664525U + 1013904223U;
    return static_cast<float>(state_ >> 8U) / static_cast<float>(1U << 24U) - 0.5F;
  }

 private:
  std::uint32_t state_ = 0x85EBCA6BU;
};

// Random weights on the real channels, zeros elsewhere, as the package stores a b5f48: outputs beyond
// real_outs zero, and in each group of kRandomStored inputs, those beyond real_ins. tail: the drawn value
// raised to this odd power, for heavy-tailed weights like those of a trained network.
inline void randomize(span_fp8::Conv& conv, std::size_t outs, std::size_t real_outs, std::size_t ins,
                      std::size_t real_ins, float spread, Random& random, int tail = 1) {
  const std::size_t per_out = conv.weights.size() / outs;
  for (std::size_t i = 0; i < conv.weights.size(); ++i) {
    const bool real = i / per_out < real_outs && (i % per_out) % ins < real_ins;
    const float r = random.next();
    float shaped = r;
    for (int k = 1; k < tail; ++k) shaped *= 2.0F * r;  // r in [-0.5, 0.5): same bound, heavier tail
    const __half value = __float2half(real ? shaped * spread : 0.0F);
    std::memcpy(&conv.weights[i], &value, sizeof(std::uint16_t));
  }
  for (std::size_t o = 0; o < conv.bias.size(); ++o)
    conv.bias[o] = o < real_outs ? random.next() * 0.05F : 0.0F;
}

// real: 48 (a b5f48, stored in 64 with zeros) or 64. tail: see randomize (the blocks' convolutions).
inline span_fp8::Package random_package(Random& random, int real = 48, int blocks = 5, int tail = 1) {
  span_fp8::Package package = span_fp8::testing::synthetic(0.01F, blocks);
  package.real_channels = real;
  const auto live = static_cast<std::size_t>(real);
  randomize(package.first, kRandomStored, live, span_fp8::kUnshuffledPadded, 12, 0.2F, random);
  for (span_fp8::Block& block : package.blocks) {
    for (span_fp8::Conv& conv : block.conv)
      randomize(conv, kRandomStored, live, kRandomStored, live, 0.16F, random, tail);
    randomize(block.attention, kRandomStored, live, kRandomStored, live, 0.45F, random);
  }
  randomize(package.concat, kRandomStored, live, kRandomStored, live, 0.2F, random);
  randomize(package.pixel, span_fp8::kPixelChannels, span_fp8::kPixelChannels, kRandomStored, live, 0.16F,
            random);
  return package;
}

}  // namespace kirari::gpu::cuda
