// Des paquets SPAN aux poids aléatoires fixes pour les tests des noyaux natifs (span_native16_test.cpp,
// span_l2_discard_test.cpp) : un tirage congruentiel, les mêmes poids d'une exécution à l'autre.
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

// Poids aléatoires sur les canaux réels, zéros ailleurs, comme le paquet range un b5f48 : sorties au-delà de
// real_outs nulles, et dans chaque groupe de kRandomStored entrées, celles au-delà de real_ins. tail : la
// valeur tirée élevée à cette puissance impaire, pour des poids à queue lourde comme ceux d'un réseau
// entraîné.
inline void randomize(span_fp8::Conv& conv, std::size_t outs, std::size_t real_outs, std::size_t ins,
                      std::size_t real_ins, float spread, Random& random, int tail = 1) {
  const std::size_t per_out = conv.weights.size() / outs;
  for (std::size_t i = 0; i < conv.weights.size(); ++i) {
    const bool real = i / per_out < real_outs && (i % per_out) % ins < real_ins;
    const float r = random.next();
    float shaped = r;
    for (int k = 1; k < tail; ++k) shaped *= 2.0F * r;  // r dans [-0,5, 0,5) : même borne, queue plus lourde
    const __half value = __float2half(real ? shaped * spread : 0.0F);
    std::memcpy(&conv.weights[i], &value, sizeof(std::uint16_t));
  }
  for (std::size_t o = 0; o < conv.bias.size(); ++o)
    conv.bias[o] = o < real_outs ? random.next() * 0.05F : 0.0F;
}

// real : 48 (un b5f48, rangé en 64 avec des zéros) ou 64. tail : voir randomize (les convolutions des blocs).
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
