#include <bit>
#include <cstdint>
#include <iostream>
#include <vector>

#include "b4-resident-cpu.generated.cpp"

namespace {
constexpr unsigned kWidth = 35, kHeight = 7, kC = 32;
constexpr unsigned kWords = kWidth * kHeight * kC;

std::uint16_t half_bits(float value) {
  return std::bit_cast<std::uint16_t>(static_cast<_Float16>(value));
}
}  // namespace

int main() {
  std::vector<_Float16> input(kWords);
  for (unsigned i = 0; i < kWords; ++i)
    input[i] = static_cast<_Float16>(static_cast<float>(static_cast<int>(i % 19) - 9) * 0.125F);
  std::vector<float> dense(9 * kC * kC, 0.F), bias(kC), slope(kC);
  for (unsigned c = 0; c < kC; ++c) {
    // Une contribution de chaque moitié K à chaque prise. Valeurs dyadiques.
    for (unsigned tap = 0; tap < 9; ++tap) {
      const auto i = (tap * kC + c) * kC;
      dense[i + (c + tap) % 16] = 0.0625F;
      dense[i + 16 + (c * 3 + tap) % 16] = -0.125F;
    }
    bias[c] = static_cast<float>(static_cast<int>(c % 7) - 3) * 0.125F;
    slope[c] = c % 2 == 0 ? 0.125F : 0.25F;
  }
  std::vector<std::uint32_t> packed;
  for (unsigned tap = 0; tap < 9; ++tap)
    for (unsigned input_half = 0; input_half < 2; ++input_half)
      for (unsigned tile = 0; tile < 2; ++tile)
        for (unsigned lane = 0; lane < 32; ++lane)
          for (unsigned output_half = 0; output_half < 2; ++output_half)
            for (unsigned high_k = 0; high_k < 2; ++high_k) {
              const auto channel = 16 * tile + 8 * output_half + lane / 4;
              const auto k = 16 * input_half + 8 * high_k + 2 * (lane % 4);
              const auto index = (tap * kC + channel) * kC + k;
              packed.push_back(std::uint32_t{half_bits(dense[index])} |
                               (std::uint32_t{half_bits(dense[index + 1])} << 16));
            }

  constexpr std::uint16_t poison = 0x7e00;
  std::vector<_Float16> actual(kWords + 11, std::bit_cast<_Float16>(poison));
  GlobalParams_0 params{{input.data(), input.size()}, {packed.data(), packed.size()}, {bias.data(), bias.size()},
                        {slope.data(), slope.size()}, {actual.data(), actual.size()}, kWidth, kHeight};
  ComputeVaryingInput dispatch{};
  dispatch.endGroupID = {2, 2, 1};
  main_0(&dispatch, nullptr, &params);
  unsigned differences = 0;
  for (int y = 0; y < static_cast<int>(kHeight); ++y)
    for (int x = 0; x < static_cast<int>(kWidth); ++x)
      for (unsigned c = 0; c < kC; ++c) {
        float sum = 0.F;
        for (int dy = -1; dy <= 1; ++dy)
          for (int dx = -1; dx <= 1; ++dx) {
            const int nx = x + dx, ny = y + dy;
            if (nx < 0 || nx >= static_cast<int>(kWidth) || ny < 0 || ny >= static_cast<int>(kHeight))
              continue;
            const auto tap = static_cast<unsigned>((dy + 1) * 3 + dx + 1);
            const auto pixel = static_cast<unsigned>(ny) * kWidth + static_cast<unsigned>(nx);
            for (unsigned k = 0; k < kC; ++k)
              sum += static_cast<float>(input[pixel * kC + k]) *
                     dense[(tap * kC + c) * kC + k];
          }
        const auto i = (static_cast<unsigned>(y) * kWidth + static_cast<unsigned>(x)) * kC + c;
        const float residual = static_cast<float>(static_cast<_Float16>(sum + bias[c])) +
                               static_cast<float>(input[i]);
        differences += std::bit_cast<std::uint16_t>(actual[i]) !=
                       half_bits(residual < 0.F ? residual * slope[c] : residual);
      }
  unsigned guards = 0;
  for (unsigned i = kWords; i < actual.size(); ++i) guards += std::bit_cast<std::uint16_t>(actual[i]) != poison;
  std::cout << "resident_cpu words=" << kWords << " differences=" << differences << " guards=" << guards << '\n';
  return differences != 0 || guards != 0;
}
