#include <bit>
#include <cstdint>
#include <iostream>
#include <vector>

#include "b4-stride2-cpu.generated.cpp"

namespace {
constexpr int kWidth = 69, kHeight = 11, kCin = 16, kCout = 32;
constexpr int kOutWidth = (kWidth + 1) / 2, kOutHeight = (kHeight + 1) / 2;
constexpr unsigned kWords = kOutWidth * kOutHeight * kCout;

std::uint16_t half_bits(float value) {
  return std::bit_cast<std::uint16_t>(static_cast<_Float16>(value));
}
}  // namespace

int main() {
  std::vector<_Float16> input(kWidth * kHeight * kCin);
  for (unsigned i = 0; i < input.size(); ++i)
    input[i] = static_cast<_Float16>(static_cast<float>(static_cast<int>(i % 19) - 9) * 0.125F);
  std::vector<float> dense(9 * kCout * kCin, 0.F), bias(kCout), slope(kCout);
  for (int c = 0; c < kCout; ++c) {
    for (int tap = 0; tap < 9; ++tap) {
      const auto i = (tap * kCout + c) * kCin;
      dense[i + (c + tap) % 8] = 0.0625F;
      dense[i + 8 + (c * 3 + tap) % 8] = -0.125F;
    }
    bias[c] = static_cast<float>(c % 7 - 3) * 0.125F;
    slope[c] = c % 2 == 0 ? 0.125F : 0.25F;
  }
  // Le biais produit -0 en FP16. finish8 doit rendre +0 sur le canal sans poids.
  for (int tap = 0; tap < 9; ++tap)
    for (int k = 0; k < kCin; ++k)
      dense[(tap * kCout + kCout - 1) * kCin + k] = 0.F;
  bias.back() = -0x1p-26F;
  std::vector<std::uint32_t> packed;
  for (int tap = 0; tap < 9; ++tap)
    for (int tile = 0; tile < 2; ++tile)
      for (int lane = 0; lane < 32; ++lane)
        for (int output_half = 0; output_half < 2; ++output_half)
          for (int high_k = 0; high_k < 2; ++high_k) {
            const auto c = 16 * tile + 8 * output_half + lane / 4;
            const auto k = 8 * high_k + 2 * (lane % 4);
            const auto index = (tap * kCout + c) * kCin + k;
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
  for (int y = 0; y < kOutHeight; ++y)
    for (int x = 0; x < kOutWidth; ++x)
      for (int c = 0; c < kCout; ++c) {
        float sum = 0.F;
        for (int dy = -1; dy <= 1; ++dy)
          for (int dx = -1; dx <= 1; ++dx) {
            const int nx = 2 * x + dx, ny = 2 * y + dy;
            if (nx < 0 || nx >= kWidth || ny < 0 || ny >= kHeight) continue;
            const auto tap = (dy + 1) * 3 + dx + 1;
            const auto pixel = ny * kWidth + nx;
            for (int k = 0; k < kCin; ++k)
              sum += static_cast<float>(input[pixel * kCin + k]) * dense[(tap * kCout + c) * kCin + k];
          }
        const float biased = static_cast<float>(static_cast<_Float16>(sum + bias[c])) + 0.0F;
        const auto i = (y * kOutWidth + x) * kCout + c;
        differences += std::bit_cast<std::uint16_t>(actual[i]) !=
                       half_bits(biased < 0.F ? biased * slope[c] : biased);
      }
  unsigned guards = 0;
  for (unsigned i = kWords; i < actual.size(); ++i) guards += std::bit_cast<std::uint16_t>(actual[i]) != poison;
  std::cout << "stride2_cpu words=" << kWords << " differences=" << differences << " guards=" << guards << '\n';
  return differences != 0 || guards != 0;
}
