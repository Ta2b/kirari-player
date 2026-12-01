#include "pack_head_abi.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include "pack_head.generated.cpp"
#pragma GCC diagnostic pop

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

namespace abi = kirari::ncnn_portable::b4_head_pack;

void require(bool ok, const char* detail) {
  if (!ok) throw std::runtime_error(detail);
}

std::uint16_t bits(half value) {
  return std::bit_cast<std::uint16_t>(value);
}

float sample(std::size_t channel, std::size_t pixel) {
  constexpr std::array boundaries{-0.0F,        0.0F,          0x1p-25F,    0x1.000002p-25F,
                                  0x1.8p-24F,   -0x1.8p-24F,  1.00048828125F, -1.00146484375F,
                                  65520.0F,     -65520.0F,      65504.0F,    -65504.0F};
  if (pixel < boundaries.size()) return boundaries[pixel];
  const auto pattern = static_cast<unsigned>((channel + 3) * (pixel + 41) * 114007U);
  const float value = static_cast<float>(static_cast<int>(pattern % 104729U) - 52364) * 0x1p-18F;
  return value;
}

std::size_t exercise(std::uint32_t pixels, std::uint32_t cstep, std::uint32_t n,
                      std::uint32_t pack, std::uint32_t first, std::uint32_t out_channels) {
  const float pad = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> source(static_cast<std::size_t>(n) * cstep, pad);
  float* next = source.data();
  for (std::uint32_t channel_group = 0; channel_group < n; channel_group += pack) {
    for (std::uint32_t pixel = 0; pixel < pixels; ++pixel)
      for (std::uint32_t lane = 0; lane < pack; ++lane) *next++ = sample(channel_group + lane, pixel);
    next += (cstep - pixels) * pack;
  }
  constexpr half guard = static_cast<half>(-23.0F);
  const std::uint32_t work = pixels * out_channels;
  std::vector<half> target(work + 32, guard);
  GlobalParams_0 params{{source.data(), source.size()}, {target.data() + 16, work},
                        pixels, cstep, pack, first, out_channels};
  ComputeVaryingInput dispatch{};
  dispatch.endGroupID = {(work + abi::kWorkgroupSize - 1) / abi::kWorkgroupSize, 1, 1};
  main_0(&dispatch, nullptr, &params);
  const half* from = target.data() + 16;
  for (std::uint32_t pixel = 0; pixel < pixels; ++pixel) {
    for (std::uint32_t c = first; c < first + out_channels; ++c) {
      const auto expected = std::bit_cast<std::uint16_t>(static_cast<_Float16>(sample(c, pixel)));
      require(bits(*from++) == expected, "Mot FP16 divergent");
    }
  }
  for (std::size_t i = 0; i < 16; ++i) {
    require(bits(target[i]) == bits(guard) && bits(target[work + 16 + i]) == bits(guard),
            "Canari de la destination modifié");
  }
  return work;
}

}  // namespace

int main() {
  try {
    constexpr std::uint64_t all = std::numeric_limits<std::uint64_t>::max();
    const auto body = abi::layout(abi::Kind::Body, 480, 272, 32, 4, 130'577, all);
    const auto flow = abi::layout(abi::Kind::AccumulatedFlow, 1920, 1088, 28, 1, 2'088'960, all);
    require(body && flow && body->work_items == 4'177'920 && body->target_bytes == 8'355'840 &&
                flow->work_items == 8'355'840 && flow->target_bytes == 16'711'680,
            "Tailles de production incorrectes");
    require(body->min_source_bytes == 16'713'584 && flow->min_source_bytes == 233'963'520,
            "Calcul de la plage de lecture incorrect");
    require(!abi::layout(abi::Kind::Body, 480, 272, 32, 4, 130'577, body->min_source_bytes - 1) &&
                !abi::layout(abi::Kind::Body, 480, 272, 32, 4, 130'559, all) &&
                !abi::layout(abi::Kind::Body, 480, 272, 32, 4, 0xffff'ffff, all) &&
                !abi::layout(abi::Kind::AccumulatedFlow, 1920, 1088, 28, 4, 2'088'960, all) &&
                !abi::layout(abi::Kind::AccumulatedFlow, 1920, 1088, 20, 1, 2'088'960, all),
            "Une vue invalide a été admise");
    const auto word_count = exercise(267, 283, 32, 1, 0, 32) + exercise(265, 281, 32, 4, 0, 32) +
                            exercise(269, 285, 28, 1, 24, 4);
    std::cout << "mots_FP16_exacts=" << word_count << " pack1=1 pack4=1 flow_compact=1 canaris=1\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
