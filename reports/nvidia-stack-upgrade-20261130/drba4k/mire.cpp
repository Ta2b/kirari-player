// Génère sur CPU les deux entrées historiques de drba4k_guard.cpp ; aucun appel CUDA.
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <string_view>

#include "kernels/ref/half.h"

int main(int argc, char** argv) {
  static_assert(std::endian::native == std::endian::little);
  if (argc != 3) return 2;
  const std::string_view name = argv[1], pattern = argv[2];
  if ((name != "pair01" && name != "pair12") || (pattern != "0" && pattern != "1")) return 2;
  constexpr std::size_t count = std::size_t{7} * 2176 * 3840;
  std::array<std::uint16_t, 4096> buffer{};
  std::uint32_t state = 2166136261U;
  for (char c : name) state = (state ^ static_cast<unsigned char>(c)) * 16777619U;
  for (std::size_t i = 0; i < count; ++i) {
    state = state * 1664525U + 1013904223U;
    const float v = pattern == "0" ? static_cast<float>(state >> 16U) / 65535.F
                                    : static_cast<float>((i + (i / 4096U) * 17U) % 4096U) / 4095.F;
    buffer[i % buffer.size()] = kirari::kernels::ref::float_to_half(v);
    const auto n = i % buffer.size() + 1;
    if (n == buffer.size() || i + 1 == count)
      if (std::fwrite(buffer.data(), sizeof(buffer[0]), n, stdout) != n) return 1;
  }
  return std::fflush(stdout) == 0 ? 0 : 1;
}
