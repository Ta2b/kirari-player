#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "capture_layout.h"
#include "frontier_test_layout.h"

namespace {
using namespace glue65;

bool check(std::span<const std::uint16_t> src, int pixels, int pitch, int channels, int i) {
  for (int pack : {1, 4})
    for (int extra : {0, 4 * (i + 1)})
      if (!exact_view(pack_hwc(src, pixels, pitch, channels, pack, extra), src, pixels, pitch, channels))
        return false;
  return true;
}

std::vector<std::uint16_t> hwc_from_archived_encode(const char* path) {
  std::vector<float> cv(4 * kPlane);
  std::ifstream in(path, std::ios::binary);
  if (!in.read(reinterpret_cast<char*>(cv.data()), 4 * sizeof(float) * kPlane) ||
      in.peek() != std::char_traits<char>::eof())
    throw std::runtime_error("encodage NCNN archivé absent ou de forme différente");
  std::vector<std::uint16_t> hwc(4 * kPlane);
  for (unsigned p = 0; p < kPlane; ++p)
    for (unsigned c = 0; c < 4; ++c)
      hwc[4 * p + c] = std::bit_cast<std::uint16_t>(static_cast<_Float16>(cv[c * kPlane + p]));
  return hwc;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 3) throw std::runtime_error("usage : check_archived_layout E0.f32 E1.f32");
    for (int i = 0; i < 2; ++i)
      if (!check(hwc_from_archived_encode(argv[i + 1]), kPlane, 4, 4, i)) return 1;

    constexpr std::array pixels{120 * 68, 120 * 68, 240 * 136, 480 * 272};
    std::uint64_t total = 2 * 4 * kPlane;
    for (int i = 0; i < 4; ++i) {
      const auto count = static_cast<unsigned>(pixels[static_cast<std::size_t>(i)]);
      // Y de diagnostic déterministe. Seuls les E proviennent du rejeu réel archivé.
      std::vector<std::uint16_t> hwc(count * 56, 0x7e00);
      for (unsigned p = 0; p < count; ++p)
        for (unsigned c = 0; c < 52; ++c)
          hwc[56 * p + c] = static_cast<std::uint16_t>((p * 19 + c * 997) % 0x7c00U);
      if (!check(hwc, static_cast<int>(count), 56, 52, i + 2)) return 1;
      total += count * 52;
    }
    std::cout << "CPU check_cases=4 real_archived_E=2 synthetic_Y=4 exact_half_words=" << total * 4 << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
