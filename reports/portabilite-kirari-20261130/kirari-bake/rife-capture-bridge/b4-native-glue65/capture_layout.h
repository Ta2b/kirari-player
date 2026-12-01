#pragma once

#include <array>
#include <cstddef>

namespace glue65 {
inline constexpr int kW = 1920, kH = 1088, kPlane = kW * kH;
inline constexpr int kNext = (kW / 2) * (kH / 2) * 16;
inline constexpr int kCompact = 4 * kPlane;
inline constexpr int kWeights = 9 * 16 * 32 / 2;
inline constexpr int kEpilogue = 2 * 16;
inline constexpr std::array kScales{8, 8, 4, 2};
inline constexpr std::array kSources{11 * kPlane, 4 * kPlane, 4 * kPlane,
                                     120 * 68 * 56, 120 * 68 * 56, 240 * 136 * 56, 480 * 272 * 56};
inline constexpr std::size_t kInputWords = [] {
  std::size_t total = 0;
  for (const int words : kSources) total += static_cast<std::size_t>(words);
  return total;
}();
inline constexpr std::array<std::size_t, 4> kSizes{
    2 * kInputWords, 2 * kNext, 4 * kWeights, 4 * kEpilogue + 2 * kCompact};
}  // namespace glue65
