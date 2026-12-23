// Computations at the limits, for the timestamps of a container, which a damaged file can put anywhere. Part
// of core_types: no dependency outside the standard library.
#pragma once

#include <cstdint>
#include <limits>

namespace kirari {

// a + b, clamped to [INT64_MIN, INT64_MAX] (std::add_sat only arrives in C++26).
constexpr std::int64_t add_saturated(std::int64_t a, std::int64_t b) {
  constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();
  constexpr std::int64_t kMin = std::numeric_limits<std::int64_t>::min();
  if (b > 0 && a > kMax - b) return kMax;
  if (b < 0 && a < kMin - b) return kMin;
  return a + b;
}

// |a − b|, which can exceed INT64_MAX.
constexpr std::uint64_t time_distance(std::int64_t a, std::int64_t b) {
  const auto x = static_cast<std::uint64_t>(a), y = static_cast<std::uint64_t>(b);
  return a < b ? y - x : x - y;
}

}  // namespace kirari
