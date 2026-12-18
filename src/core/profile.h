// What remains of the TOML v5 profile, retired from the player: the types and ranges that the settings
// (play.toml), the cadence and the models still share.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"

namespace kirari::core {

// Downscaling filters: Area and Spline36 (AnimeJaNai's), then those of the player menu.
enum class DownscaleFilter : std::uint8_t {
  Area,
  Spline36,
  Bilinear,
  Bicubic,
  Mitchell,
  CatmullRom,
  Hermite
};
// "truehdr" from old profiles (RTX HDR, retired) reads as Native.
enum class HdrMode : std::uint8_t { Off, Native };

struct Ratio {
  std::int64_t num = 1;
  std::int64_t den = 1;
  double value() const { return static_cast<double>(num) / static_cast<double>(den); }
  friend bool operator==(const Ratio&, const Ratio&) = default;
};

// Range of each field. A value out of range is refused, never corrected.
template <class T>
struct Range {
  T lo;
  T hi;
  constexpr bool contains(T v) const { return lo <= v && v <= hi; }
};

namespace limits {
inline constexpr Range<std::int64_t> kPixels{0, 16384LL * 16384LL};
inline constexpr Range<double> kFps{0.0, 1000.0};
inline constexpr Range<std::int64_t> kRatioTerm{1, 100000};
inline constexpr Range<double> kInterpFactor{1.0, 8.0};  // lower bound excluded
}  // namespace limits

}  // namespace kirari::core
