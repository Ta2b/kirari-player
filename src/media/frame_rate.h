// A track's rate brought back to a usual broadcast rate.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

#include "media/track.h"

namespace kirari::media {

inline constexpr std::array<Rational, 10> kStandardRates = {{{24000, 1001},
                                                             {24, 1},
                                                             {25, 1},
                                                             {30000, 1001},
                                                             {30, 1},
                                                             {50, 1},
                                                             {60000, 1001},
                                                             {60, 1},
                                                             {120000, 1001},
                                                             {120, 1}}};

constexpr bool is_standard_rate(Rational rate) {
  return std::ranges::find(kStandardRates, rate) != kStandardRates.end();
}

// The standard rate closest to `rate` within 0.1%, otherwise `rate` as is. An MPEG-TS returns an estimated
// average (2997/100, 29970/1000, 23.9761) that does not equal the exact rational 30000/1001: without this
// step, neither telecine nor the interpolation levels would recognize it.
constexpr Rational standard_frame_rate(Rational rate) {
  if (rate.num <= 0 || rate.den <= 0) return rate;
  // Relative difference |r - s| / s in millionths, computed in integers (r = n/d, s = a/b).
  const auto relative_gap_ppm = [&](Rational s) {
    const std::int64_t lhs = std::int64_t{rate.num} * s.den;  // r * (d*b)
    const std::int64_t rhs = std::int64_t{s.num} * rate.den;  // s * (d*b)
    const std::int64_t gap = lhs > rhs ? lhs - rhs : rhs - lhs;
    // Beyond rhs / 999 the gap exceeds 0.1% anyway; below, gap * 10^6 stays far from the int64 limit, which a
    // forged rate (1/2147483647) overflowed before.
    if (gap > rhs / 999) return std::numeric_limits<std::int64_t>::max();
    return gap * 1'000'000 / rhs;
  };
  Rational best = rate;
  std::int64_t best_gap = 1'001;  // 0.1%: beyond, the rate stays as is
  for (const Rational s : kStandardRates) {
    const std::int64_t gap = relative_gap_ppm(s);
    if (gap < best_gap) {
      best_gap = gap;
      best = s;
    }
  }
  return best;
}

// What a track says of its rate: the average of its file, the rate its codec writes in the stream, and the
// lowest one that holds all its instants. 0/0 or 0/1: not said.
struct SaidRates {
  Rational average;
  Rational coded;
  Rational base;
};

// The rate of a track. A file that counts in milliseconds (an MKV remuxed from a list of timestamps, or
// without a default duration) rounds the duration of its images: 42 ms is 23.81 fps and 33 ms is 30.3, which
// neither interpolation nor telecine takes for an anime's. The stream then says the rate, or the rounding
// itself does.
constexpr Rational track_frame_rate(const SaidRates& said) {
  const auto known = [](Rational rate) { return rate.num > 0 && rate.den > 0; };
  if (!known(said.average)) return known(said.base) ? standard_frame_rate(said.base) : Rational{};
  const Rational average = standard_frame_rate(said.average);
  const Rational coded = standard_frame_rate(said.coded);
  constexpr double kMs = 1000.0;
  const auto image_ms = [](Rational rate) { return kMs * rate.den / rate.num; };
  const double averaged_ms = image_ms(average);
  // FFmpeg counts twice the images of an H.264 stream copied into an AVI. Twice a usual rate can be one too
  // (25 and 50): the stream must then say the same rate as the instants.
  if (const Rational base = standard_frame_rate(said.base); is_standard_rate(base)) {
    const double gap = 2.0 * averaged_ms / image_ms(base) - 1.0;
    if (gap > -1e-3 && gap < 1e-3 && (coded == base || !is_standard_rate(average))) return base;
  }
  if (is_standard_rate(average)) return average;
  if (is_standard_rate(coded)) {
    const double gap_ms = averaged_ms - image_ms(coded);
    if (gap_ms > -1.0 && gap_ms < 1.0) return coded;
  }
  // The first standard rate whose duration is rounded to that one: 23.976 before 24, 29.97 before 30.
  for (const Rational rate : kStandardRates) {
    const double rounded_ms = static_cast<int>(image_ms(rate) + 0.5);
    const double gap_ms = averaged_ms - rounded_ms;
    if (gap_ms > -1e-6 && gap_ms < 1e-6) return rate;
  }
  return average;
}

}  // namespace kirari::media
