// A track's rate brought back to a usual broadcast rate.
#pragma once

#include <array>
#include <cstdint>
#include <limits>

#include "media/track.h"

namespace kirari::media {

// The standard rate closest to `rate` within 0.1%, otherwise `rate` as is. An MPEG-TS or an MKV without a
// default duration returns an estimated average (2997/100, 29970/1000, 23.9761) that does not equal the exact
// rational 30000/1001: without this step, neither telecine nor the interpolation levels would recognize it.
constexpr Rational standard_frame_rate(Rational rate) {
  if (rate.num <= 0 || rate.den <= 0) return rate;
  constexpr std::array<Rational, 10> kStandard = {{{24000, 1001},
                                                   {24, 1},
                                                   {25, 1},
                                                   {30000, 1001},
                                                   {30, 1},
                                                   {50, 1},
                                                   {60000, 1001},
                                                   {60, 1},
                                                   {120000, 1001},
                                                   {120, 1}}};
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
  for (const Rational s : kStandard) {
    const std::int64_t gap = relative_gap_ppm(s);
    if (gap < best_gap) {
      best_gap = gap;
      best = s;
    }
  }
  return best;
}

}  // namespace kirari::media
