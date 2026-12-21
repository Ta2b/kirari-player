// The chain according to the source: interpolation only runs at an anime frame rate. The two other source
// rules live elsewhere: no grade on a source that is already HDR (render::decide_grade), output never above
// 4K (chain_work_size, work_size.h).
#pragma once

#include <array>
#include <cmath>

#include "chain/plan/chain_settings.h"

namespace kirari::app::play {

// Anime frame rates: 23.976 and 24 (most series and films), 25 (PAL), 29.97 and 30 (NTSC, telecine). Another
// frame rate (50, 59.94, 60: game, live capture, already interpolated video; 12 or 15: clip or GIF) is not
// interpolated: RIFE would invent frames between frames that are not missing any.
inline constexpr std::array<double, 5> kAnimeRates{24000.0 / 1001.0, 24.0, 25.0, 30000.0 / 1001.0, 30.0};
// The tolerated relative gap: an average frame rate read from an MKV (23.975, 29.971) stays recognized, 25
// and 24 are not confused.
inline constexpr double kAnimeRateTolerance = 0.005;

// True: the source is at an anime frame rate, or its frame rate is unknown (0: nothing changes for it).
inline bool anime_rate(double fps) {
  if (!(fps > 0.0)) return true;
  for (const double rate : kAnimeRates) {
    if (std::abs(fps - rate) <= rate * kAnimeRateTolerance) return true;
  }
  return false;
}

// Interpolation asked for and turned off for this source: its frame rate is not an anime's.
inline bool motion_off_for_rate(const ChainSettings& s, double fps) {
  return s.rife_factor >= 2 && !anime_rate(fps);
}

}  // namespace kirari::app::play
