// The chain according to the source: interpolation only runs at an anime frame rate, Anime4K on an SDR
// source. The two other source rules live elsewhere: no grade on a source that is already HDR
// (render::decide_grade), output never above 4K (chain_work_size, work_size.h).
#pragma once

#include <concepts>

#include "chain/plan/anime4k_choice.h"
#include "chain/plan/chain_settings.h"

namespace kirari::app::play {

// Anime frame rates: from 23.976 (most series and films) to 30 (NTSC, telecine). The whole range, since an
// episode that mixes 23.976 and 29.97 has an average in between. Another frame rate (50, 59.94, 60: game,
// live capture, already interpolated video; 12 or 15: clip or GIF) is not interpolated: RIFE would invent
// frames between frames that are not missing any.
inline constexpr double kSlowestAnimeRate = 24000.0 / 1001.0;
inline constexpr double kFastestAnimeRate = 30.0;
// The relative gap tolerated past both ends: an average read from an MKV (23.975, 30.01) stays recognized.
inline constexpr double kAnimeRateTolerance = 0.005;

// True: the source is at an anime frame rate, or its frame rate is unknown (0: nothing changes for it).
inline bool anime_rate(double fps) {
  if (!(fps > 0.0)) return true;
  return fps >= kSlowestAnimeRate * (1.0 - kAnimeRateTolerance) &&
         fps <= kFastestAnimeRate * (1.0 + kAnimeRateTolerance);
}

// Interpolation asked for and turned off for this source: its frame rate is not an anime's.
inline bool motion_off_for_rate(const ChainSettings& s, double fps) {
  return s.rife_factor >= 2 && !anime_rate(fps);
}

// NeuFlow estimates GMFSS's motion for an image of this size. Beyond these pixels the network itself, in
// FP32, finds motions wrong by over a hundred pixels (docs/cuda-kernels.md, "GMFSS's networks").
inline constexpr int kNeuflowMostPixels = 2560 * 1080;
constexpr bool neuflow_fits(int width, int height) {
  return width * height <= kNeuflowMostPixels;
}

// Anime4K asked for on an HDR source, which it does not upscale: its networks learned on SDR
// (screen/placebo_screen.cpp).
inline bool anime4k_off_for_hdr(const ChainSettings& s, bool source_hdr) {
  return source_hdr && s.upscale && anime4k_size(s.model).has_value();
}

// The settings with the upscaling this source really gets. To be used for any reading of the working size:
// reduced for a ×2 that does not come, the source would lose its detail for nothing (chain_work_size).
template <std::derived_from<ChainSettings> Settings>
Settings fit_upscaling(Settings s, bool source_hdr) {
  if (anime4k_off_for_hdr(s, source_hdr)) s.upscale = false;
  return s;
}

}  // namespace kirari::app::play
