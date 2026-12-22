// "Turn off interpolation if the card cannot keep up" (PlaySettings::auto_off). Pure: the player gives
// instants (µs, host clock) and the GPU thread's counters, no clock is ever read here.
//
// In Fast mode, a late RIFE already leaves the original frame on screen: the service gap only leaves the pair
// its source (core/free_grid.h, starved pair), and the interpolated frame comes back as soon as RIFE keeps up
// again. What playback must not do is keep RIFE running when it no longer produces anything: the card works
// for nothing and SPAN suffers. MotionWatch sees it: when RIFE no longer produces at least one interpolated
// frame per pair of the source for kCutWindows seconds in a row, interpolation is to be turned off.
//
// - The threshold follows the source's frame rate: one pair due per pair of sources that moves. A scene cut
//   or a held drawing are not interpolated on purpose; they are not due (OutputGrid::account).
// - Seeks, (re)loads, pauses and hidden windows do not count: neither lateness nor catching up, and kSettleUs
//   more after them, the time for the queue to fill and the engines to start again.
// - A second too poor in due pairs (fewer than kMinOwed, an almost still shot) does not count either.
//
// The cut-off only holds for the open chain (MotionGuard, one per run_chain): the next video, "Retry" or
// another interpolation choice in the settings bring it back. Nothing is locked.
#pragma once

#include <optional>

#include "app/play/settings/settings.h"
#include "chain/run/motion_tally.h"
#include "core/auto_limits.h"

namespace kirari::app::play {

// What, in the settings, decides interpolation in playback: the cut-off holds as long as it does not change.
struct InterpolationChoice {
  int rife_factor = 0;
  int rife_factor_den = 1;
  int auto_cap = 0;
  bool rife_auto = false;
  bool auto_off = false;
  bool keep_poses = false;
  bool strong_middle = false;
  friend bool operator==(const InterpolationChoice&, const InterpolationChoice&) = default;
};

inline InterpolationChoice interpolation_choice(const PlaySettings& s) {
  return {.rife_factor = s.rife_factor,
          .rife_factor_den = s.rife_factor_den,
          .auto_cap = s.auto_cap,
          .rife_auto = s.rife_auto,
          .auto_off = s.auto_off,
          .keep_poses = poses_kept(s),
          .strong_middle = poses_kept(s) && s.strong_middle};
}

// The refresh rate Fast mode takes for a screen that gives none.
inline constexpr double kUnknownDisplayHz = 60.0;

// Can the screen, or the chosen ceiling (cap, in fps; 0: none), show one interpolated frame per pair? Under
// twice the source it cannot, and an interpolation that does not come out says nothing about the card.
inline bool room_for_motion(double display_hz, int cap, double source_fps) {
  return core::auto_limit_hz(display_hz > 0.0 ? display_hz : kUnknownDisplayHz, cap) >= 2.0 * source_fps;
}

struct Chain;

// run_chain's guard (motion_cut.cpp): MotionWatch on the chain's counters, the cut-off and its return.
class MotionGuard {
 public:
  // True as long as interpolation is turned off; another interpolation choice in the settings brings it back
  // (the chain's multiplier then returns to the settings'). Called by apply_auto.
  bool held(Chain& chain);
  // A round of the loop that reads the screen again; nothing is counted without `room` (room_for_motion).
  // True when interpolation has just been turned off: up to run_chain to call apply_auto again.
  bool watch(Chain& chain, bool room, std::int64_t now_us);

 private:
  // GMFSS that does not hold the frame rate (gmfss_watch_): one message per video, the choice kept.
  void watch_gmfss(Chain& chain, bool counting, std::int64_t now_us);
  MotionWatch watch_;
  std::optional<InterpolationChoice> cut_;
  MotionWatch gmfss_watch_;
  bool gmfss_told_ = false;
};

}  // namespace kirari::app::play
