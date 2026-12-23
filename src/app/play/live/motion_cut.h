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
// The cut-off holds for the video (MotionMemory), through the reopenings of its chain: waking from sleep,
// another screen or a setting that reloads would otherwise bring back an interpolation this card did not
// hold, for ten seconds of stutter and the same warning. The next video, "Retry", another engine, a
// calibration, or a setting that changes interpolation or the load it shares the card with bring it back.
// Nothing is locked.
#pragma once

#include <optional>
#include <string>

#include "app/play/i18n/i18n.h"
#include "app/play/settings/settings.h"
#include "chain/plan/chain_shape.h"
#include "chain/run/motion_tally.h"
#include "core/auto_limits.h"

namespace kirari::app::play {

// What, in the settings, decides interpolation in playback and the load of the chain around it: the cut-off
// holds as long as it does not change.
struct InterpolationChoice {
  int rife_factor = 0;
  int rife_factor_den = 1;
  int auto_cap = 0;
  bool rife_auto = false;
  bool auto_off = false;
  bool keep_poses = false;
  bool strong_middle = false;
  // What only a reopening changes: the motion engine, and the networks it shares the card with. A model that
  // does not run (upscaling or stabilization off) is left at its default, its choice changes nothing.
  OpenedChain::Loaded engine;
  bool upscale = false;
  bool restore_lines = false;
  int work_height = 0;
  std::string span_model;
  PrecisionTier span_precision = PrecisionTier::Balanced;
  bool stabilized = false;
  bool stabilized_full = false;
  bool kernel_check = false;  // under Vulkan, another cost per frame (docs/engines.md)
  friend bool operator==(const InterpolationChoice&, const InterpolationChoice&) = default;
};

inline InterpolationChoice interpolation_choice(const PlaySettings& s) {
  const bool stabilized = s.temporal_fix != TemporalFix::Off;
  return {.rife_factor = s.rife_factor,
          .rife_factor_den = s.rife_factor_den,
          .auto_cap = s.auto_cap,
          .rife_auto = s.rife_auto,
          .auto_off = s.auto_off,
          .keep_poses = poses_kept(s),
          .strong_middle = poses_kept(s) && s.strong_middle,
          .engine = loaded_by(s),
          .upscale = s.upscale,
          .restore_lines = s.upscale && s.restore_lines,
          .work_height = s.upscale ? s.work_height : 0,
          .span_model = s.upscale ? s.model : std::string(),
          .span_precision = s.upscale ? s.span_precision : PrecisionTier::Balanced,
          .stabilized = stabilized,
          .stabilized_full = stabilized && s.temporal_fix_full,
          .kernel_check = s.kernel_check};
}

// The refresh rate Fast mode takes for a screen that gives none.
inline constexpr double kUnknownDisplayHz = 60.0;

// Can the screen, or the chosen ceiling (cap, in fps; 0: none), show one interpolated frame per pair? Under
// twice the source it cannot, and an interpolation that does not come out says nothing about the card.
inline bool room_for_motion(double display_hz, int cap, double source_fps) {
  return core::auto_limit_hz(display_hz > 0.0 ? display_hz : kUnknownDisplayHz, cap) >= 2.0 * source_fps;
}

struct Chain;

// What the guard keeps from one opening of a video's chain to the next (Player::motion).
struct MotionMemory {
  std::optional<InterpolationChoice> cut;  // interpolation turned off, under this choice
  bool gmfss_told = false;                 // MotionGuard::watch_gmfss has spoken
};

// The cut-off still holds under these settings.
inline bool cut_holds(const MotionMemory& memory, const PlaySettings& running) {
  return memory.cut && *memory.cut == interpolation_choice(running);
}
// What the screen says of the cut-off: it names GMFSS only when GMFSS is what ran.
i18n::Translated cut_notice(const OpenedChain& opened);

// run_chain's guard (motion_cut.cpp): MotionWatch on the chain's counters, the cut-off and its return.
class MotionGuard {
 public:
  explicit MotionGuard(MotionMemory& memory) : memory_(memory) {}
  // True as long as interpolation is turned off; another interpolation choice in the settings, or a cut-off
  // forgotten (Ctrl+I), brings it back (the chain's multiplier then returns to the settings'). Called by
  // apply_auto.
  bool held(Chain& chain);
  // A round of the loop that reads the screen again; nothing is counted without `room` (room_for_motion).
  // True when interpolation has just been turned off: up to run_chain to call apply_auto again.
  bool watch(Chain& chain, bool room, std::int64_t now_us);

 private:
  // Interpolation off in this chain, which plays SPAN alone, and the panel says so.
  void turn_off(Chain& chain);
  // GMFSS that does not hold the frame rate (gmfss_watch_): one message per video, the choice kept.
  void watch_gmfss(Chain& chain, bool counting, std::int64_t now_us);
  MotionMemory& memory_;
  bool off_ = false;  // turn_off was applied to this chain, not only to an earlier one
  MotionWatch watch_;
  MotionWatch gmfss_watch_;
};

}  // namespace kirari::app::play
