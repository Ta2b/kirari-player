// Fast mode interpolation counters (LiveSettings::motion_tally) and their second-by-second reading
// (MotionWatch): the rule of "Turn off interpolation if the card cannot keep up" (motion_cut.h, player side).
// Pure: the player gives instants (µs, host clock) and the GPU thread's counters, never a clock read here.
#pragma once

#include <cstdint>

namespace kirari::app::play {

// The GPU thread's counters (LiveSettings::motion_tally), accumulated since the chain was opened.
struct MotionTally {
  std::uint64_t owed = 0;  // Fast mode pairs that were to carry at least one interpolated frame
  std::uint64_t made = 0;  // interpolated frames these pairs carried, those dropped for being late excluded
  std::uint64_t restarts = 0;  // seeks, epoch jumps, (re)loads seen by the GPU thread
};

class MotionWatch {
 public:
  static constexpr std::int64_t kWindowUs = 1'000'000;
  static constexpr int kCutWindows = 10;  // about 10 s in a row
  static constexpr std::int64_t kSettleUs = 2'000'000;
  static constexpr std::uint64_t kMinOwed = 3;

  // A reading, at each round of the loop that reads the display back. `counting`: Fast mode runs, playback
  // advances and the window is visible. True at the reading that completes the last late second:
  // interpolation is to be turned off.
  bool note(std::int64_t now_us, const MotionTally& tally, bool counting) {
    const MotionTally before = seen_;
    seen_ = tally;
    if (!started_ || !counting || tally.restarts != before.restarts) {
      started_ = true;
      settle(now_us);
      return false;
    }
    if (now_us < settled_until_us_) {
      open_window(now_us);
      return false;
    }
    owed_ += tally.owed - before.owed;
    made_ += tally.made - before.made;
    if (now_us - window_us_ < kWindowUs) return false;
    if (owed_ >= kMinOwed) behind_ = made_ < owed_ ? behind_ + 1 : 0;  // too few pairs: no verdict
    open_window(now_us);
    return behind_ >= kCutWindows;
  }
  // The consecutive seconds where RIFE did not hold one interpolated frame per pair.
  int behind() const { return behind_; }
  void reset() { *this = MotionWatch{}; }

 private:
  void settle(std::int64_t now_us) {
    settled_until_us_ = now_us + kSettleUs;
    open_window(now_us);
  }
  void open_window(std::int64_t now_us) {
    window_us_ = now_us;
    owed_ = 0;
    made_ = 0;
  }

  bool started_ = false;
  MotionTally seen_;
  std::int64_t window_us_ = 0;
  std::int64_t settled_until_us_ = 0;
  std::uint64_t owed_ = 0;
  std::uint64_t made_ = 0;
  int behind_ = 0;
};

}  // namespace kirari::app::play
