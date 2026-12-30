// When to ask a card for its steady high clock during playback. Pure: the player passes instants (µs, host
// clock) and readings.
//
// A card's governor follows an average load. Interpolation loads it in bursts, one pair at a time, with
// nothing during held drawings: an R9700 (amdgpu, "auto") leaves 2.8 GHz after ten seconds of playback and
// stays around 1.7, GMFSS then going from 110 frames per second to 40-70, where the clock held at 2.2 GHz
// gives 97 in motion against 68 over the same minute. Held all the time, that clock takes 149 W on held
// drawings instead of 52.
//
// So it is asked for only when three things last: frames are in motion, the rate is bounded by the
// card (not by the screen), and the clock is below the one that would be held. Once held, it stays until the
// motion stops for kCalmUs: letting it go because the rate is now good would lose that rate again.
#pragma once

#include <cstdint>

namespace kirari::core {

struct ClockReading {
  bool moving = false;    // an interpolated frame in motion was shown since the last reading
  bool short_of = false;  // the card bounds the rate, not the screen
  unsigned clock_mhz = 0;
  unsigned held_mhz = 0;  // the clock that the hold would give; 0: unknown, never held
};

class ClockHold {
 public:
  // let_go_us > 0: a hold ends after that long, and comes back if the clock falls again.
  explicit ClockHold(std::int64_t let_go_us = 0) : let_go_us_(let_go_us) {}
  static constexpr std::int64_t kConfirmUs = 200'000;
  // The first time: a card that has just been loaded takes about a second to raise its clock, then goes above
  // the one held (the same R9700: 2.5 GHz over the first ten seconds, against 2.2 when held from the start).
  static constexpr std::int64_t kFirstConfirmUs = 1'500'000;
  static constexpr std::int64_t kCalmUs = 700'000;
  static constexpr unsigned kLowPct = 95;  // of held_mhz: under it, the hold would raise the clock

  // Whether the clock is to be held after this reading.
  bool read(std::int64_t now_us, const ClockReading& r) {
    if (r.moving) moved_us_ = now_us;
    const bool calm = moved_us_ == kNever || now_us - moved_us_ >= kCalmUs;
    if (held_) {
      if (calm || (let_go_us_ > 0 && now_us - held_since_us_ >= let_go_us_)) held_ = false;
      low_since_us_ = kNever;
      return held_;
    }
    if (calm || !r.short_of || r.clock_mhz * 100U >= r.held_mhz * kLowPct) {
      low_since_us_ = kNever;
      return false;
    }
    if (low_since_us_ == kNever) low_since_us_ = now_us;
    if (now_us - low_since_us_ < (was_held_ || let_go_us_ > 0 ? kConfirmUs : kFirstConfirmUs)) return false;
    low_since_us_ = kNever;
    held_ = was_held_ = true;
    held_since_us_ = now_us;
    return true;
  }

 private:
  static constexpr std::int64_t kNever = INT64_MIN;
  std::int64_t let_go_us_ = 0;
  std::int64_t held_since_us_ = 0;
  std::int64_t moved_us_ = kNever;
  std::int64_t low_since_us_ = kNever;
  bool held_ = false;
  bool was_held_ = false;
};

}  // namespace kirari::core
