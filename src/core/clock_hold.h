// When to ask a card for its steady high clock during playback. Pure: the player passes instants (µs, host
// clock) and readings.
//
// A card's governor follows an average load. Interpolation loads it in bursts, one pair at a time, with
// nothing during held drawings: an R9700 (amdgpu, "auto") leaves 2.8 GHz after ten seconds of playback and
// stays around 1.7, GMFSS then going from 110 frames per second to 40-70, where the clock held at 2.2 GHz
// gives 97 in motion against 68 over the same minute. Held all the time, that clock takes 149 W on held
// drawings instead of 52.
//
// So it is asked for only when three things last: frames are in motion, the rate is bounded by the card (not
// by the screen), and the clock is below the one that would be held. And it is given back after a moment: a
// governor set free often goes at once above the clock held, to 2.7 GHz, for seconds. When it falls again
// within kSteadyUs, the next hold is twice as long.
#pragma once

#include <algorithm>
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
  static constexpr std::int64_t kConfirmUs = 200'000;
  static constexpr std::int64_t kHoldUs = 300'000;  // the first one, up to kLongestUs
  static constexpr std::int64_t kLongestUs = 8 * kHoldUs;
  static constexpr std::int64_t kSteadyUs = 1'000'000;
  static constexpr std::int64_t kCalmUs = 700'000;
  static constexpr unsigned kLowPct = 95;  // of held_mhz: under it, the hold would raise the clock

  // Whether the clock is to be held after this reading.
  bool read(std::int64_t now_us, const ClockReading& r) {
    if (r.moving) moved_us_ = now_us;
    if (held_since_us_ != kNever) {
      if (now_us - held_since_us_ < hold_us_) return true;
      held_since_us_ = kNever;
      freed_us_ = now_us;
      return false;
    }
    const bool calm = moved_us_ == kNever || now_us - moved_us_ >= kCalmUs;
    if (calm || !r.short_of || r.clock_mhz * 100U >= r.held_mhz * kLowPct) {
      low_since_us_ = kNever;
      return false;
    }
    if (low_since_us_ == kNever) low_since_us_ = now_us;
    if (now_us - low_since_us_ < kConfirmUs) return false;
    const bool fell_again = freed_us_ != kNever && low_since_us_ - freed_us_ < kSteadyUs;
    hold_us_ = fell_again ? std::min(2 * hold_us_, kLongestUs) : kHoldUs;
    low_since_us_ = kNever;
    held_since_us_ = now_us;
    return true;
  }

 private:
  static constexpr std::int64_t kNever = INT64_MIN;
  std::int64_t moved_us_ = kNever;
  std::int64_t low_since_us_ = kNever;
  std::int64_t held_since_us_ = kNever;  // kNever: not held
  std::int64_t freed_us_ = kNever;       // the end of the last hold
  std::int64_t hold_us_ = kHoldUs;
};

}  // namespace kirari::core
