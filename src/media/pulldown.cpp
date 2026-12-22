// Soft telecine (pulldown.h): even instants.
#include "media/pulldown.h"

namespace kirari::media {
namespace {

// How far an instant may fall from the one expected: a millisecond of Matroska at each end, and less than
// half of what separates two fields from two and a half (8.3 ms).
constexpr std::int64_t kToleranceUs = 4'000;

bool near(std::int64_t a, std::int64_t b) {
  return time_distance(a, b) <= static_cast<std::uint64_t>(kToleranceUs);
}

}  // namespace

bool repeats_field(const AVFrame& frame) {
  return frame.repeat_pict == 1 && (frame.flags & AV_FRAME_FLAG_INTERLACED) == 0;
}

PulldownClock::PulldownClock(const TrackInfo& track) {
  const std::int64_t num = track.frame_rate.num, den = track.frame_rate.den;
  const bool film = num * 1001 == den * 24000;
  in_fields_ = track.inverse_telecine || track.soft_telecine || num * 1001 == den * 30000;
  ntsc_ = in_fields_ || film;
}

void PulldownClock::time(AVFrame& frame) {
  const std::int64_t at_us = frame.best_effort_timestamp;
  if (!ntsc_ || at_us == AV_NOPTS_VALUE) return;
  frame.pts = at_us;
  const bool repeats = repeats_field(frame);
  if (last_us_ != kNoPts && at_us > last_us_) {
    const std::int64_t gap_us = at_us - last_us_;
    if (near(gap_us, ntsc_fields_us(last_fields_)))
      in_fields_ = true;
    else if (near(gap_us, ntsc_fields_us(5) / 2))
      in_fields_ = false;
  }
  last_us_ = at_us;
  last_fields_ = repeats ? 3 : 2;
  if (repeats && in_fields_) frame.best_effort_timestamp = add_saturated(at_us, kPulldownShiftUs);
}

void PulldownClock::jump() {
  last_us_ = kNoPts;
}

}  // namespace kirari::media
