// The time of a video really played (played_time.h).
#include "app/play/session/played_time.h"

namespace kirari::app::play {
namespace {

constexpr std::int64_t kPlaybackSlackUs = 250'000;

// The playback between two rounds elapsed_us apart. A step forward no longer than the time elapsed (with a
// frame of margin) is playback; a jump (an arrow key, a click on the bar) or a step back is a seek. Nothing
// while either round has no position (kNoPts).
std::int64_t played_step(std::int64_t from_us, std::int64_t to_us, std::int64_t elapsed_us) {
  if (from_us == kNoPts || to_us == kNoPts) return 0;
  const std::int64_t step = to_us - from_us;
  return step > 0 && step <= elapsed_us + kPlaybackSlackUs ? step : 0;
}

}  // namespace

void PlayedTime::follow(std::int64_t now_us, std::int64_t position_us, bool paused) {
  if (position_us == last_position_us_ && !paused) return;
  total_us_ += played_step(last_position_us_, position_us, now_us - last_now_us_);
  pass(now_us, position_us);
}

void PlayedTime::pass(std::int64_t now_us, std::int64_t position_us) {
  last_now_us_ = now_us;
  last_position_us_ = position_us;
}

}  // namespace kirari::app::play
