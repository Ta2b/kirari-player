// A source that changes size during playback (RefusalCode::SourceResized): the chain, built for one size,
// reopens at the new one. Here, where playback resumes and when it stops trying. Pure logic: player_after.cpp
// applies it.
#pragma once

#include <algorithm>
#include <cstdint>
#include <deque>

#include "core/frame.h"
#include "core/ring.h"

namespace kirari::app::play {

// Where playback resumes: on the refused frame, `seen`. The position on screen is still that of a frame of
// the old size, which would refuse the new chain in turn; it only holds after a seek the refused frame does
// not know (another epoch). Half a frame in: an exact seek takes the frame visible at its target, and the one
// before the change must not be it, whatever the rounding of the timestamps.
inline std::int64_t resize_resume_us(const DecodedFrame& seen, std::uint32_t epoch,
                                     std::int64_t position_us) {
  if (seen.epoch != epoch || seen.pts_us == kNoPts) return std::max<std::int64_t>(position_us, 0);
  return std::max<std::int64_t>(seen.pts_us, 0) + std::max<std::int64_t>(seen.duration_us, 0) / 2;
}

// The timestamps start over at the change (two files put end to end): the refused frame comes after what is
// on screen and claims to come before. Its instant names a place already played, playback would go round;
// only its place in the file (DecodedFrame::file_pos) leads to what follows. shown_us: the frame on screen,
// kNoPts without one or while a seek is under way.
inline constexpr std::int64_t kStartsOverUs = 1'000'000;
inline bool timestamps_start_over(const DecodedFrame& seen, std::uint32_t epoch, std::int64_t shown_us) {
  return shown_us != kNoPts && seen.epoch == epoch && seen.pts_us != kNoPts &&
         seen.pts_us < shown_us - kStartsOverUs;
}

// A source that changes size 4 times in a minute is refused: the player would only show "Loading". The
// changes met by a seek of the user do not count (player_after.cpp).
inline constexpr std::int64_t kResizeWindowUs = 60'000'000;
inline constexpr std::size_t kResizesRefused = 4;

// One more change at now_us; true: one too many, it is not counted.
inline bool resizes_too_often(std::deque<std::int64_t>& resizes, std::int64_t now_us) {
  while (!resizes.empty() && now_us - resizes.front() > kResizeWindowUs) resizes.pop_front();
  if (resizes.size() >= kResizesRefused) return true;
  resizes.push_back(now_us);
  return false;
}

}  // namespace kirari::app::play
