// Where the clock goes when the timestamps of a file jump: a spliced recording, a damaged cluster, a hole in
// a download. The picture and the sound then stop together and start again together, further on. One of the
// two alone says nothing: an image held for long has its sound, and a long silence its images. Pure, part of
// core_types.
//
// Timestamps that go back, two recordings joined by a plain copy, are not followed: the second one plays
// after a short hold when the sound leads, and runs past without sound when the screen does. Searching the
// packets for such a place cut ordinary files: with B-frames at a variable rate or several edits in an MP4,
// the decoding dates and the durations contradict each other in the same way, and an image lost there is
// worse.
#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>

#include "core/frame.h"
#include "core/saturated.h"

namespace kirari::core {

// The longest gap played as it is; beyond it, an intended jump that the clock follows.
inline constexpr std::int64_t kMaxPlayedGapUs = 10'000'000;
// How far from the end of the picture the sound may stop and still take part in the same jump: a splice cuts
// the packets of a transport stream, where the picture runs up to a second ahead of its sound.
inline constexpr std::int64_t kJumpTogetherUs = 2'000'000;

constexpr bool jumps(std::int64_t from_us, std::int64_t to_us) {
  return to_us > from_us && time_distance(from_us, to_us) > static_cast<std::uint64_t>(kMaxPlayedGapUs);
}

// The end of the last sound before a jump, and the start of the first one after it. from_us is kNoPts for the
// first sound after an opening or a seek: a target in the middle of the gap leaves nothing before it.
struct SoundJump {
  std::int64_t from_us = kNoPts;
  std::int64_t to_us = 0;
};

// The media time where the clock starts again, that of the first picture or sound after the jump. Nothing
// without a jump, or as long as what comes before it still plays. shown_end_us: when the picture on screen
// ends; next_us: the one that follows.
constexpr std::optional<std::int64_t> clock_after_jump(std::int64_t clock_us, std::int64_t shown_end_us,
                                                       std::int64_t next_us,
                                                       std::span<const SoundJump> sound) {
  for (const SoundJump& jump : sound) {
    const bool together = jump.from_us == kNoPts || time_distance(jump.from_us, shown_end_us) <=
                                                        static_cast<std::uint64_t>(kJumpTogetherUs);
    if (!together) continue;
    const std::int64_t to_us = std::min(next_us, jump.to_us);
    if (clock_us >= std::max(jump.from_us, shown_end_us) && jumps(clock_us, to_us)) return to_us;
  }
  return std::nullopt;
}

}  // namespace kirari::core
