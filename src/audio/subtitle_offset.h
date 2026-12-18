// The offset that aligns subtitles on an audio's speech (ffsubsync's method, MIT: each offset is scored by
// the speech that falls during the lines; the best wins), to 10 ms over the whole range; the voice score
// smoothed over 400 ms (speech.h) makes it reliable to a few hundredths. An offset only: a drift (subtitles
// made for another rate) is not corrected.
//
// Sharpness is judged against chance: the same lines scattered randomly in the file, searched the same way,
// must not approach the score found. The ratio of the two peaks (best offset against the best of any other
// place) was not enough: measured on Sintel, randomly scattered lines reached it more often than the real
// ones.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <stop_token>
#include <vector>

namespace kirari::audio {

struct CueSpan {
  std::int64_t start_us = 0;
  std::int64_t end_us = 0;
};

struct OffsetFound {
  std::int64_t offset_us = 0;  // to add to the subtitles: positive, they come later
  double strength = 0.0;       // the score found on the best of the randomly scattered lines
};

// An alignment less sharp than this is refused: chance gets close to it, nothing is certain.
inline constexpr double kOffsetMinStrength = 1.3;

// voice: one score per kSpeechFrameUs frame (speech.h). Nothing if no line overlaps the audio, if the
// alignment is not sharp (kOffsetMinStrength) or if stop is requested (checked at each offset tried: closing
// the menu does not wait for the end of the computation).
std::optional<OffsetFound> best_offset(std::span<const float> voice, std::span<const CueSpan> cues,
                                       std::int64_t max_shift_us, const std::stop_token& stop = {});

}  // namespace kirari::audio
