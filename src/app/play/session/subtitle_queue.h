// Subtitle images already rendered by subs, waiting for the video frame they dress.
//
// Rule: subtitles are composed on EACH presentation, at the clock instant when it appears
// (Session::subtitle_time), never before the shown frame: a line appears at its time even between two frames.
// A given instant takes the last answer with a lower or equal pts; the answer the frame on screen needs is
// never thrown away because others, further ahead, have arrived. When room runs out, it is the answer
// furthest ahead that goes: its frame will take the previous one, never a frame without subtitles. Nothing
// asks for it again, so the capacity covers the whole ring (kMaxKeptSubtitles): with less, a sign that moves
// at every frame lags behind the picture.
//
// Throwing away the oldest one would make the subtitles flicker: with 3 kept answers and 4 slots in the ring
// (the frame on screen plus 3 ahead), the 3 answers ahead would chase out the one of the displayed frame,
// which would lose its subtitles until the next frame.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>

#include "subs/subtitle_frame.h"

namespace kirari::app::play {

class SubtitleQueue {
 public:
  explicit SubtitleQueue(std::size_t capacity) : capacity_(capacity) {}

  // An answer from subs of the current epoch; shown_pts is the pts of the frame on screen (kNoPts if there is
  // none yet).
  void push(subs::SubtitleFrame&& frame, std::int64_t shown_pts);
  // Subtitles of the frame with the given pts: the last answer with pts <= pts, or nullptr. Forgets older
  // answers, which will no longer be used.
  const subs::SubtitleFrame* for_pts(std::int64_t pts);
  void clear() { frames_.clear(); }
  // Forgets the answers after pts (requested with settings that changed since); kNoPts: all of them.
  void drop_after(std::int64_t pts);
  std::size_t size() const { return frames_.size(); }

 private:
  void forget_before(std::int64_t pts);

  std::size_t capacity_;
  std::deque<subs::SubtitleFrame> frames_;  // increasing pts
};

}  // namespace kirari::app::play
