// The queue of rendered subtitles; the contract is in subtitle_queue.h.
#include "app/play/session/subtitle_queue.h"

#include <algorithm>
#include <utility>

#include "core/frame.h"

namespace kirari::app::play {
namespace {

// The same image and the same neighbouring lines: the next line is often learnt while nothing changes on
// screen, and Ctrl+arrows read it from the kept answer.
bool same_answer(const subs::SubtitleFrame& a, const subs::SubtitleFrame& b) {
  if (a.previous_line_us != b.previous_line_us || a.next_line_us != b.next_line_us) return false;
  const bool drawn_a = a.atlas && !a.rects.empty();
  const bool drawn_b = b.atlas && !b.rects.empty();
  if (drawn_a != drawn_b) return false;
  if (!drawn_a) return true;  // nothing to draw, on either side
  // The lift of the dialogue counts too. An answer requested again with the bar is the same image for libass
  // (\pos sign), but the display shifts the one rendered without the lift: throwing it away would serve the
  // wrong one.
  return a.atlas->generation == b.atlas->generation && a.width == b.width && a.height == b.height &&
         a.line_lift == b.line_lift && a.rects == b.rects;
}

}  // namespace

void SubtitleQueue::push(subs::SubtitleFrame&& frame, std::int64_t shown_pts) {
  // subs answers in the order of the requests; a late answer still goes to its place.
  auto at = std::upper_bound(frames_.begin(), frames_.end(), frame.pts_us,
                             [](std::int64_t pts, const subs::SubtitleFrame& f) { return pts < f.pts_us; });
  // The same instant asked again (the next change of the track, named by every frame ahead): for_pts would
  // never return the earlier answer.
  if (at != frames_.begin() && (at - 1)->pts_us == frame.pts_us) at = frames_.erase(at - 1);
  // The same subtitles as the previous answer: it already serves this pts (the last one with pts <= pts). An
  // identical answer after it becomes useless, this one covers it. The kept answers thus count subtitle
  // changes, not ring frames.
  if (at != frames_.begin() && same_answer(*(at - 1), frame)) {
    if (shown_pts != kNoPts) forget_before(shown_pts);
    return;
  }
  if (at != frames_.end() && same_answer(*at, frame)) at = frames_.erase(at);
  frames_.insert(at, std::move(frame));
  if (shown_pts != kNoPts) forget_before(shown_pts);
  while (frames_.size() + (held_ ? 1 : 0) > capacity_) frames_.pop_back();
}

const subs::SubtitleFrame* SubtitleQueue::for_pts(std::int64_t pts) {
  if (pts == kNoPts) return nullptr;
  forget_before(pts);
  if (frames_.empty() || frames_.front().pts_us > pts) return nullptr;
  return &frames_.front();
}

void SubtitleQueue::hold(std::int64_t pts) {
  held_.reset();
  if (for_pts(pts) != nullptr) held_ = std::move(frames_.front());
  frames_.clear();
}

void SubtitleQueue::drop_after(std::int64_t pts) {
  if (pts == kNoPts) return frames_.clear();
  while (!frames_.empty() && frames_.back().pts_us > pts) frames_.pop_back();
}

void SubtitleQueue::forget_before(std::int64_t pts) {
  // Keeps the last answer with pts <= pts (the frame's) and everything after it.
  while (frames_.size() > 1 && frames_[1].pts_us <= pts) frames_.pop_front();
}

}  // namespace kirari::app::play
