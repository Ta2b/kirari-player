// The subtitles of the frame on screen: the target of the requests to subs, the request redone when their
// placement changes or when a line arrives after the answer.
#include <algorithm>
#include <optional>

#include "app/play/session/session.h"
#include "app/play/ui/controls.h"

namespace kirari::app::play {

subs::RenderTarget Session::subtitle_target(OutputSize size) {
  placed_size_ = size;
  return {.width = size.width,
          .height = size.height,
          .video_width = config_.video_width,
          .video_height = config_.video_height,
          .sample_aspect = config_.video_sar,
          .video_matrix = config_.video_matrix,
          .font_scale = config_.subtitle_scale,
          .line_lift = line_lift_};
}

// The kept answers are at the old placement: the frame on screen requests its own again, while paused too
// (otherwise a line stays stretched at the old size, or under the bar, until playback resumes); the following
// frames are requested at the new one.
void Session::place_subtitles(const UiFrame& ui) {
  const OutputSize size = screen_.size();
  if (!config_.subtitles || size.width <= 0 || size.height <= 0) return;
  const float lift = line_lift(ui.draw != nullptr ? ui.bottom : 0, size.height);
  if (lift == line_lift_ && (size == placed_size_ || placed_size_ == OutputSize{})) return;
  line_lift_ = lift;
  placed_size_ = size;  // a single request per change, even if it must wait for an answer
  if (current_) request_subtitles(*current_);
}

// The track is read while its images are already being requested (a jump, a negative delay): a line that
// comes after the answer is drawn by the next frames during playback, but by none while paused.
void Session::note_outdated_subtitles() {
  const RingFrame* newest = newest_frame();
  if (newest == nullptr) return;  // about an answer from before a seek
  outdated_until_us_ = std::max(newest->pts_us, subtitle_pts_.value_or(newest->pts_us));
  renewed_us_ = kNoPts;
}

void Session::renew_outdated_subtitles() {
  if (!outdated_until_us_ || !config_.subtitles || prerolling_ || !current_) return;
  RingFrame at = *current_;
  if (held_subtitle_pts_) at.pts_us = *held_subtitle_pts_;
  if (at.pts_us > *outdated_until_us_) return outdated_until_us_.reset();
  if (!paused_ || at.pts_us == renewed_us_) return;
  if (subtitle_requests_ > 0) return;  // one at a time, however many lines arrive
  subtitles_.drop_after(at.pts_us);    // the ring's answers miss the line too
  request_subtitles(at);
  if (subtitle_requests_ > 0) renewed_us_ = at.pts_us;  // refused (mailbox full): at the next round
}

}  // namespace kirari::app::play
