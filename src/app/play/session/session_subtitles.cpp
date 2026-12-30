// The subtitles of the frame on screen: the target of the requests to subs, the request redone when their
// placement changes or when a line arrives after the answer, and the jump to the neighbouring lines.
#include <algorithm>
#include <optional>

#include "app/play/session/session.h"
#include "app/play/ui/controls.h"

namespace kirari::app::play {

namespace {

int atlas_side(int texture_side) {
  return texture_side > 0 ? std::min(texture_side, subs::kMaxAtlasSide) : subs::kGuaranteedAtlasSide;
}

}  // namespace

ViewerSubtitles viewer_subtitles(const PlaySettings& settings) {
  static_assert(static_cast<float>(limits::kSubtitlePosition.lo) / 100.0F >= subs::kMinLinePosition &&
                static_cast<float>(limits::kSubtitlePosition.hi) / 100.0F <= subs::kMaxLineLift);
  return {.scale = settings.subtitle_scale,
          .position = static_cast<float>(settings.subtitle_position) / 100.0F,
          .style = settings.subtitle_style};
}

subs::RenderTarget Session::subtitle_target(OutputSize size) {
  placed_size_ = size;
  placed_aspect_ = shape_.shown();
  placed_area_ = area_;
  return {.width = size.width,
          .height = size.height,
          .video_width = config_.video_width,
          .video_height = config_.video_height,
          .sample_aspect = placed_aspect_,
          .shown = placed_area_,
          .video_matrix = config_.video_matrix,
          .font_scale = config_.viewer_subtitles.scale,
          .line_lift = line_lift_,
          .line_position = config_.viewer_subtitles.position,
          .style = config_.viewer_subtitles.style,
          .atlas_side = atlas_side(screen_.max_texture_side())};
}

// The kept answers are at the old placement: the frame on screen requests its own again, while paused too
// (otherwise a line stays stretched at the old size, or under the bar, until playback resumes); the following
// frames are requested at the new one.
void Session::place_subtitles(const UiFrame& ui) {
  const OutputSize size = screen_.size();
  if (!config_.subtitles || size.width <= 0 || size.height <= 0) return;
  const float lift = line_lift(ui.draw != nullptr ? ui.bottom : 0, size.height);
  const bool placed = size == placed_size_ && shape_.shown() == placed_aspect_ && area_ == placed_area_;
  if (lift == line_lift_ && (placed || placed_size_ == OutputSize{})) return;
  line_lift_ = lift;
  placed_aspect_ = shape_.shown();
  placed_area_ = area_;
  placed_size_ = size;  // a single request per change, even if it must wait for an answer
  change_asked_us_ = kNoPts;
  if (current_) request_subtitles(content_us(*current_), current_->epoch, current_->between);
}

// The track is read while its images are already being requested (a jump, a negative delay): a line that
// comes after the answer is drawn by the next frames during playback, but by none while paused.
void Session::note_outdated_subtitles() {
  change_asked_us_ = kNoPts;  // the late line may have changes of its own before it
  const RingFrame* newest = newest_frame();
  if (newest == nullptr) return;  // about an answer from before a seek
  const std::int64_t newest_us = content_us(*newest);
  outdated_until_us_ = std::max(newest_us, subtitle_pts_.value_or(newest_us));
  renewed_us_ = kNoPts;
}

void Session::renew_outdated_subtitles() {
  if (!outdated_until_us_ || !config_.subtitles || prerolling_ || !current_) return;
  const std::int64_t at_us = held_subtitle_pts_.value_or(content_us(*current_));
  if (at_us > *outdated_until_us_) return outdated_until_us_.reset();
  if (!paused_ || at_us == renewed_us_) return;
  if (subtitle_requests_ > 0) return;  // one at a time, however many lines arrive
  subtitles_.drop_after(at_us);        // the ring's answers miss the line too
  request_subtitles(at_us, current_->epoch, held_subtitle_pts_ ? std::nullopt : current_->between);
  if (subtitle_requests_ > 0) renewed_us_ = at_us;  // refused (mailbox full): at the next round
}

// Ctrl+arrows. A container's lines arrive with the picture, a second or two ahead: beyond, the next one is
// looked for in the file and the jump follows (retry_pending).
void Session::seek_line(int direction) {
  line_wanted_until_us_.reset();
  if (const auto target = subtitle_line(direction)) {
    // The neighbours from before the jump are no longer valid: a second press waits for the next frame.
    previous_line_us_.reset();
    next_line_us_.reset();
    burst_.reset();  // the next arrow starts from the line
    // An exact seek shows the frame on screen at its target, which starts before the line: aim at the first
    // frame that shows it.
    return seek_to(*target + source_period() - 1, true);
  }
  const std::int64_t shown = subtitle_time(last_tick_us_);
  if (direction < 0 || !config_.subtitles || prerolling_ || shown == kNoPts) return;
  line_wanted_until_us_ = last_tick_us_ + kNextLineWaitUs;
  stages_.find_next_line(shown, config_.subtitle_delay_us);
}

}  // namespace kirari::app::play
