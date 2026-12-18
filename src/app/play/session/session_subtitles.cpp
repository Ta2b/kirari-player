// The placement of subtitles in the output: the target of the requests to subs, and the request redone for
// the frame on screen when this placement changes.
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

}  // namespace kirari::app::play
