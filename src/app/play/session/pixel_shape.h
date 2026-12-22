// The pixel shape (SAR, width / height) the frames are shown with. A broadcast or a DVD goes from 4:3 to 16:9
// at the same size, and only the frames say it. But a container can give a shape of its own, to correct the
// stream's: its frames then say another one from the start, and are not followed until they agree with it.
// Pure.
#pragma once

#include <cmath>

namespace kirari::app::play {

class PixelShape {
 public:
  // The shape of the track; 0: it does not say, and the frames are followed.
  explicit PixelShape(double track) : track_(known(track) ? track : 0.0) {}

  // The frame about to be shown has this shape; 0: it does not say, nothing changes.
  void follow(double frame) {
    if (!known(frame)) return;
    const bool agrees = track_ > 0.0 && near(frame, track_);
    follows_ = follows_ || agrees || track_ <= 0.0;
    if (follows_) seen_ = agrees ? track_ : frame;
  }
  double shown() const { return seen_ > 0.0 ? seen_ : track_ > 0.0 ? track_ : 1.0; }

 private:
  static bool known(double shape) { return std::isfinite(shape) && shape > 0.0; }
  // The rounding of a container's display size, and the two widths written for a 4:3 disc (704 or 720 pixels,
  // 2.3 % apart); 4:3 and 16:9 are 33 % apart.
  static bool near(double a, double b) { return std::abs(a - b) <= 0.03 * b; }

  double track_;
  double seen_ = 0.0;
  bool follows_ = false;
};

}  // namespace kirari::app::play
