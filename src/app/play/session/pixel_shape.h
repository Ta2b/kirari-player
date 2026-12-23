// The pixel shape (SAR, width / height) the frames are shown with. A broadcast or a DVD goes from 4:3 to 16:9
// at the same size, and only the frames say it. But a container can give a shape of its own, to correct the
// stream's: the frames then say another one, and are not followed until they agree with it. A video opened in
// its middle can start on frames that already changed: only the stream's own shape tells them from corrected
// ones. Pure.
#pragma once

#include <cmath>

namespace kirari::app::play {

class PixelShape {
 public:
  // The shape of the track (0: it does not say) and the one its stream gave when the file was opened (0:
  // unknown): the frames are followed at once unless the container may correct them.
  explicit PixelShape(double track, double stream = 0.0)
      : track_(known(track) ? track : 0.0),
        follows_(track_ <= 0.0 || (known(stream) && same(stream, track_))) {}

  // The frame about to be shown has this shape; 0: it does not say, nothing changes.
  void follow(double frame) {
    if (!known(frame)) return;
    const bool agrees = track_ > 0.0 && same(frame, track_);
    follows_ = follows_ || agrees;
    if (follows_) seen_ = agrees ? track_ : frame;
  }
  double shown() const { return seen_ > 0.0 ? seen_ : track_ > 0.0 ? track_ : 1.0; }

  // The rounding of a container's display size, and the two widths written for a 4:3 disc (704 or 720 pixels,
  // 2.3 % apart); 4:3 and 16:9 are 33 % apart.
  static bool same(double a, double b) { return std::abs(a - b) <= 0.03 * b; }

 private:
  static bool known(double shape) { return std::isfinite(shape) && shape > 0.0; }

  double track_;
  double seen_ = 0.0;
  bool follows_;
};

}  // namespace kirari::app::play
