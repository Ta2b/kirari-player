// The interface's animations: appearances and disappearances, transitions that follow the mouse, and the
// "Reduce animations" setting that makes them instant. The curves and durations follow Material 3's motion
// system (m3.material.io/styles/motion): "emphasized" for what enters and leaves (lively start, long damped
// arrival; the reverse for leaving), durations from 150 to 500 ms depending on the distance. They only
// request frames while they run (moving): at rest, the interface is not recomposed any more than before.
#pragma once

#include <cstdint>

namespace kirari::app::play {

// Appearance and disappearance: 150 to 250 ms. 180 ms and a cubic covered 70 % of the way in 60 ms, a visible
// cut: 240 ms and a gentler curve.
inline constexpr std::int64_t kAppearUs = 240'000;

// "Reduce animations" (PlaySettings::reduce_motion): set by the interface, read by each animation. Only the
// interface thread writes and reads it.
void set_reduced_motion(bool reduced);
bool reduced_motion();

// --- Curves ---

// A cubic Bézier curve (0, 0), (x1, y1), (x2, y2), (1, 1), like cubic-bezier() in CSS: the progress at
// instant t, t bounded to [0, 1].
float cubic_bezier(float x1, float y1, float x2, float y2, float t);
// Material 3: enter (emphasized decelerate), leave (emphasized accelerate), and a broad gesture that starts
// slowly, accelerates strongly and settles (marked in-out).
float ease_enter(float t);
float ease_exit(float t);
float ease_swing(float t);

// The transitions over the frames (a hover that lights up, the highlight that slides from one category to the
// other): as long as one has not arrived, it notes so; the loop then redraws within kUiFrameUs
// (PlayerUi::animating), instead of waiting for the video's next frame. begin_motion_frame: at the start of
// each interface frame.
void begin_motion_frame();
void note_motion();
bool motion_noted();
// value brought closer to target, exponentially (rate per second: 14, 90 % of the way in 160 ms); exactly on
// target once close enough, and at once with "Reduce animations".
float approach(float value, float target, float dt, float rate = 14.0F);

// A value that follows its target like a damped spring (stiffness, damping): a slight overshoot when damping
// < 1, which gives body to a hover or a press. Velocity kept from one frame to the next.
struct Spring {
  float value = 0.0F;
  float velocity = 0.0F;
  // A step of dt seconds towards target; note_motion as long as it has not arrived.
  float step(float target, float dt, float stiffness = 260.0F, float damping = 0.8F);
};

// A timed gesture (a turn of the wheel on click): from 0 to 1 in duration_us on curve, from start.
float tween(std::int64_t start_us, std::int64_t duration_us, std::int64_t now_us, float (*curve)(float));

// An element that appears and disappears: amount goes from 0 (hidden) to 1 (shown), in in_us on ease_enter
// and in out_us on ease_exit, and starts again from where it was if the wish changes along the way.
class Appear {
 public:
  explicit Appear(std::int64_t duration_us = kAppearUs) : Appear(duration_us, duration_us) {}
  Appear(std::int64_t in_us, std::int64_t out_us) : in_us_(in_us), out_us_(out_us) {}
  void follow(bool wanted, std::int64_t now_us);
  float amount(std::int64_t now_us) const;
  bool moving(std::int64_t now_us) const;
  bool wanted() const { return wanted_; }
  // An interface frame was composed with the element as it is at this instant.
  void composed(std::int64_t now_us) { composed_ = amount(now_us); }
  // Another frame is due: it moves, or the last one composed shows it short of where it has arrived. Without
  // that last frame, an element on its way out stays on screen, pale, for as long as nothing else recomposes.
  bool due(std::int64_t now_us) const { return moving(now_us) || amount(now_us) != composed_; }
  // Starts again from zero: a new appearance, even if the element was already shown (page change).
  void restart(std::int64_t now_us);

 private:
  std::int64_t duration() const { return wanted_ ? in_us_ : out_us_; }

  std::int64_t in_us_;
  std::int64_t out_us_;
  bool wanted_ = false;
  float from_ = 0.0F;
  float composed_ = 0.0F;
  std::int64_t changed_us_ = 0;
};

}  // namespace kirari::app::play
