// The gesture of the playback bar's buttons: each round button keeps a hover and a press on a spring
// (motion.h: Spring), from which the icon draws its size, its hover disc and its own movements (the wheel
// that turns, the full-screen corners that spread apart, the volume waves). A slightly underdamped spring
// gives the small bounce that feels "alive"; the press, stiffer, bounces on release. Key: the button's ImGui
// identifier, stable from one frame to the next.
#pragma once

#include <cstdint>
#include <limits>
#include <unordered_map>

#include "app/play/ui/motion.h"

namespace kirari::app::play {

struct ButtonMotion {
  Spring hover;   // 0 at rest, 1 hovered
  Spring press;   // 0 released, 1 pressed
  Spring toggle;  // a state that toggles, for the button that has one (volume muted)
  std::int64_t clicked_us = std::numeric_limits<std::int64_t>::min() / 2;
  bool hovered = false;
  bool entered = false;  // the pointer has just entered, at this round
  bool clicked = false;  // clicked at this round

  // The icon a little larger on hover, smaller on press: a factor around 1, the same for all icons, enough to
  // be seen without overflowing the hover disc.
  float swell() const { return 1.0F + 0.08F * hover.value - 0.12F * press.value; }

  // A rotation of its own (wheel, globe), in radians: by more, in duration_us, on the momentum curve
  // (motion.h: ease_swing) that starts gently, accelerates strongly and settles. A turn started along the way
  // starts from where the button is and adds to what was left.
  void spin(float by, std::int64_t duration_us, std::int64_t now_us);
  float turn(std::int64_t now_us) const;

 private:
  float turn_from_ = 0.0F;
  float turn_to_ = 0.0F;
  std::int64_t turn_start_us_ = 0;
  std::int64_t turn_us_ = 0;
};

class ButtonMotions {
 public:
  // The drawing round of button id: its springs follow hover and press, dt in seconds.
  ButtonMotion& follow(unsigned id, bool hovered, bool held, bool clicked, float dt, std::int64_t now_us);

 private:
  std::unordered_map<unsigned, ButtonMotion> buttons_;
};

}  // namespace kirari::app::play
