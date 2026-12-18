// The gesture of the bar's buttons (button_motion.h).
#include "app/play/ui/button_motion.h"

#include <cmath>
#include <numbers>

namespace kirari::app::play {

void ButtonMotion::spin(float by, std::int64_t duration_us, std::int64_t now_us) {
  const float now = turn(now_us);
  // Brought back within one turn: the rotating icons all have a symmetry that divides the whole turn.
  constexpr float kTurn = 2.0F * std::numbers::pi_v<float>;
  const float wrapped = std::floor(now / kTurn) * kTurn;
  turn_from_ = now - wrapped;
  turn_to_ = turn_to_ - wrapped + by;
  turn_start_us_ = now_us;
  turn_us_ = duration_us;
}

float ButtonMotion::turn(std::int64_t now_us) const {
  return turn_from_ + (turn_to_ - turn_from_) * tween(turn_start_us_, turn_us_, now_us, ease_swing);
}

ButtonMotion& ButtonMotions::follow(unsigned id, bool hovered, bool held, bool clicked, float dt,
                                    std::int64_t now_us) {
  ButtonMotion& m = buttons_[id];
  m.entered = hovered && !m.hovered;
  m.hovered = hovered;
  m.clicked = clicked;
  if (clicked) m.clicked_us = now_us;
  // Hover: lively, without overshoot (a 10 % overshoot made the icon swell then shrink back, a visible step
  // backwards); press: stiff, barely elastic on release.
  m.hover.step(hovered || held ? 1.0F : 0.0F, dt, 420.0F, 1.0F);
  m.press.step(held ? 1.0F : 0.0F, dt, 900.0F, 0.85F);
  return m;
}

}  // namespace kirari::app::play
