// Les animations de l'interface (motion.h).
#include "app/play/ui/motion.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace kirari::app::play {
namespace {

bool& reduced_flag() {
  static bool reduced = false;
  return reduced;
}

bool& motion_flag() {
  static bool noted = false;
  return noted;
}

}  // namespace

void set_reduced_motion(bool reduced) {
  reduced_flag() = reduced;
}
bool reduced_motion() {
  return reduced_flag();
}

std::int64_t ui_now_us() {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

void begin_motion_frame() {
  motion_flag() = false;
}
void note_motion() {
  motion_flag() = true;
}
bool motion_noted() {
  return motion_flag();
}

float approach(float value, float target, float dt, float rate) {
  if (reduced_motion()) return target;
  constexpr float kClose = 0.002F;
  const float next = value + (target - value) * (1.0F - std::exp(-rate * std::max(dt, 0.0F)));
  if (std::abs(target - next) < kClose) return target;
  note_motion();
  return next;
}

float cubic_bezier(float x1, float y1, float x2, float y2, float t) {
  const float x = std::clamp(t, 0.0F, 1.0F);
  // Le paramètre u dont l'abscisse vaut x, par Newton puis dichotomie (la courbe est monotone en x).
  const auto axis = [](float a, float b, float u) {
    const float v = 1.0F - u;
    return 3.0F * v * v * u * a + 3.0F * v * u * u * b + u * u * u;
  };
  float u = x;
  for (int i = 0; i < 6; ++i) {
    const float v = 1.0F - u;
    const float slope = 3.0F * v * v * x1 + 6.0F * v * u * (x2 - x1) + 3.0F * u * u * (1.0F - x2);
    if (std::abs(slope) < 1e-5F) break;
    u = std::clamp(u - (axis(x1, x2, u) - x) / slope, 0.0F, 1.0F);
  }
  float lo = 0.0F;
  float hi = 1.0F;
  for (int i = 0; i < 12 && std::abs(axis(x1, x2, u) - x) > 1e-4F; ++i) {
    if (axis(x1, x2, u) < x) {
      lo = u;
    } else {
      hi = u;
    }
    u = 0.5F * (lo + hi);
  }
  return axis(y1, y2, u);
}

float ease_enter(float t) {
  return cubic_bezier(0.05F, 0.7F, 0.1F, 1.0F, t);
}
float ease_exit(float t) {
  return cubic_bezier(0.3F, 0.0F, 0.8F, 0.15F, t);
}
float ease_standard(float t) {
  return cubic_bezier(0.2F, 0.0F, 0.0F, 1.0F, t);
}
float ease_swing(float t) {
  return cubic_bezier(0.7F, 0.0F, 0.2F, 1.0F, t);
}

float Spring::step(float target, float dt, float stiffness, float damping) {
  if (reduced_motion()) {
    value = target;
    velocity = 0.0F;
    return value;
  }
  // Pas fixes d'au plus 4 ms : stable même quand une image en a pris 100.
  const float critical = 2.0F * std::sqrt(stiffness);
  float left = std::clamp(dt, 0.0F, 0.1F);
  while (left > 0.0F) {
    const float h = std::min(left, 0.004F);
    const float accel = stiffness * (target - value) - damping * critical * velocity;
    velocity += accel * h;
    value += velocity * h;
    left -= h;
  }
  if (std::abs(target - value) < 0.001F && std::abs(velocity) < 0.01F) {
    value = target;
    velocity = 0.0F;
  } else {
    note_motion();
  }
  return value;
}

float tween(std::int64_t start_us, std::int64_t duration_us, std::int64_t now_us, float (*curve)(float)) {
  if (reduced_motion() || duration_us <= 0 || now_us - start_us >= duration_us) return 1.0F;
  if (now_us < start_us) return 0.0F;
  note_motion();
  return curve(static_cast<float>(now_us - start_us) / static_cast<float>(duration_us));
}

float ease_out(float t) {
  const float x = std::clamp(t, 0.0F, 1.0F);
  // Moyenne d'un smoothstep (doux aux deux bouts) et d'une quadratique sortante (vive au départ) : la moitié
  // du chemin vers 40 % du temps, sans à-coup ni à l'entrée ni à l'arrivée.
  const float smooth = x * x * (3.0F - 2.0F * x);
  const float out = 1.0F - (1.0F - x) * (1.0F - x);
  return 0.5F * (smooth + out);
}

void Appear::follow(bool wanted, std::int64_t now_us) {
  if (wanted == wanted_) return;
  from_ = amount(now_us);
  wanted_ = wanted;
  changed_us_ = now_us;
}

void Appear::restart(std::int64_t now_us) {
  wanted_ = true;
  from_ = 0.0F;
  changed_us_ = now_us;
}

float Appear::amount(std::int64_t now_us) const {
  const float target = wanted_ ? 1.0F : 0.0F;
  if (reduced_motion() || duration() <= 0) return target;
  const float t = static_cast<float>(now_us - changed_us_) / static_cast<float>(duration());
  return from_ + (target - from_) * (wanted_ ? ease_enter(t) : ease_exit(t));
}

bool Appear::moving(std::int64_t now_us) const {
  return !reduced_motion() && now_us - changed_us_ < duration() && amount(now_us) != (wanted_ ? 1.0F : 0.0F);
}

}  // namespace kirari::app::play
