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
  if (reduced_motion() || duration_us_ <= 0) return target;
  const float t = static_cast<float>(now_us - changed_us_) / static_cast<float>(duration_us_);
  return from_ + (target - from_) * ease_out(t);
}

bool Appear::moving(std::int64_t now_us) const {
  return !reduced_motion() && now_us - changed_us_ < duration_us_ &&
         amount(now_us) != (wanted_ ? 1.0F : 0.0F);
}

}  // namespace kirari::app::play
