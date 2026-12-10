// Les mesures de la présentation et leurs formats ; le contrat est dans frame_stats.h.
#include "app/play/session/frame_stats.h"

#include <algorithm>
#include <cmath>
#include <format>

#include "app/play/i18n/i18n.h"
#include "core/frame.h"

namespace kirari::app::play {

void Window::add(std::int64_t us) {
  values_[next_] = us;
  next_ = (next_ + 1) % kSize;
  count_ = std::min(count_ + 1, kSize);
  sorted_valid_ = false;
}

std::int64_t Window::percentile(int percent) const {
  if (count_ == 0) return 0;
  if (!sorted_valid_) {
    std::copy_n(values_.begin(), count_, sorted_.begin());
    std::sort(sorted_.begin(), sorted_.begin() + static_cast<std::ptrdiff_t>(count_));
    sorted_valid_ = true;
  }
  const std::size_t rank = (count_ - 1) * static_cast<std::size_t>(std::clamp(percent, 0, 100)) / 100;
  return sorted_[rank];
}

std::int64_t Window::median() const {
  return percentile(50);
}

double Window::mean() const {
  if (count_ == 0) return 0.0;
  double sum = 0.0;
  for (std::size_t i = 0; i < count_; ++i) sum += static_cast<double>(values_[i]);
  return sum / static_cast<double>(count_);
}

double Window::stddev() const {
  if (count_ < 2) return 0.0;
  double sum = 0.0;
  for (std::size_t i = 0; i < count_; ++i) sum += static_cast<double>(values_[i]);
  const double mean = sum / static_cast<double>(count_);
  double squares = 0.0;
  for (std::size_t i = 0; i < count_; ++i) {
    const double d = static_cast<double>(values_[i]) - mean;
    squares += d * d;
  }
  return std::sqrt(squares / static_cast<double>(count_ - 1));
}

void FrameStats::presented(std::int64_t render_us, std::int64_t present_us, bool fresh,
                           std::int64_t period_us) {
  ++presents;
  render.add(render_us);
  all_render.add(render_us);
  if (held) return;
  if (last_present_us != 0) present_interval.add(present_us - last_present_us);
  last_present_us = present_us;
  // Les images neuves après le début de la fenêtre, jusqu'à celle-ci comprise.
  if (fps_since_us == 0) {
    fps_since_us = present_us;
  } else {
    if (fresh) ++fps_frames;
    if (const std::int64_t span = present_us - fps_since_us; span >= 1'000'000) {
      // Les instants tenus se comptent sur les pts : après un à-coup, l'image qui rattrape l'horloge en
      // apportait toute la seconde d'avant, et le compteur passait de 20 à 240 i/s sur un écran de 165 Hz.
      // Jamais plus d'instants que de vsyncs dans la fenêtre.
      std::int64_t shown = fps_frames + fps_held;
      if (period_us > 0) shown = std::min(shown, (span + period_us / 2) / period_us);
      shown_fps = static_cast<double>(shown) * 1e6 / static_cast<double>(span);
      fps_frames = 0;
      fps_held = 0;
      fps_since_us = present_us;
    }
  }
  if (!fresh) return;
  ++new_frames;
  if (last_new_present_us != 0) {
    frame_interval.add(present_us - last_new_present_us);
    all_interval.add(present_us - last_new_present_us);
  }
  last_new_present_us = present_us;
}

void FrameStats::paced(std::int64_t pts_us, std::int64_t lag_us, std::int64_t period_us, bool on_purpose,
                       std::int64_t planned_gap_us) {
  if (pts_us == kNoPts) return;
  if (last_new_pts_us != kNoPts && planned_gap_us > 0 && pts_us > last_new_pts_us) {
    // Mode Rapide : l'image d'avant planifiée est à pts − écart. Si la dernière montrée la précède, au moins
    // un instant planifié n'a pas paru ; le reste du trou se compte en écarts de cette image. Un pas lourd,
    // une paire affamée ou un vsync de plus voulus par la grille ne manquent pas (sinon, à 165 Hz, chaque
    // paire lourde compterait une image manquée et le Rapide se replierait sans perte visible).
    const std::int64_t hole = pts_us - planned_gap_us - last_new_pts_us;
    if (hole > planned_gap_us / 4) {
      const std::int64_t count = std::max<std::int64_t>(1, (hole + planned_gap_us / 2) / planned_gap_us);
      (on_purpose ? uninterpolated : missing) += count;
      if (on_purpose) fps_held += count;
    }
    // Un dessin tenu planifié d'un seul écart : les instants de sortie qu'il couvre, sinon le compteur ne
    // verrait qu'une image là où l'écran en tient plusieurs.
    if (on_purpose && period_us > 0)
      fps_held += std::max<std::int64_t>(0, (planned_gap_us + period_us / 2) / period_us - 1);
  } else if (last_new_pts_us != kNoPts && period_us > 0 && pts_us > last_new_pts_us) {
    // n périodes entre les deux images : n − 1 manquées. Le quart de période de marge couvre
    // l'arrondi des pts et un écran à peine plus lent que la sortie.
    const std::int64_t periods = (pts_us - last_new_pts_us + period_us / 4) / period_us;
    if (periods > 1) (on_purpose ? uninterpolated : missing) += periods - 1;
    if (periods > 1 && on_purpose) fps_held += periods - 1;
  }
  if (last_new_pts_us != kNoPts && pts_us > last_new_pts_us && !on_purpose) {
    ++moving_frames;
    moving_us += pts_us - last_new_pts_us;
  }
  last_new_pts_us = pts_us;
  lag.add(std::max<std::int64_t>(lag_us, 0));
  all_lag.add(std::max<std::int64_t>(lag_us, 0));
}

void FrameStats::restart_pacing() {
  last_new_pts_us = kNoPts;
  restart_window();
}

void FrameStats::restart_window() {
  fps_since_us = 0;
  fps_frames = 0;
  fps_held = 0;
  last_present_us = 0;
  last_new_present_us = 0;
}

void FrameStats::hold(bool on) {
  if (held == on) return;
  held = on;
  if (!on) restart_window();
}

std::string format_ms(std::int64_t us) {
  std::string text = std::format("{:.1f} ms", static_cast<double>(us) / 1000.0);
  std::ranges::replace(text, '.', i18n::decimal_point());
  return text;
}

std::string format_fps(double fps) {
  std::string text = std::format("{:.1f}", fps);
  std::ranges::replace(text, '.', i18n::decimal_point());
  return text;
}

std::string format_position(std::int64_t us) {
  if (us == kNoPts) return "--:--:--.---";
  const std::int64_t ms = std::max<std::int64_t>(us, 0) / 1000;
  return std::format("{:02}:{:02}:{:02}.{:03}", ms / 3'600'000, ms / 60'000 % 60, ms / 1000 % 60, ms % 1000);
}

}  // namespace kirari::app::play
