// L'atténuation des flashs dangereux (flash_dimmer.h).
#include "media/flash_dimmer.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>

#include "media/flash_guard.h"

namespace kirari::media {

FlashDim darker(const FlashDim& a, const FlashDim& b) {
  if (a.w != b.w || a.h != b.h || a.gains.size() != b.gains.size()) return a;
  FlashDim out = a;
  for (std::size_t i = 0; i < out.gains.size(); ++i) out.gains[i] = std::min(a.gains[i], b.gains[i]);
  return out;
}

// --- Images ---

void FlashDimmer::push(std::int64_t pts_us, const FlashCells& cells, std::optional<std::int64_t> danger_from,
                       std::int64_t danger_until) {
  if (!frames_.empty() && (pts_us <= frames_.back().pts_us || cells.w != frames_.back().cells.w ||
                           cells.h != frames_.back().cells.h)) {
    finish();
    frames_.clear();
    spans_.clear();
  }
  if (cells.empty()) return;
  if (danger_from && danger_until > *danger_from) {
    // Fusionnée à la dernière séquence qu'elle touche : le limiteur la prolonge à chaque image dangereuse.
    if (!spans_.empty() && *danger_from <= spans_.back().until_us) {
      spans_.back().from_us = std::min(spans_.back().from_us, *danger_from);
      spans_.back().until_us = std::max(spans_.back().until_us, danger_until);
    } else {
      spans_.push_back({.from_us = *danger_from, .until_us = danger_until});
    }
  }
  frames_.push_back({.pts_us = pts_us, .cells = cells});
  settle(pts_us, false);
}

std::vector<FlashDim> FlashDimmer::take() {
  return std::exchange(out_, {});
}

void FlashDimmer::finish() {
  if (!frames_.empty()) settle(frames_.back().pts_us, true);
}

void FlashDimmer::reset() {
  frames_.clear();
  spans_.clear();
  out_.clear();
}

// --- Rendu ---

double FlashDimmer::strength(std::int64_t pts_us) const {
  double s = 0.0;
  for (const Span& span : spans_) {
    if (pts_us >= span.from_us && pts_us < span.until_us) return 1.0;
    if (pts_us < span.from_us && span.from_us - pts_us < kDimLeadUs)
      s = std::max(s, 1.0 - (static_cast<double>(span.from_us - pts_us) / kDimLeadUs));
    if (pts_us >= span.until_us && pts_us - span.until_us < kDimReleaseUs)
      s = std::max(s, 1.0 - (static_cast<double>(pts_us - span.until_us) / kDimReleaseUs));
  }
  return s;
}

void FlashDimmer::settle(std::int64_t newest_us, bool all) {
  for (Frame& frame : frames_) {
    if (frame.done) continue;
    if (!all && newest_us - frame.pts_us < delay_us_) break;
    render(frame);
    frame.done = true;
  }
  // Gardées : celles qui attendent, et le passé dont la fenêtre d'une image à rendre a besoin.
  const std::int64_t keep_from = newest_us - delay_us_ - kDimWindowUs;
  while (!frames_.empty() && frames_.front().done && frames_.front().pts_us < keep_from) frames_.pop_front();
  std::erase_if(spans_, [&](const Span& span) { return span.until_us + kDimReleaseUs < keep_from; });
}

void FlashDimmer::render(const Frame& frame) {
  const double s = strength(frame.pts_us);
  if (s <= 0.0) return;
  const FlashCells& cells = frame.cells;
  const std::size_t n = cells.nits.size();
  // Le bas de chaque case sur la fenêtre, à l'écran (gain compris).
  std::vector<double> low(n, 1e30);
  std::vector<double> red_low(n, 1e30);
  const bool red = cells.has_red();
  for (const Frame& other : frames_) {
    if (std::abs(other.pts_us - frame.pts_us) > kDimWindowUs) continue;
    for (std::size_t i = 0; i < n; ++i) {
      low[i] = std::min(low[i], static_cast<double>(other.cells.nits[i]) * gain_);
      if (red && other.cells.has_red())
        red_low[i] = std::min(red_low[i], static_cast<double>(other.cells.red[i]));
    }
  }
  constexpr double m = kFlashMichelson / 2.0;
  std::vector<float> gains(n, 1.0F);
  for (std::size_t i = 0; i < n; ++i) {
    const double l = static_cast<double>(cells.nits[i]) * gain_;
    const double allowed = low[i] < kFlashDarkNits ? low[i] + kDimMarginNits : low[i] * (1.0 + m) / (1.0 - m);
    double g = l > allowed ? allowed / l : 1.0;
    if (red) {
      const double r = cells.red[i];
      const double red_allowed = red_low[i] + kDimMarginRed;
      if (r > red_allowed) g = std::min(g, std::pow(red_allowed / r, 2.4));
    }
    gains[i] = static_cast<float>(std::max(g, static_cast<double>(kDimFloor)));
  }
  // Le minimum sur les 3 × 3 voisines, puis l'intensité.
  FlashDim dim{.pts_us = frame.pts_us, .w = cells.w, .h = cells.h, .gains = std::vector<float>(n, 1.0F)};
  bool any = false;
  const auto index = [w = cells.w](int x, int y) {
    return (static_cast<std::size_t>(y) * static_cast<std::size_t>(w)) + static_cast<std::size_t>(x);
  };
  for (int y = 0; y < cells.h; ++y) {
    for (int x = 0; x < cells.w; ++x) {
      float g = 1.0F;
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          const int nx = x + dx;
          const int ny = y + dy;
          if (nx < 0 || ny < 0 || nx >= cells.w || ny >= cells.h) continue;
          g = std::min(g, gains[index(nx, ny)]);
        }
      }
      const float shown = static_cast<float>(1.0 - (s * (1.0 - g)));
      dim.gains[index(x, y)] = shown;
      any = any || shown < 0.999F;
    }
  }
  if (any) out_.push_back(std::move(dim));
}

}  // namespace kirari::media
