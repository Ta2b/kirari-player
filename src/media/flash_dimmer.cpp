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
    // Fusionnée à la dernière séquence qu'elle touche ou presque (kDimJoinUs) : le limiteur la prolonge à
    // chaque image dangereuse.
    if (!spans_.empty() && *danger_from <= spans_.back().until_us + kDimJoinUs) {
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
  ceiling_.reset();
  red_ceiling_.reset();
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
  if (s <= 0.0) {
    ceiling_.reset();
    red_ceiling_.reset();
    return;
  }
  const auto mean = [](const std::vector<float>& values) {
    double sum = 0.0;
    for (const float v : values) sum += v;
    return values.empty() ? 0.0 : sum / static_cast<double>(values.size());
  };
  // Le bas de la moyenne de l'image sur la fenêtre, en luminance et en rouge.
  const FlashCells& cells = frame.cells;
  const bool red = cells.has_red();
  double low = 1e30;
  double red_low = 1e30;
  for (const Frame& other : frames_) {
    if (std::abs(other.pts_us - frame.pts_us) > kDimWindowUs) continue;
    low = std::min(low, mean(other.cells.nits));
    if (red && other.cells.has_red()) red_low = std::min(red_low, mean(other.cells.red));
  }
  // Le plafond de la séquence ne fait que baisser : une image sombre le fixe, les suivantes ne le relèvent
  // pas. Une image dont le bas reste au-dessus de kFlashDarkNits ne flashe pas (flash_guard.h) : rien à
  // baisser.
  if (low < kFlashDarkNits) ceiling_ = std::min(ceiling_.value_or(1e30), low + kDimMarginNits);
  const double l = mean(cells.nits);
  double g = ceiling_ && l > *ceiling_ ? *ceiling_ / l : 1.0;
  if (red && red_low < 1e29) {
    red_ceiling_ = std::min(red_ceiling_.value_or(1e30), red_low + kDimMarginRed);
    const double r = mean(cells.red);
    if (r > *red_ceiling_) g = std::min(g, std::pow(*red_ceiling_ / r, 2.4));
  }
  g = std::max(g, static_cast<double>(kDimFloor));
  const auto shown = static_cast<float>(1.0 - (s * (1.0 - g)));
  if (shown < 0.999F) out_.push_back(FlashDim{.pts_us = frame.pts_us, .w = 1, .h = 1, .gains = {shown}});
}

}  // namespace kirari::media
