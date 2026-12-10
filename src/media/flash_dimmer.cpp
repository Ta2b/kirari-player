// L'atténuation des flashs dangereux (flash_dimmer.h).
#include "media/flash_dimmer.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <ranges>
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

void FlashDimmer::cut(std::int64_t pts_us) {
  if (cuts_.empty() || pts_us > cuts_.back()) cuts_.push_back(pts_us);
}

void FlashDimmer::reset() {
  frames_.clear();
  spans_.clear();
  cuts_.clear();
  out_.clear();
  scene_.reset();
}

// --- Bords des séquences ---

double FlashDimmer::strength(std::int64_t pts_us) const {
  double s = 0.0;
  for (const Span& span : spans_) {
    // La coupe qui précède la séquence de peu, et celle qui la suit : l'image y change d'elle-même, le gain
    // aussi, sans rampe.
    const auto before = std::ranges::find_if(cuts_ | std::views::reverse, [&](std::int64_t c) {
      return c <= span.from_us && span.from_us - c <= kDimCutLeadUs;
    });
    const auto after = std::ranges::find_if(
        cuts_, [&](std::int64_t c) { return c >= span.until_us && c - span.until_us <= kDimSceneUs; });
    const bool cut_from = before != (cuts_ | std::views::reverse).end();
    const bool cut_until = after != cuts_.end();
    const std::int64_t from = cut_from ? *before : span.from_us;
    const std::int64_t until = cut_until ? *after : span.until_us;
    if (pts_us >= from && pts_us < until) return 1.0;
    if (!cut_from && pts_us < from && from - pts_us < kDimLeadUs)
      s = std::max(s, 1.0 - (static_cast<double>(from - pts_us) / kDimLeadUs));
    if (!cut_until && pts_us >= until && pts_us - until < kDimReleaseUs)
      s = std::max(s, 1.0 - (static_cast<double>(pts_us - until) / kDimReleaseUs));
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
  std::erase_if(spans_,
                [&](const Span& span) { return span.until_us + kDimSceneUs + kDimReleaseUs < keep_from; });
  std::erase_if(cuts_, [&](std::int64_t c) { return c + kDimSceneUs + kDimCutLeadUs < keep_from; });
}

// --- Rendu ---

namespace {

double mean_of(const std::vector<float>& values) {
  double sum = 0.0;
  for (const float v : values) sum += v;
  return values.empty() ? 0.0 : sum / static_cast<double>(values.size());
}

// Le gain qui ramène l'écart de lo à hi sous step ; 1 quand l'image ne descend pas assez bas pour flasher.
double needed(double lo, double hi, double step, double power) {
  if (hi - lo <= step || lo >= kFlashDarkNits) return 1.0;
  return std::max(kDimSceneFloor, std::pow(step / (hi - lo), power));
}

}  // namespace

void FlashDimmer::render(const Frame& frame) {
  const double s = strength(frame.pts_us);
  if (s <= 0.0) {
    scene_.reset();
    return;
  }
  Scene& scene = scene_ ? *scene_ : scene_.emplace(Scene{.last_us = frame.pts_us - kDimFallUs});
  // Le bas et le haut des images de la séquence : autour de celle-ci, et sur toute l'avance gardée.
  const bool red = frame.cells.has_red();
  double low = 1e30, high = 0.0, ahead_low = 1e30, ahead_high = 0.0;
  double red_low = 1e30, red_high = 0.0, ahead_red_low = 1e30, ahead_red_high = 0.0;
  for (const Frame& other : frames_) {
    if (other.pts_us < frame.pts_us - kDimWindowUs || strength(other.pts_us) <= 0.0) continue;
    const bool near = other.pts_us <= frame.pts_us + kDimWindowUs;
    const double l = mean_of(other.cells.nits);
    ahead_low = std::min(ahead_low, l);
    ahead_high = std::max(ahead_high, l);
    if (near) low = std::min(low, l), high = std::max(high, l);
    if (!red || !other.cells.has_red()) continue;
    const double r = mean_of(other.cells.red);
    ahead_red_low = std::min(ahead_red_low, r);
    ahead_red_high = std::max(ahead_red_high, r);
    if (near) red_low = std::min(red_low, r), red_high = std::max(red_high, r);
  }
  scene.low = std::min(scene.low, low);
  if (red && red_low < 1e29) scene.red_low = std::min(scene.red_low, red_low);
  // Le gain de la séquence : tout de suite ce que demandent les images proches, en kDimFallUs ce que
  // demandent celles de l'avance.
  constexpr double kRedPower = 2.4;
  const double now = std::min(needed(scene.low, high, kDimStepNits, 1.0),
                              needed(scene.red_low, red_high, kDimRedStep, kRedPower));
  const double ahead =
      std::min(needed(std::min(scene.low, ahead_low), ahead_high, kDimStepNits, 1.0),
               needed(std::min(scene.red_low, ahead_red_low), ahead_red_high, kDimRedStep, kRedPower));
  const double fall = (1.0 - kDimSceneFloor) * static_cast<double>(frame.pts_us - scene.last_us) / kDimFallUs;
  scene.gain = std::min({scene.gain, now, std::max(ahead, scene.gain - fall)});
  scene.last_us = frame.pts_us;
  // Un flash trop fort pour kDimSceneFloor : le plafond de l'image, au-dessus du bas de la séquence.
  double g = scene.gain;
  const double l = mean_of(frame.cells.nits);
  if (scene.low < kFlashDarkNits) {
    const double ceiling = (scene.gain * scene.low) + kDimStepNits;
    if (g * l > ceiling) g = ceiling / l;
  }
  if (red && scene.red_low < 1e29) {
    const double r = mean_of(frame.cells.red);
    const double scale = std::pow(g, 1.0 / kRedPower);
    const double ceiling = (std::pow(scene.gain, 1.0 / kRedPower) * scene.red_low) + kDimRedStep;
    if (r * scale > ceiling) g = std::pow(ceiling / r, kRedPower);
  }
  g = std::max(g, static_cast<double>(kDimFloor));
  const auto shown = static_cast<float>(1.0 - (s * (1.0 - g)));
  if (shown < 0.999F) out_.push_back(FlashDim{.pts_us = frame.pts_us, .w = 1, .h = 1, .gains = {shown}});
}

}  // namespace kirari::media
