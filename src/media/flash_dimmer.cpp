// Dimming of dangerous flashes (flash_dimmer.h).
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

std::optional<FlashDim> darkest(const std::optional<FlashDim>& a, const std::optional<FlashDim>& b) {
  if (!a) return b;
  if (!b) return a;
  return darker(*a, *b);
}

// --- Images ---

namespace {

double mean_of(const std::vector<float>& values) {
  double sum = 0.0;
  for (const float v : values) sum += v;
  return values.empty() ? 0.0 : sum / static_cast<double>(values.size());
}

}  // namespace

void FlashDimmer::push(std::int64_t pts_us, const FlashCells& cells, std::optional<std::int64_t> danger_from,
                       std::int64_t danger_until, bool danger_red) {
  // The pts steps follow every image, those without analysis too, as the limiter's do (FlashGuard::missed):
  // a run of lost analyses is not a jump at the return, and an image without cells is not a change of grid.
  const PtsStep step = pts_step(last_pts_, pts_us);
  if (step == PtsStep::Stale) return;
  const bool regrid =
      !cells.empty() && !frames_.empty() && (cells.w != frames_.back().w || cells.h != frames_.back().h);
  if (step == PtsStep::Jump || regrid) {
    finish();
    std::vector<FlashDim> returned = std::move(out_);
    reset();
    out_ = std::move(returned);
  }
  last_pts_ = pts_us;
  if (delay_us_ > 0) turns_.push(pts_us, cells);
  if (cells.empty()) return;
  if (danger_from && danger_until > *danger_from) {
    // Merged with the last sequence it touches or nearly (kDimJoinUs): the limiter extends it at each
    // dangerous image.
    if (!spans_.empty() && *danger_from <= spans_.back().until_us + kDimJoinUs) {
      spans_.back().from_us = std::min(spans_.back().from_us, *danger_from);
      spans_.back().until_us = std::max(spans_.back().until_us, danger_until);
      spans_.back().red = spans_.back().red || danger_red;
    } else {
      spans_.push_back({.from_us = *danger_from, .until_us = danger_until, .red = danger_red});
    }
    spans_.back().last_turn_us = turns_.last_turn();
  }
  frames_.push_back({.pts_us = pts_us,
                     .w = cells.w,
                     .h = cells.h,
                     .nits = mean_of(cells.nits),
                     .red = cells.has_red() ? std::optional(mean_of(cells.red)) : std::nullopt});
  settle(pts_us, false);
}

std::vector<FlashDim> FlashDimmer::take() {
  return std::exchange(out_, {});
}

void FlashDimmer::finish() {
  if (!frames_.empty()) settle(frames_.back().pts_us, true);
  last_dim_.reset();
}

void FlashDimmer::cut(std::int64_t pts_us) {
  if (cuts_.empty() || pts_us > cuts_.back()) cuts_.push_back(pts_us);
}

std::optional<std::int64_t> FlashDimmer::pending_from() const {
  const auto waiting = std::ranges::find_if(frames_, [](const Frame& frame) { return !frame.done; });
  return waiting != frames_.end() ? std::optional(waiting->pts_us) : std::nullopt;
}

void FlashDimmer::reset() {
  last_pts_ = INT64_MIN;
  turns_.reset();
  frames_.clear();
  spans_.clear();
  cuts_.clear();
  out_.clear();
  last_dim_.reset();
  scene_.reset();
}

// --- Sequence edges ---

FlashDimmer::Reach FlashDimmer::reach_of(const Span& span) const {
  // The cut shortly before the sequence, and the one after: the image changes by itself there, the gain too,
  // without a ramp.
  const auto before = std::ranges::find_if(cuts_ | std::views::reverse, [&](std::int64_t c) {
    return c <= span.from_us && span.from_us - c <= kDimCutLeadUs;
  });
  // The cut is itself the last transition when the next shot has another light.
  const std::int64_t calm_us = delay_us_ > 0 ? span.last_turn_us : span.until_us;
  const auto after = std::ranges::find_if(
      cuts_, [&](std::int64_t c) { return c >= calm_us && c - span.until_us <= kDimSceneUs; });
  const bool cut_from = before != (cuts_ | std::views::reverse).end();
  const bool cut_until = after != cuts_.end();
  return {.from_us = cut_from ? *before : span.from_us,
          .until_us = cut_until ? *after : span.until_us,
          .cut_from = cut_from,
          .cut_until = cut_until,
          .red = span.red};
}

double FlashDimmer::Reach::at(std::int64_t pts_us) const {
  if (pts_us >= from_us && pts_us < until_us) return 1.0;
  if (!cut_from && pts_us < from_us && from_us - pts_us < kDimLeadUs)
    return 1.0 - (static_cast<double>(from_us - pts_us) / kDimLeadUs);
  if (!cut_until && pts_us >= until_us && pts_us - until_us < kDimReleaseUs)
    return 1.0 - (static_cast<double>(pts_us - until_us) / kDimReleaseUs);
  return 0.0;
}

void FlashDimmer::settle(std::int64_t newest_us, bool all) {
  // The edges only change with a new image: found once for all those returned now.
  std::vector<Reach> reaches;
  for (Frame& frame : frames_) {
    if (frame.done) continue;
    if (!all && newest_us - frame.pts_us < delay_us_) break;
    if (reaches.empty())
      for (const Span& span : spans_) reaches.push_back(reach_of(span));
    render(frame, reaches);
    frame.done = true;
  }
  // Kept: those waiting, and the past that the window of an image to return needs.
  const std::int64_t keep_from = newest_us - delay_us_ - kDimWindowUs;
  while (!frames_.empty() && frames_.front().done && frames_.front().pts_us < keep_from) frames_.pop_front();
  std::erase_if(spans_,
                [&](const Span& span) { return span.until_us + kDimSceneUs + kDimReleaseUs < keep_from; });
  std::erase_if(cuts_, [&](std::int64_t c) { return c + kDimSceneUs + kDimCutLeadUs < keep_from; });
}

// --- Rendering ---

namespace {

// The red is measured in sRGB codes (flash_cells.h), where a gain on the light weighs its power 1/2.4.
constexpr double kRedPower = 2.4;

double red_under(double gain) {
  return std::pow(gain, 1.0 / kRedPower);
}

// The gain that brings the difference from lo to hi under the step; 1 when the image does not go low enough
// to flash. Red has no such rule: between two saturated reds, it flashes all the same.
double light_gain(double lo, double hi) {
  if (hi - lo <= kDimStepNits || lo >= kFlashDarkNits) return 1.0;
  return std::max(kDimSceneFloor, kDimStepNits / (hi - lo));
}
double red_gain(double lo, double hi) {
  if (hi - lo <= kDimRedStep) return 1.0;
  return std::max(kDimSceneFloor, std::pow(kDimRedStep / (hi - lo), kRedPower));
}

// The lowest and the highest light of some images, and red.
struct Bounds {
  double low = 1e30, high = 0.0;
  double red_low = 1e30, red_high = 0.0;

  void take(double nits, std::optional<double> red) {
    low = std::min(low, nits);
    high = std::max(high, nits);
    if (!red) return;
    red_low = std::min(red_low, *red);
    red_high = std::max(red_high, *red);
  }
  // The gain they ask for, with the lows the sequence already had.
  double gain(double scene_low, double scene_red_low) const {
    return std::min(light_gain(std::min(scene_low, low), high),
                    red_gain(std::min(scene_red_low, red_low), red_high));
  }
};

}  // namespace

double FlashDimmer::Scene::gain_of(const Frame& frame) const {
  double g = gain;
  if (shown_low < kFlashDarkNits) g = std::min(g, (shown_low + kDimStepNits) / std::max(frame.nits, 1e-6));
  if (shown_red_low < 1e29 && frame.red)
    g = std::min(g, std::pow((shown_red_low + kDimRedStep) / std::max(*frame.red, 1e-6), kRedPower));
  return std::max(g, static_cast<double>(kDimFloor));
}

bool FlashDimmer::Scene::show(const Frame& frame) {
  if (!frame.red) return false;
  const double g = gain_of(frame);
  const double nits = frame.nits * g;
  const double red = *frame.red * red_under(g);
  const bool lower = nits < shown_low * 0.999 || red < shown_red_low * 0.999;
  shown_low = std::min(shown_low, nits);
  shown_red_low = std::min(shown_red_low, red);
  return lower;
}

void FlashDimmer::render(const Frame& frame, const std::vector<Reach>& reaches) {
  double s = 0.0;
  bool red = false;
  for (const Reach& reach : reaches) {
    s = std::max(s, reach.at(frame.pts_us));
    red = red || (reach.red && frame.red && reach.at(frame.pts_us) > 0.0);
  }
  if (s <= 0.0) {
    scene_.reset();
    hold_until(frame.pts_us);
    return;
  }
  Scene& scene = scene_ ? *scene_ : scene_.emplace(Scene{.last_us = frame.pts_us - kDimFallUs});
  // An image of the same sequence. The lookahead can hold the next one too, whose gain is not this one's.
  const auto together = [&](const Frame& other) {
    return std::ranges::any_of(reaches, [&](const Reach& reach) {
      return reach.at(frame.pts_us) > 0.0 && reach.at(other.pts_us) > 0.0;
    });
  };
  // The low and high of the sequence's images: around this one, and over all the kept lookahead. Red only in
  // a sequence the red rule marked: after a luminance strobe, a still red picture would fall to kDimFloor.
  Bounds around, all;
  for (const Frame& other : frames_) {
    if (other.pts_us < frame.pts_us - kDimWindowUs || !together(other)) continue;
    const std::optional<double> other_red = red ? other.red : std::nullopt;
    all.take(other.nits, other_red);
    if (other.pts_us <= frame.pts_us + kDimWindowUs) around.take(other.nits, other_red);
  }
  scene.low = std::min(scene.low, around.low);
  scene.red_low = std::min(scene.red_low, around.red_low);
  // The sequence's gain: right away what the nearby images ask for, in kDimFallUs what the lookahead's ask
  // for.
  const double now = around.gain(scene.low, scene.red_low);
  const double ahead = all.gain(scene.low, scene.red_low);
  const double fall = (1.0 - kDimSceneFloor) * static_cast<double>(frame.pts_us - scene.last_us) / kDimFallUs;
  scene.gain = std::min({scene.gain, now, std::max(ahead, scene.gain - fall)});
  scene.last_us = frame.pts_us;
  scene.shown_low = std::min(scene.shown_low, scene.gain * scene.low);
  if (!red) scene.shown_red_low = 1e30;
  if (red && scene.red_low < 1e29) {
    scene.shown_red_low = std::min(scene.shown_red_low, red_under(scene.gain) * scene.red_low);
    // The red cap puts a red image far under the sequence's gain: the one next to it, held above the lows
    // times that gain, would keep flashing. It comes down too, its own red with it, and so on: each round
    // gets closer to where both hold.
    bool lower = true;
    for (int round = 0; lower && round < kDimRounds; ++round) {
      lower = false;
      for (const Frame& other : frames_) {
        if (std::abs(other.pts_us - frame.pts_us) > kDimWindowUs || !together(other)) continue;
        lower = scene.show(other) || lower;
      }
    }
  }
  const double g = scene.gain_of(frame);
  const auto shown = static_cast<float>(1.0 - (s * (1.0 - g)));
  give(frame.pts_us, shown);
}

void FlashDimmer::give(std::int64_t pts_us, float gain) {
  hold_until(pts_us);
  if (gain >= 0.999F) return;
  FlashDim dim{.pts_us = pts_us, .w = 1, .h = 1, .gains = {gain}};
  if (dropped_us_ > 0) last_dim_ = dim;
  out_.push_back(std::move(dim));
}

void FlashDimmer::hold_until(std::int64_t next_us) {
  if (!last_dim_) return;
  const std::int64_t until_us = next_us - dropped_us_ / 2;  // past the last duplicate, before the next image
  if (until_us > last_dim_->pts_us + dropped_us_) {
    last_dim_->pts_us = until_us;
    out_.push_back(std::move(*last_dim_));
  }
  last_dim_.reset();
}

}  // namespace kirari::media
