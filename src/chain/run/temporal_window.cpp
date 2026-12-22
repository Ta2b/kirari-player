// The temporal stabilization window: the contract is in temporal_window.h.
#include "chain/run/temporal_window.h"

#include <algorithm>

namespace kirari::app::play {

std::optional<std::size_t> TemporalWindow::find(const DecodedFrame& frame,
                                                const gpu::Reduction& reduce) const {
  for (std::size_t i = 0; i < raws_.size(); ++i) {
    const Raw& r = raws_[i];
    if (r.filled && r.id == frame.id && r.epoch == frame.epoch && r.reduce == reduce) return i;
  }
  return std::nullopt;
}

std::size_t TemporalWindow::claim(const DecodedFrame& frame, const gpu::Reduction& reduce, bool debanded) {
  for (Raw& r : raws_) {
    if (r.filled && r.epoch != frame.epoch) r.filled = false;  // a seek: the previous epoch is no longer used
  }
  std::size_t chosen = raws_.size();
  for (std::size_t i = 0; i < raws_.size(); ++i) {
    if (!raws_[i].filled || !(raws_[i].reduce == reduce)) {
      chosen = i;
      break;
    }
    if (chosen == raws_.size() || raws_[i].pts_us < raws_[chosen].pts_us) chosen = i;
  }
  raws_[chosen] = Raw{.id = frame.id,
                      .epoch = frame.epoch,
                      .pts_us = frame.pts_us,
                      .reduce = reduce,
                      .debanded = debanded,
                      .filled = true};
  return chosen;
}

std::array<std::size_t, kTemporalFixFrames> TemporalWindow::window(std::size_t center, bool* mirrored) const {
  const Raw& middle = raws_[center];
  // The neighbors of the same epoch, the same downscale and the same debanding, on either side of the middle
  // pts, nearest first: after the grade turns debanding on or off, the window mirrors rather than mixing the
  // two kinds of grain.
  std::vector<std::size_t>& before = before_;
  std::vector<std::size_t>& after = after_;
  before.clear();
  after.clear();
  for (std::size_t i = 0; i < raws_.size(); ++i) {
    const Raw& r = raws_[i];
    if (i == center || !r.filled || r.epoch != middle.epoch || !(r.reduce == middle.reduce) ||
        r.debanded != middle.debanded)
      continue;
    if (r.pts_us < middle.pts_us) before.push_back(i);
    if (r.pts_us > middle.pts_us) after.push_back(i);
  }
  std::ranges::sort(before, [&](std::size_t a, std::size_t b) { return raws_[a].pts_us > raws_[b].pts_us; });
  std::ranges::sort(after, [&](std::size_t a, std::size_t b) { return raws_[a].pts_us < raws_[b].pts_us; });
  constexpr std::size_t kRadius = kTemporalFixRadius;
  std::array<std::optional<std::size_t>, kRadius> past{};
  std::array<std::optional<std::size_t>, kRadius> next{};
  for (std::size_t k = 0; k < kRadius; ++k) {
    if (k < before.size()) past[k] = before[k];
    if (k < after.size()) next[k] = after[k];
  }
  bool reflected = false;
  // vs_temporalfix's mirroring: neighbor k missing on one side is neighbor k of the other side; without it
  // either, neighbor k - 1 of its own side (already filled), and the middle for the first.
  const auto fill = [&](std::array<std::optional<std::size_t>, kRadius>& side,
                        const std::array<std::optional<std::size_t>, kRadius>& other) {
    std::array<std::size_t, kRadius> filled{};
    for (std::size_t k = 0; k < kRadius; ++k) {
      if (side[k]) {
        filled[k] = *side[k];
        continue;
      }
      reflected = true;
      filled[k] = other[k] ? *other[k] : k > 0 ? filled[k - 1] : center;
    }
    return filled;
  };
  const auto past_filled = fill(past, next);
  const auto next_filled = fill(next, past);
  std::array<std::size_t, kTemporalFixFrames> out{};
  for (std::size_t k = 0; k < kRadius; ++k) {
    out[kRadius - 1 - k] = past_filled[k];
    out[kRadius + 1 + k] = next_filled[k];
  }
  out[kRadius] = center;
  if (mirrored != nullptr) *mirrored = reflected;
  return out;
}

void TemporalWindow::clear() {
  for (Raw& r : raws_) r.filled = false;
}

}  // namespace kirari::app::play
