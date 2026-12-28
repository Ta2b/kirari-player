// Free grid of Fast mode (free_grid.h, docs/interpolation.md): the output instants of each pair.
#include "core/free_grid.h"

#include <algorithm>
#include <format>
#include <string>
#include <utility>

namespace kirari::core {
namespace {

// The vsync at x or the first one after it; period 0 (VRR): x as is.
std::int64_t up_to_vsync(std::int64_t x, std::int64_t period, std::int64_t origin) {
  if (period <= 0) return x;
  const std::int64_t r = ((x - origin) % period + period) % period;
  return r == 0 ? x : x + (period - r);
}

// The next instant t falls past the source d: where the source is shown in its place, or nothing.
// On a fixed-rate display, at the vsync t if it is close enough after the source (FreeGrid::source_reach). At
// almost zero t, the next pair would spend an inference to give the original drawing slightly softened. With
// VRR, at its pts, provided it keeps the minimum spacing to the last frame (earliest). Otherwise the phase
// stays the one the origin set, never on a source, and the next pair recomputes the source at a small t. The
// source costs no inference: with a step of about half a pair, this anchors a x2 on the sources, one
// inference per pair instead of two.
std::optional<std::int64_t> source_past(std::int64_t t, std::int64_t d, std::int64_t vsync, std::int64_t snap,
                                        std::int64_t earliest) {
  if (vsync > 0) return t - d < snap ? std::optional(t) : std::nullopt;
  return d >= earliest ? std::optional(d) : std::nullopt;
}

// Where the source d is shown when nothing else of its pair is: at its pts with VRR; on a fixed-rate display,
// at the vsync nearest to it, or the next one if the clock is already past it, never before earliest. Off the
// grid, the session would pick a vsync the grid does not know: the next instant would skip a vsync, or aim at
// the one that shows the source.
std::int64_t shown_alone(std::int64_t d, std::int64_t earliest, const FreeInputs& inputs) {
  const std::int64_t vsync = inputs.vsync_period_us;
  if (vsync <= 0) return d;
  return up_to_vsync(std::max({d - vsync / 2, std::min(inputs.ready_us, d), earliest}), vsync,
                     inputs.vsync_origin_us);
}

}  // namespace

CadenceStep FreeGrid::origin(const SourceStamp& source, GridEvent event, const FreeInputs& inputs) {
  left_ = source;
  started_ = true;
  alone_ = source.pts_us ? std::optional(shown_alone(*source.pts_us, INT64_MIN, inputs)) : std::nullopt;
  first_.reset();
  last_emitted_ = alone_;
  next_due_.reset();
  CadenceStep step(event, {}, source.id);
  step.add({.t = {1, 1}, .pts_us = alone_});
  return step;
}

std::expected<FreeGrid::Pair, CadenceStep> FreeGrid::pair_with(const SourceStamp& source,
                                                               const FreeInputs& inputs) {
  if (source.epoch < epoch_) return std::unexpected(CadenceStep(GridEvent::Stale, {}, source.id));
  if (source.epoch > epoch_) {
    epoch_ = source.epoch;
    left_.reset();
  }
  if (!left_)
    return std::unexpected(origin(source, started_ ? GridEvent::NewEpoch : GridEvent::Start, inputs));
  if (!source.pts_us || !left_->pts_us) return std::unexpected(origin(source, GridEvent::InvalidPts, inputs));
  const std::int64_t g = *left_->pts_us;
  const std::int64_t d = *source.pts_us;
  if (d <= g) return std::unexpected(origin(source, GridEvent::PtsNotIncreasing, inputs));
  return Pair{.left = left_->id, .g = g, .d = d};
}

CadenceStep FreeGrid::push(const SourceStamp& source, const FreeInputs& inputs) {
  starved_ = false;
  const std::expected<Pair, CadenceStep> pair = pair_with(source, inputs);
  if (!pair) return pair.error();
  const std::int64_t g = pair->g;
  const std::int64_t d = pair->d;

  const std::int64_t gap = d - g;
  const std::int64_t vsync = std::max<std::int64_t>(inputs.vsync_period_us, 0);
  const std::int64_t min_gap = std::max<std::int64_t>({inputs.min_gap_us, vsync, 1});
  // Without a measurement, two instants per pair; never more than kMaxInstantsPerPair in a pair.
  const std::size_t limit = std::clamp<std::size_t>(inputs.max_instants, 1, kMaxInstantsPerPair);
  const std::int64_t step = pair_step(gap, inputs, vsync, min_gap);

  // Never before the predicted clock (the frame would be past when it appears), never closer than the minimum
  // spacing to the last emitted instant, never before the pair: earlier instants are abandoned without
  // computing them. Beyond that, the step: the phase carries over from one pair to the next. On a fixed-rate
  // display, the instant moves up to the next vsync (never between two); `base` is the ideal instant, before
  // that alignment: the average step stays the GPU's and the held frame is held one more vsync when needed. A
  // minimum spacing of "one period and a few µs" (rounding) must not skip one more vsync. The spacing to the
  // last emitted instant bounds the aligned instant, never `base`: realigning `base` there would lose the
  // rounding lead at each vsync moved up, and a step barely longer than the period would skip one in five
  // (measured without VRR at 165 Hz: 6.5 ms step, 120 fps instead of 153). On a fixed-rate display, the hard
  // spacing does not exceed one period: a cap between one and two periods (144 fps at 165 Hz) would have made
  // two at every frame, 82.5 fps. The step of `base` keeps the average of the cap (spacings of one and two
  // periods); Steady pacing first rounds it to a whole number of periods.
  const std::int64_t spacing = vsync > 0 ? std::min(min_gap, vsync) - vsync / 8 : min_gap;
  const std::int64_t after_last = last_emitted_.value_or(INT64_MIN) + spacing;
  const std::int64_t alone = shown_alone(d, after_last, inputs);
  alone_ = alone;
  // The first instant without the carried deadline: what the pair would have if the step did not push it
  // back.
  const std::int64_t unheld =
      up_to_vsync(std::max({inputs.ready_us, g + 1, after_last}), vsync, inputs.vsync_origin_us);
  first_ = unheld;
  spacing_ = spacing;
  if (const std::optional<std::size_t> count = counted(gap, inputs, vsync, min_gap))
    return push_counted(*pair, source, *count, inputs, vsync, after_last);
  // Without vsync (VRR), the instant as is: it is never before earliest.
  const auto on_vsync = [&](std::int64_t x, std::int64_t earliest) {
    return up_to_vsync(std::max(x, earliest), vsync, inputs.vsync_origin_us);
  };
  // Steady pacing promises its whole number of periods to every frame: with the spacing of one period alone,
  // a `base` that slides next to a vsync falls on one side or the other of it with the noise of the clock.
  const std::int64_t held = inputs.steady && vsync > 0 ? step - vsync / 8 : spacing;
  const bool phase = vsync > 0 && next_due_.has_value();  // fixed-rate display, carried phase: `base` keeps
                                                          // it
  const std::int64_t ready = inputs.ready_us;
  std::int64_t base = std::max({next_due_.value_or(INT64_MIN), phase ? INT64_MIN : after_last, ready, g + 1});
  std::int64_t t = on_vsync(base, last_emitted_.value_or(INT64_MIN) + held);
  CadenceStep out(GridEvent::Pair, pair->left, source.id);
  std::size_t emitted = 0;
  std::size_t interpolated = 0;
  // An instant less than a quarter step from the right source is brought back to it: the frame is the source
  // itself (no interpolation pass), shifted by a few milliseconds at most. On a fixed-rate display, the vsync
  // close enough to the source shows it as is, at the vsync time.
  const std::int64_t snap = vsync > 0 ? source_reach(gap, inputs, vsync, min_gap) : step / 4;
  bool source_shown = false;
  while (emitted < limit && t <= d) {
    const bool on_source = d - t < snap;
    const std::int64_t at = on_source && vsync <= 0 ? d : t;
    out.add({.t = on_source ? Ratio{1, 1} : Ratio{at - g, gap}, .pts_us = at});
    last_emitted_ = at;
    ++emitted;
    base = vsync > 0 ? base + step : at + step;
    t = on_vsync(base, at + held);  // VRR: base, which at + spacing never exceeds
    if (on_source) {
      source_shown = true;
      break;
    }
    ++interpolated;
  }
  if (!source_shown && emitted > 0 && emitted < limit && t > d) {
    if (const std::optional<std::int64_t> at =
            source_past(t, d, vsync, snap, last_emitted_.value_or(INT64_MIN) + spacing)) {
      out.add({.t = {1, 1}, .pts_us = at});
      last_emitted_ = at;
      ++emitted;
      // The source took the place of the instant; the next one comes one step after it (on a fixed-rate
      // display, `base` keeps the phase).
      base = vsync > 0 ? base + step : *at + step;
    }
  }
  if (emitted == 0) {
    // The GPU cannot fit a frame in this pair: the source alone, as without interpolation.
    out.add({.t = {1, 1}, .pts_us = alone});
    last_emitted_ = alone;
    base = std::max(base, alone + min_gap);
  }
  // Starved by the step: the source alone, while an instant fit at a minimum spacing before it.
  starved_ = interpolated == 0 && inputs.step_us > 0 && unheld <= d - min_gap;
  next_due_ = base;
  left_ = source;
  return out;
}

std::optional<std::size_t> FreeGrid::counted(std::int64_t gap, const FreeInputs& inputs, std::int64_t vsync,
                                             std::int64_t min_gap) {
  const bool display_takes_more =
      (inputs.created + 1.0) * static_cast<double>(min_gap) < static_cast<double>(gap);
  if (inputs.created <= 0.0 || (inputs.steady && vsync > 0) || !display_takes_more) {
    credit_ = 0.0;
    return std::nullopt;
  }
  const std::size_t limit = std::clamp<std::size_t>(inputs.max_instants, 1, kMaxInstantsPerPair);
  credit_ = std::min(credit_ + inputs.created, static_cast<double>(limit - 1));
  const auto count = static_cast<std::size_t>(credit_);
  credit_ -= static_cast<double>(count);
  return count;
}

CadenceStep FreeGrid::push_counted(const Pair& pair, const SourceStamp& source, std::size_t count,
                                   const FreeInputs& inputs, std::int64_t vsync, std::int64_t after_last) {
  const std::int64_t gap = pair.d - pair.g;
  CadenceStep out(GridEvent::Pair, pair.left, source.id);
  starved_ = count == 0 && first_ <= pair.d - std::max(inputs.min_gap_us, vsync);
  std::int64_t earliest = after_last;
  const std::int64_t spacing = spacing_;
  for (std::size_t i = 1; i <= count; ++i) {
    // The vsync nearest to the ideal instant, as the source's own (shown_alone).
    const std::int64_t ideal =
        pair.g + gap * static_cast<std::int64_t>(i) / static_cast<std::int64_t>(count + 1);
    const std::int64_t t = up_to_vsync(ideal - vsync / 2, vsync, inputs.vsync_origin_us);
    // Late, too close to the image before it, or to the source: left to the others.
    if (t < std::max({inputs.ready_us, earliest, pair.g + 1}) || t + spacing > shown_alone(pair.d, t, inputs))
      continue;
    out.add({.t = Ratio{t - pair.g, gap}, .pts_us = t});
    earliest = t + spacing;
  }
  const std::int64_t at = shown_alone(pair.d, earliest, inputs);
  out.add({.t = {1, 1}, .pts_us = at});
  last_emitted_ = at;
  next_due_.reset();
  left_ = source;
  return out;
}

std::optional<std::int64_t> FreeGrid::resync() {
  if (alone_) {
    last_emitted_ = alone_;
    next_due_.reset();
  }
  return alone_;
}

std::optional<std::int64_t> FreeGrid::resync_repeated() {
  if (alone_ && first_) alone_ = std::min(*alone_, *first_);
  return resync();
}

std::optional<std::int64_t> FreeGrid::left_before(std::int64_t right_us) const {
  return first_ && *first_ + spacing_ <= right_us ? first_ : std::nullopt;
}

void FreeGrid::reset() {
  left_.reset();
  next_due_.reset();
  last_emitted_.reset();
  alone_.reset();
  first_.reset();
  periods_ = 1;
  keeps_up_ = false;
}

std::int64_t FreeGrid::pair_step(std::int64_t gap, const FreeInputs& inputs, std::int64_t vsync,
                                 std::int64_t min_gap) {
  const auto limit =
      static_cast<std::int64_t>(std::clamp<std::size_t>(inputs.max_instants, 1, kMaxInstantsPerPair));
  const std::int64_t wanted = inputs.step_us > 0 ? inputs.step_us : gap / 2;
  // Containers round their dates to the millisecond: a pair up to 1 ms longer than `limit` periods still
  // takes one instant per period, otherwise the grid would skip a vsync in one pair out of two.
  constexpr std::int64_t kDateRounding = 1'000;
  std::int64_t shortest = (gap + limit - 1) / limit;
  if (vsync > 0 && shortest > vsync && gap < limit * vsync + kDateRounding) shortest = vsync;
  // The step that the GPU and the instant limit ask for, then the display's minimum spacing.
  const std::int64_t need = std::max(wanted, shortest);
  if (!inputs.steady || vsync <= 0) {
    periods_ = 1;
    return std::max(need, min_gap);
  }
  // The cap in whole periods too (144 fps at 165 Hz: two), outside the hysteresis of the GPU step.
  const std::int64_t cap = std::max<std::int64_t>((min_gap - vsync / 32 + vsync - 1) / vsync, 1) * vsync;
  return std::max(cap, steady_step(need, vsync));
}

std::int64_t FreeGrid::steady_step(std::int64_t step, std::int64_t vsync) {
  // One period and a few µs (rounding from the conversion to content time) stays one period.
  const std::int64_t slack = vsync / 32;
  const auto needed = static_cast<int>(std::max<std::int64_t>((step - slack + vsync - 1) / vsync, 1));
  // Move up at once (otherwise frames arrive late); move down only with the margin.
  if (needed > periods_ ||
      static_cast<double>(step) <= kSteadyDown * static_cast<double>((periods_ - 1) * vsync))
    periods_ = needed;
  return static_cast<std::int64_t>(periods_) * vsync;
}

// Half a period saves one inference per pair, but shifts the motion by up to 8 ms at 60 Hz: steps of 8 to 25
// ms in a pan. A card that keeps up interpolates at the vsync instead, and only shows the source as is where
// the shift does not show.
std::int64_t FreeGrid::source_reach(std::int64_t gap, const FreeInputs& inputs, std::int64_t vsync,
                                    std::int64_t min_gap) {
  // A pair of n = gap / min_gap frames then runs at most n inferences instead of n - 1, and the measured need
  // grows by n / (n - 1) at most. The rule waits for a need that still fits after that: it cannot make the
  // card fall behind, then come back once the load it added is gone.
  if (inputs.need_us <= 0 || inputs.need_us > min_gap) {
    keeps_up_ = false;
  } else if (inputs.need_us <= min_gap - min_gap * min_gap / gap) {
    keeps_up_ = true;
  }
  return keeps_up_ ? std::min(vsync / 2, inputs.source_reach_us) : vsync / 2;
}

std::expected<void, Refusal> FreeGrid::flush(std::uint32_t epoch) {
  if (epoch < epoch_) {
    return std::unexpected(
        Refusal{RefusalCode::SequenceOrder, std::format("epoch {} older than {}", epoch, epoch_)});
  }
  epoch_ = epoch;
  reset();
  return {};
}

}  // namespace kirari::core
