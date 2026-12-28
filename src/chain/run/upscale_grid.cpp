#include "chain/run/upscale_grid.h"

#include <cmath>
#include <utility>

#include "chain/plan/factor.h"
#include "chain/plan/free_engines.h"
#include "chain/run/frame_latency.h"
#include "core/clock.h"
#include "core/log.h"

namespace kirari::app::play {

// --- The grid ---

OutputGrid::Pace OutputGrid::pace() const {
  if (!shared_.engines.interpolates()) return {};
  if (!setup_.live) return {.factor = setup_.rife_factor};
  if (setup_.live->quiet()) return {};
  return {.factor = setup_.live->factor_now(), .free = setup_.live->free_active()};
}

std::expected<std::optional<core::CadenceStep>, Refusal> OutputGrid::push(const DecodedFrame& frame,
                                                                          const Pace& pace) {
  const Factor factor = pace.factor;
  behind_ = false;
  if (pace.free) {
    cadence_.reset();
    const core::FreeInputs inputs = free_inputs(frame);
    const core::CadenceStep step = free_grid_.push(core::stamp_of(frame), inputs);
    if (step.event == core::GridEvent::Pair && step.instants().front().is_source()) {
      // The spacing, or the predicted clock less than two minimum spacings before the source (on a fixed-rate
      // display the instant moves up to the next vsync). With a clock further back, only the phase of the
      // grid left the source alone: the card is not late.
      behind_ = free_grid_.starved() || inputs.ready_us > frame.pts_us - 2 * inputs.min_gap_us;
    }
    return step;
  }
  free_grid_.reset();
  if (factor.num <= factor.den || !valid_factor(factor)) {
    cadence_.reset();
    return std::nullopt;
  }
  if (!cadence_) {
    auto made = core::CadenceAccumulator::create({.num = factor.num, .den = factor.den});
    if (!made) return std::unexpected(std::move(made.error()));
    cadence_.emplace(*made);
  } else if (cadence_factor_ != factor) {
    // A factor changed during playback: the grid keeps its phase (no jump in pace).
    if (auto moved = cadence_->retarget({.num = factor.num, .den = factor.den}); !moved)
      return std::unexpected(std::move(moved.error()));
  }
  cadence_factor_ = factor;
  return cadence_->push(core::stamp_of(frame));
}

std::expected<OutputGrid::Step, Refusal> OutputGrid::advance(const DecodedFrame& frame, const Pace& pace,
                                                             bool heavy) {
  heavy_ = heavy;
  auto instants = push(frame, pace);
  if (!instants) return std::unexpected(std::move(instants.error()));
  Step step{.free = pace.free, .instants = *instants};
  step.on_grid = step.instants && step.instants->event == core::GridEvent::Pair &&
                 !step.instants->instants().empty() && !step.instants->instants().front().is_source();
  step.spacing_us = spacing(frame, pace, step.on_grid);
  if (!step.on_grid) return step;
  if (pace.free) {
    step.wanted = 2;
  } else {
    step.wanted = static_cast<std::uint32_t>((pace.factor.num + pace.factor.den - 1) / pace.factor.den);
    skip_late(frame, pace.factor, step);
  }
  return step;
}

// A pair too long to be interpolated only shows its source: its whole gap is the spacing. A cut or a held
// drawing keeps the spacing of the grid: the engine alone gives up its middle.
std::int64_t OutputGrid::spacing(const DecodedFrame& frame, const Pace& pace, bool on_grid) const {
  const std::optional<SourceAt>& previous = frames_.previous;
  if (pace.free || !previous || previous->epoch != frame.epoch) return 0;
  const std::int64_t gap = std::max<std::int64_t>(pts_gap_us(previous->pts_us, frame.pts_us), 0);
  return on_grid && gap <= kMaxPairGapUs ? gap * pace.factor.den / pace.factor.num : gap;
}

// Late on the master clock (GPU overloaded: 4K ×3, heavy scene): the leading intermediate instants that will
// be past by the time they are ready (one output period further, or after the measured frame latency) are
// skipped, the following ones done; the frame alone if none remains.
void OutputGrid::skip_late(const DecodedFrame& frame, const Factor& factor, Step& step) {
  const std::optional<SourceAt>& previous = frames_.previous;
  if (setup_.clock == nullptr || !step.instants || !previous || previous->epoch != frame.epoch) return;
  const ClockSnapshot now = setup_.clock->snapshot();
  if (!now.valid || now.epoch != frame.epoch || now.rate <= 0.0) return;
  // A frame without a timestamp (kNoPts) is not subtracted: the difference would overflow.
  const std::int64_t period =
      std::max<std::int64_t>(pts_gap_us(previous->pts_us, frame.pts_us), 0) * factor.den / factor.num;
  const std::int64_t ready = ready_media_us(now, host_now_us(), period, shared_.latency_us());
  std::size_t middles = 0;
  for (const core::OutputInstant& at : step.instants->instants()) {
    if (at.is_source()) continue;
    if (step.late == middles && at.pts_us && *at.pts_us < ready) ++step.late;
    ++middles;
  }
  if (step.late > 0) {
    ++late_pairs_;
    late_instants_ += step.late;
    if (setup_.live) setup_.live->count_late();
  }
  step.all_late = middles > 0 && step.late == middles;
  if (step.all_late) step.wanted = 1;
}

// What the free grid knows about the instant: the master clock predicted at the end of the computation
// (measured video latency included), the display's minimum gap and the measured service time, in content
// time.
core::FreeInputs OutputGrid::free_inputs(const DecodedFrame& frame) const {
  core::FreeInputs inputs;
  const std::int64_t at = host_now_us();
  double rate = 1.0;
  const ClockSnapshot now = setup_.clock != nullptr ? setup_.clock->snapshot() : ClockSnapshot{};
  const bool running = now.valid && now.epoch == frame.epoch && now.rate > 0.0;
  if (running) rate = now.rate;
  const std::optional<SourceAt>& previous = frames_.previous;
  const std::int64_t gap =
      previous && previous->epoch == frame.epoch ? pts_gap_us(previous->pts_us, frame.pts_us) : 0;
  setup_.live->free_source_gap(std::llround(static_cast<double>(std::max<std::int64_t>(gap, 0)) / rate));
  const auto [step_real, gap_real] = setup_.live->free_step(at, heavy_);
  const auto media = [rate](std::int64_t real_us) {
    return static_cast<std::int64_t>(std::llround(static_cast<double>(real_us) * rate));
  };
  inputs.min_gap_us = std::max<std::int64_t>(media(gap_real), 1);
  inputs.step_us = media(step_real);
  inputs.need_us = media(setup_.live->free_need(at, heavy_));
  inputs.created = setup_.live->free_created(at);
  inputs.source_reach_us = media(core::kSourceReachUs);
  inputs.max_instants = free_instants_limit(shared_.engines.kind());
  inputs.steady = setup_.live->steady_pacing();
  if (running) {
    inputs.ready_us = ready_media_us(now, at, inputs.min_gap_us, shared_.latency_us());
    // Fixed-rate display: the vsync grid in content time, aligned on the last measured phase.
    if (const auto grid = setup_.live->vsync_grid(at); grid.period_us > 0) {
      inputs.vsync_period_us = media(grid.period_us);
      inputs.vsync_origin_us = now.media_at(grid.anchor_host_us);
    }
  }
  return inputs;
}

void OutputGrid::restart() {
  cadence_.reset();
  free_grid_.reset();
}

// --- The outputs of the pair ---

namespace {

// The planned pts gap between two consecutive instants; 0: unknown (no instant before, missing or decreasing
// pts).
std::int64_t planned_gap(std::int64_t before_us, std::int64_t pts_us) {
  return before_us != kNoPts && pts_us != kNoPts && pts_us > before_us ? pts_us - before_us : 0;
}

}  // namespace

std::int64_t OutputGrid::alone_at(const DecodedFrame& frame, const Step& step, const Pair& pair) {
  if (cadence_ && step.on_grid) cadence_->resync();
  if (!step.free || !step.instants || step.instants->instants().empty()) return frame.pts_us;
  std::optional<std::int64_t> pts = step.instants->instants().front().pts_us;
  if (pair.held && pair.same_epoch && !pair.left_shown) {
    pts = free_grid_.resync_repeated();
  } else if (step.on_grid) {
    pts = free_grid_.resync();
  }
  return pts.value_or(frame.pts_us);
}

std::optional<std::int64_t> OutputGrid::left_at(const Step& step, const Pair& pair,
                                                std::int64_t alone_us) const {
  if (!step.free || !pair.same_epoch || pair.left_shown || pair.held) return std::nullopt;
  // A moving pair that the card reduced to its source is late: it has no room for one more frame.
  if (!step.on_grid && !pair.cut) return std::nullopt;
  return free_grid_.left_before(alone_us);
}

void OutputGrid::plan(const DecodedFrame& frame, const Step& step, const Pair& pair) {
  // Free Fast mode: main counts an instant skipped or dropped as missed, never the gap wanted by the grid (a
  // heavy step of two vsyncs at 165 Hz, a starved pair): each output carries the gap since the previous
  // planned instant, including one skipped for being late.
  const bool gaps = step.free && pair.same_epoch;
  if (!gaps) planned_pts_ = kNoPts;
  const auto gap_to = [&](std::int64_t pts) {
    return gaps ? planned_gap(std::exchange(planned_pts_, pts), pts) : 0;
  };
  owes_ = false;
  plan_.spacing_us = step.spacing_us;
  plan_.outputs = 0;
  plan_.intermediates = 0;
  if (!pair.runs || !step.instants) {
    const std::int64_t pts = alone_at(frame, step, pair);
    if (const std::optional<std::int64_t> left = left_at(step, pair, pts)) {
      plan_.instants[plan_.outputs++] =
          OutputPlan::Instant{.t = 0.0F, .pts_us = *left, .gap_us = gap_to(*left), .left = true};
    }
    plan_.instants[plan_.outputs++] = OutputPlan::Instant{.t = 1.0F, .pts_us = pts, .gap_us = gap_to(pts)};
    return;
  }
  std::size_t skipped = 0;
  for (const core::OutputInstant& at : step.instants->instants()) {
    // Smooth, first pair: the held source itself becomes an instant of the motion toward b.
    const bool source = at.is_source() && !smooth_.leading();
    // The grid's pts, source included (Fast mode on a fixed-rate display: at the vsync, FreeGrid).
    const std::int64_t pts = at.pts_us.value_or(frame.pts_us);
    const std::int64_t gap = gap_to(pts);
    if (!source && skipped < step.late) {  // already late: skipped
      ++skipped;
      continue;
    }
    const double t = smooth_.instant(static_cast<double>(at.t.num) / static_cast<double>(at.t.den));
    plan_.instants[plan_.outputs++] =
        OutputPlan::Instant{.t = source ? 1.0F : static_cast<float>(t),
                            .pts_us = pts,
                            .gap_us = gap,
                            .in_pair = at.is_source() ? core::Ratio{.num = 0, .den = 1} : at.t};
    if (!source) ++plan_.intermediates;
  }
  if (plan_.outputs == 0) {
    // Smooth, all late at ×1.5 or ×2.5, whose grid misses every other source: the hold goes on at the frame,
    // where the frame as is would go back to the held drawing.
    plan_.instants[plan_.outputs++] =
        OutputPlan::Instant{.t = static_cast<float>(smooth_.instant(1.0)), .pts_us = frame.pts_us};
    ++plan_.intermediates;
  }
  ++interpolated_;
  if (setup_.live) setup_.live->count_interpolated();
}

void OutputGrid::account(const DecodedFrame& frame, const PairFacts& facts, int written, std::int64_t lead_us,
                         bool copied) {
  // A pair with one frame, or that loses the others. Reduced to its source by the step alone
  // (FreeGrid::starved), it brings down the service time estimate, which nothing measures any more. An
  // interpolated and computed frame is measured. Any other lone frame (cut, held drawing, copy of a pose)
  // says nothing.
  LonePair lone = LonePair::Source;
  if (free_grid_.starved()) {
    lone = LonePair::Starved;
  } else if (plan_.intermediates == plan_.outputs && !copied) {
    lone = LonePair::Interpolated;
  }
  // The source before the pair is not one of its frames: it counts as shown, not in what the pair costs.
  const int own = written - (plan_.at(0).left ? 1 : 0);
  // GMFSS estimates the pair's motion before its first image, whatever their number.
  const int created = !shared_.engines.gmfss_only() ? -1 : copied ? 0 : static_cast<int>(plan_.intermediates);
  setup_.live->auto_expect(frame.id.value, own, lead_us, heavy_, lone, created);
  if (written > 0) setup_.live->free_produced(written, host_now_us());
  // A moving pair owes at least one interpolated frame. A cut or a held drawing owes none; a pair reduced to
  // its source because the card is late (the Fast mode spacing, or the clock) owes one without carrying it.
  const bool by_design = facts.scores && (pair_cut(facts) || pair_held(facts));
  owes_ = plan_.intermediates > 0 || (behind_ && !by_design);
  if (owes_) setup_.live->count_owed();
}

void OutputGrid::served(std::uint32_t output) const {
  if (owes_ && plan_.at(output).t < 1.0F) setup_.live->count_made();
}

// --- The master clock ---

bool OutputGrid::late(const DecodedFrame& frame, std::uint32_t output) const {
  if (setup_.clock == nullptr) return false;
  const OutputPlan::Instant& instant = plan_.at(output);
  const std::int64_t pts = instant.pts_us != kNoPts ? instant.pts_us : frame.pts_us;
  if (pts == kNoPts) return false;
  const ClockSnapshot now = setup_.clock->snapshot();
  if (!now.valid || now.epoch != frame.epoch || now.rate <= 0.0) return false;
  return pts < ready_media_us(now, host_now_us(), 0, shared_.latency_us());
}

bool OutputGrid::overtaken(const DecodedFrame& frame, const DecodedFrame& next) const {
  if (setup_.clock == nullptr || frame.pts_us == kNoPts || next.pts_us == kNoPts) return false;
  const ClockSnapshot now = setup_.clock->snapshot();
  if (!now.valid || now.epoch != frame.epoch || now.rate <= 0.0) return false;
  return next.pts_us <= ready_media_us(now, host_now_us(), 0, shared_.latency_us());
}

bool OutputGrid::expired(const DecodedFrame& after) const {
  if (setup_.clock == nullptr || (setup_.live && setup_.live->free_active())) return false;
  if (after.pts_us == kNoPts) return false;
  const ClockSnapshot clock = setup_.clock->snapshot();
  if (!clock.valid || clock.epoch != after.epoch || !(clock.rate > 0.0)) return false;
  const auto host = host_now_us();
  // The intermediate frames of the fixed grid come before the right source.
  if (after.pts_us < clock.media_at(host)) return true;
  if (!cadence_) return false;
  // Replaying the grid on a copy leaves the on-demand lane available if the clock realigns.
  auto projected = *cadence_;
  const auto future = projected.push(core::stamp_of(after));
  if (future.event != core::GridEvent::Pair) return false;
  const auto factor = projected.factor();
  const auto period =
      std::max<std::int64_t>(pts_gap_us(frames_.head.pts_us, after.pts_us), 0) * factor.den / factor.num;
  const auto ready = ready_media_us(clock, host, period, shared_.latency_us());
  return std::ranges::none_of(future.instants(), [ready](const core::OutputInstant& at) {
    return !at.is_source() && (!at.pts_us || *at.pts_us >= ready);
  });
}

void OutputGrid::log_late(std::string_view motion) const {
  if (late_pairs_ == 0) return;
  log_channel("gpu")->info("{}: {} pairs late on the clock, {} instants skipped to catch up", motion,
                           late_pairs_, late_instants_);
}

}  // namespace kirari::app::play
