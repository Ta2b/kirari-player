// The gpu stage: the contract is in upscale_stage.h. Here, the arrival of a frame (ingestion, analysis,
// cadence grid, pair measurements and decisions: outputs) and the writing of each of its outputs (produce).
#include "chain/run/upscale_stage.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <format>
#include <utility>

#include "chain/run/rife_plan.h"
#include "chain/run/stage_blame.h"
#include "core/clock.h"
#include "core/log.h"
#include "core/trace.h"
#include "kernels/spec/detect.h"
#include "kernels/spec/rife.h"
#include "kernels/spec/warp.h"

namespace kirari::app::play {

// --- Arrival of a frame ---

std::expected<void, Refusal> UpscaleStage::leave_engine() {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  if (engines_.drba()) {  // DistilDRBA → RIFE: the next frame read ahead by DistilDRBA is no longer used
    for (auto* ticket : {&drba_.after_ticket, &drba_.bridge_ticket}) {
      if (const auto pending = std::exchange(*ticket, std::nullopt)) {
        if (auto taken = ops.scores_take(*pending); !taken) return std::unexpected(std::move(taken.error()));
      }
    }
    drba_.after_scores.reset();
    drba_.after_id.reset();
    drba_.bridge = false;
    drba_.continuous = false;
    drba_.small_taken = false;
  } else {  // RIFE → DistilDRBA: neither is RIFE's next frame and its motion measurement
    if (const std::uint64_t pending = std::exchange(ahead_.ticket, 0); pending != 0) {
      if (auto taken = ops.scores_take(pending); !taken) return std::unexpected(std::move(taken.error()));
    }
    ahead_.id.reset();
    if (auto ok = settle_motion(); !ok) return ok;
  }
  forget_motion();
  return {};
}

void UpscaleStage::analyze_source(const DecodedFrame& frame) {
  if (!frame_stats_ || !setup_.live) return;
  gpu::KernelOps& ops = *setup_.backend->kernels();
  // Finished analyses go to the scenes, in order; a refused analysis is dropped and the next one continues.
  // Its frame is missing from the scenes like a late one: the flash limiter learns it.
  while (!stats_pending_.empty()) {
    auto taken = ops.frame_stats_take(stats_pending_.front().ticket);
    if (!taken) {
      setup_.live->scenes().missed(stats_pending_.front().pts_us);
      stats_pending_.erase(stats_pending_.begin());
      continue;
    }
    if (!*taken) break;
    useful_area_ = ((*taken)->right - (*taken)->left) * ((*taken)->bottom - (*taken)->top);
    setup_.live->scenes().push(stats_pending_.front().pts_us, **taken, stats_pending_.front().transfer);
    stats_pending_.erase(stats_pending_.begin());
  }
  // Two readbacks are still waiting: the oldest is abandoned. Its frame is missing from the scenes; the flash
  // limiter learns it, otherwise a lost bright frame would erase two transitions.
  if (stats_pending_.size() >= gpu::kPendingReadbacks) {
    setup_.live->scenes().missed(stats_pending_.front().pts_us);
    if (stats_dropped_++ == 0)
      log_channel("gpu")->info(
          "frame analysis: a late readback abandoned (the next ones are "
          "no longer logged)");
    stats_pending_.erase(stats_pending_.begin());
  }
  const kernels::FrameTransfer transfer = frame.color.transfer == Transfer::Pq ? kernels::FrameTransfer::Pq
                                          : frame.color.transfer == Transfer::Hlg
                                              ? kernels::FrameTransfer::Hlg
                                              : kernels::FrameTransfer::Sdr;
  auto ticket = ops.frame_stats_start(frames_.now().rgb->tensor(), transfer);
  if (!ticket) {
    frame_stats_ = false;
    stats_pending_.clear();
    return;
  }
  stats_pending_.push_back({.ticket = *ticket, .pts_us = frame.pts_us, .transfer = transfer});
}

std::expected<std::optional<core::CadenceStep>, Refusal> UpscaleStage::advance_cadence(
    const DecodedFrame& frame, Factor factor, bool free_mode) {
  std::optional<core::CadenceStep> step;
  if (free_mode) {
    cadence_.reset();
    step = free_grid_.push(core::stamp_of(frame), free_inputs(frame));
  } else if (factor.num > factor.den && valid_factor(factor)) {
    if (!cadence_) {
      auto made = core::CadenceAccumulator::create({.num = factor.num, .den = factor.den});
      if (!made) return std::unexpected(std::move(made.error()));
      cadence_.emplace(*made);
      cadence_factor_ = factor;
    } else if (cadence_factor_ != factor) {
      // A factor changed during playback: the grid keeps its phase (no jump in pace).
      if (auto moved = cadence_->retarget({.num = factor.num, .den = factor.den}); !moved)
        return std::unexpected(std::move(moved.error()));
      cadence_factor_ = factor;
    }
    step = cadence_->push(core::stamp_of(frame));
  } else {
    cadence_.reset();
  }
  if (!free_mode) free_grid_.reset();
  return step;
}

std::expected<void, Refusal> UpscaleStage::ingest_arrival(const DecodedFrame& frame,
                                                          const gpu::IngestSpec& spec) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  lane_.use(gpu::Lane::Measure);  // ingestion, pair measurements, next frame ahead
  next_source(frame);
  rife_in_pair_ = false;  // the frames of rife_in() are those of the previous pair
  if (auto ok = engines_.follow(frame, frames_.previous, [this] { return leave_engine(); }); !ok) return ok;
  const bool ingested =
      engines_.looks_ahead() && take_ahead(frame, spec);  // already, behind the previous one
  if (drba()) {
    if (auto ok = drba_arrive(frame, spec); !ok) return std::unexpected(std::move(ok.error()));
  } else if (!ingested) {
    auto debanded = ingest_source(frame, spec, frames_.now().rgb->tensor());
    if (!debanded) return std::unexpected(std::move(debanded.error()));
    frames_.debanded = *debanded;
  }
  // The analysis reads the stabilized frame: after TemporalFix's deferred pass (temporal_settle).
  if (!temporal_defers()) analyze_source(frame);
  if (frames_.now().reduced && !ingested && !std::exchange(drba_.small_taken, false)) {  // downscaled by Area
    if (auto ok = ops.ingest(frame, gpu::IngestSpec{}, frames_.now().reduced->tensor()); !ok)
      return std::unexpected(std::move(ok.error()));
  }
  return {};
}

std::size_t UpscaleStage::count_late_instants(const DecodedFrame& frame, Factor factor,
                                              const core::CadenceStep& step, bool free_mode,
                                              std::uint32_t& wanted) {
  // Late on the master clock (GPU overloaded: 4K ×3, heavy scene): the leading intermediate instants that
  // will be past by the time they are ready (one output period further, or after the measured frame latency)
  // are skipped, the following ones done; the frame alone if none remains.
  if (free_mode || setup_.clock == nullptr || !frames_.previous || frames_.previous->epoch != frame.epoch)
    return 0;
  const ClockSnapshot now = setup_.clock->snapshot();
  if (!now.valid || now.epoch != frame.epoch || now.rate <= 0.0) return 0;
  // A frame without a timestamp (kNoPts) is not subtracted: the difference would overflow.
  const std::int64_t period =
      std::max<std::int64_t>(pts_gap_us(frames_.previous->pts_us, frame.pts_us), 0) * factor.den / factor.num;
  const std::int64_t ready = ready_media_us(now, host_now_us(), period, shared_.latency_us());
  std::size_t late = 0;
  std::size_t middles = 0;
  for (const core::OutputInstant& at : step.instants()) {
    if (at.is_source()) continue;
    if (late == middles && at.pts_us && *at.pts_us < ready) ++late;
    ++middles;
  }
  if (late > 0) {
    ++late_pairs_;
    late_instants_ += late;
    if (setup_.live) setup_.live->count_late();
  }
  if (middles > 0 && late == middles) {
    wanted = 1;
    if (gmfss_only() && gmfss_.ahead_adopted) ++gmfss_.ahead_adopted_all_late;
  }
  return late;
}

std::expected<std::int64_t, Refusal> UpscaleStage::measure_pair(const DecodedFrame& frame, PairFacts& facts) {
  if (!facts.same_epoch) forget_motion();  // start or jump: the previous motion no longer says anything
  // DistilDRBA also measures a "source only" pair (factor 1): without it, the next pair would not have the
  // measurements of the side before. SPAN alone and SPAN tiles: every pair, at N = 1 too.
  if (!(facts.factor > 1 || drba() || reuse_.measures_pairs()) || !facts.same_epoch) return 0;
  const auto asked = std::chrono::steady_clock::now();
  auto scores = drba() ? drba_scores(frame) : pair_scores();
  // Only the last waits: the final log summarizes them, memory stays bounded.
  const auto waited =
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - asked).count();
  keep_scores_wait(waited);
  if (!scores) return std::unexpected(std::move(scores.error()));
  facts.scores = *scores;
  judge_cuts(frame, facts);
  count_measured(facts);
  mark_pair(frame, facts);
  return waited;
}

void UpscaleStage::fill_instants(const DecodedFrame& frame, const core::CadenceStep* step, bool runs,
                                 std::size_t late) {
  // The frame alone if interpolation is not running; the grid then restarts from it.
  outputs_ = 1;
  intermediates_ = 0;
  middles_done_ = 0;
  middle_rank_ = 0;
  instants_[0] = Instant{.t = 1.0F, .pts_us = frame.pts_us};
  if (!runs || step == nullptr) return;
  outputs_ = 0;
  std::size_t skipped = 0;
  for (const core::OutputInstant& at : step->instants()) {
    // Smooth, first pair: the held source itself becomes an instant of the motion toward b.
    const bool source = at.is_source() && !smooth_first_;
    if (!source && skipped < late) {  // already late: skipped
      ++skipped;
      continue;
    }
    double t = static_cast<double>(at.t.num) / static_cast<double>(at.t.den);
    if (smooth_first_ || (smooth_second_ && !source)) t = smooth_hold_u(t, smooth_rank_, smooth_hold_);
    // The grid's pts, source included (Fast mode on a fixed-rate display: at the vsync, FreeGrid).
    instants_[outputs_++] =
        Instant{.t = source ? 1.0F : static_cast<float>(t), .pts_us = at.pts_us.value_or(frame.pts_us)};
    if (!source) ++intermediates_;
  }
  ++interpolated_;
  if (setup_.live) setup_.live->count_interpolated();
}

std::expected<void, Refusal> UpscaleStage::settle_span(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                                       const PairFacts& facts) {
  // Keep the poses: the previous pair counts if it really precedes this one; a held pair (identical drawing)
  // did not move. This pair's motion goes into the other buffer.
  before_ = facts.same_epoch ? now_ : PairMotion::Unknown;
  const bool held = held_pair(facts);
  now_ = held ? PairMotion::Still : PairMotion::Unknown;
  // Held drawing: the anchor's upscaled frame serves this one, without a SPAN pass. The series is judged
  // against the anchor and not pair by pair: a slow fade does not freeze the image (upscale_reuse.h).
  auto reused = reuses_span(frame, facts, held, spec.reduce);
  if (!reused) return std::unexpected(std::move(reused.error()));
  reuse_span_ = *reused;
  pick_span_buffer();
  // Deferred TemporalFix: a reused held drawing is not shown, its pass is avoided.
  if (temporal_defers()) {
    if (auto ok = temporal_settle(frame, reuse_span_); !ok) return std::unexpected(std::move(ok.error()));
    analyze_source(frame);
  }
  return {};
}

void UpscaleStage::record_pair_flags(const DecodedFrame& frame, const PairFacts& facts, bool free_mode,
                                     bool runs, std::int64_t lead_us) {
  // After a held drawing, b appears at 1/2 without a pass or warp (poses_copy): a single frame written.
  copy_pair_ = runs && setup_.skip_held && by_motion() && setup_.live && setup_.live->keep_poses() &&
               before_ == PairMotion::Still && intermediates_ > 0;
  copy_written_ = false;
  b_shown_ = false;
  late_fate_now_ = setup_.late_fate && free_mode && !copy_pair_ && setup_.clock != nullptr;
  // Held drawing that takes over the previous frame's upscale, whose frame is on screen: the source is bit
  // for bit the one displayed, neither written nor presented.
  held_same_ = setup_.skip_held && !runs && outputs_ == 1 && reuse_span_ && shown_source_;
  const int written = copy_pair_ ? 1 : held_same_ ? 0 : static_cast<int>(outputs_);
  // A single entry per pair: a second one, with the same identifier, would hide the heavy flag.
  if (free_mode && facts.same_epoch) {
    expect_pair(frame.id.value, written, lead_us, true, runs);
    count_free(facts, written, free_grid_.starved());
  }
}

std::expected<std::uint32_t, Refusal> UpscaleStage::finish_pair_setup(const DecodedFrame& frame,
                                                                      const gpu::IngestSpec& spec,
                                                                      const PairFacts& facts, bool free_mode,
                                                                      bool runs, std::int64_t lead_us) {
  record_pair_flags(frame, facts, free_mode, runs, lead_us);
  if (intermediates_ > 0) mid_ ^= 1U;
  if (intermediates_ > 0 && !copy_pair_ && (setup_.rife != nullptr || by_motion())) {
    if (auto ok = blame_motion(prepare_rife_input()); !ok) return std::unexpected(std::move(ok.error()));
  }
  spanned_now_ = false;  // SPAN of this frame: at its first use (span_current)
  span_body_queued_ = false;
  span_body_enqueued_us_ = 0;
  if (auto ok = before_next(frame, spec, facts); !ok) return std::unexpected(std::move(ok.error()));
  // Before RIFE and SPAN of this frame: the next frame, if it is waiting, ingested and measured. SPAN alone,
  // the lead only serves the measurement: a refusal waits for the arrival of the next frame, which will
  // report it again.
  ahead_.ticket = 0;
  if (auto ok = engines_.looks_ahead() ? look_ahead(frame, spec) : std::expected<void, Refusal>{};
      !ok && !reuse_.alone)
    return std::unexpected(std::move(ok.error()));
  // RIFE passes without a slot (upscale_early.cpp).
  return blame_motion(run_early()).transform([this] { return outputs_; });
}

std::expected<UpscaleStage::GridChoice, Refusal> UpscaleStage::plan_grid(const DecodedFrame& frame) {
  Factor factor = interpolates() ? setup_.rife_factor : Factor{};
  if (interpolates() && setup_.live) factor = setup_.live->factor_now();
  const bool hidden = setup_.live != nullptr && setup_.live->quiet();  // or the interface first
  if (hidden) factor = Factor{};
  // Fast mode: no factor, the pair's grid comes from the predicted clock and the service time.
  const bool free_mode = interpolates() && setup_.live && setup_.live->free_active() && !hidden;
  // Anticipated strong motion: the middle measurement of the previous pair, read back before this one's grid,
  // says whether it will be heavy (RIFE at every instant); the free grid then plans its gap accordingly.
  heavy_pair_ = false;
  if (free_mode && by_motion()) {
    if (auto ok = settle_motion(); !ok) return std::unexpected(std::move(ok.error()));
    heavy_pair_ = strong_motion_;
  }
  auto advanced = advance_cadence(frame, factor, free_mode);
  if (!advanced) return std::unexpected(std::move(advanced.error()));
  GridChoice grid{.free_mode = free_mode, .step = *advanced};
  grid.on_grid = grid.step && grid.step->event == core::GridEvent::Pair && !grid.step->instants().empty() &&
                 !grid.step->instants().front().is_source();
  // ×N requested, rounded up (×1.5 counts as ×2); 1: no interpolation.
  grid.wanted = grid.on_grid ? static_cast<std::uint32_t>((factor.num + factor.den - 1) / factor.den) : 1;
  if (free_mode) grid.wanted = grid.on_grid ? 2U : 1U;
  if (grid.on_grid) grid.late = count_late_instants(frame, factor, *grid.step, free_mode, grid.wanted);
  return grid;
}

std::expected<std::uint32_t, Refusal> UpscaleStage::outputs(const DecodedFrame& frame) {
  KIRARI_TRACE("upscale.outputs");
  if (frame.width != setup_.source_width || frame.height != setup_.source_height) {
    return refuse(RefusalCode::SourceResized,
                  std::format("{}x{} (the chain was at {}x{})", frame.width, frame.height,
                              setup_.source_width, setup_.source_height));
  }
  const gpu::IngestSpec spec{.reduce = setup_.live ? setup_.live->reduction() : gpu::Reduction{}};
  if (auto ok = ingest_arrival(frame, spec); !ok) return std::unexpected(std::move(ok.error()));
  auto planned = plan_grid(frame);
  if (!planned) return std::unexpected(std::move(planned.error()));
  const GridChoice& grid = *planned;
  PairFacts facts{.factor = grid.wanted,
                  .same_epoch = frames_.previous && frames_.previous->epoch == frame.epoch,
                  .gap_us = frames_.previous ? pts_gap_us(frames_.previous->pts_us, frame.pts_us) : 0,
                  .useful_area = useful_area_};
  auto lead_us = measure_pair(frame, facts);
  if (!lead_us) return std::unexpected(std::move(lead_us.error()));
  // Smooth: decisions from the pair measurements (upscale_smooth.cpp).
  smooth_advance(frame, facts, grid.on_grid);
  if (auto ok = smooth_decide(frame, spec, facts, grid.on_grid); !ok)
    return std::unexpected(std::move(ok.error()));
  const bool runs = grid.on_grid && (smooth_first_ || rife_runs(facts));
  // Auto mode: only the pairs that loaded the GPU say whether it keeps up; at ×1 nothing runs, time alone
  // counts. Scene cut or held drawing: no verdict, but the engine lives. Only a new epoch (seek, reload)
  // starts the measurement over: a source skipped for lateness leaves no pair, but the card is still behind.
  const bool new_epoch = !seen_epoch_ || *seen_epoch_ != frame.epoch;
  seen_epoch_ = frame.epoch;
  if (interpolates() && setup_.live && new_epoch) setup_.live->auto_settle(host_now_us());
  uninterpolated_ =
      grid.on_grid && !runs && facts.factor > 1 && facts.scores && (pair_cut(facts) || pair_held(facts));
  resync_grids(grid.on_grid && !runs, grid.free_mode);
  const core::CadenceStep* step = grid.step ? &*grid.step : nullptr;
  fill_instants(frame, step, runs, grid.late);
  plan_gaps(frame, runs ? step : nullptr, grid.late, grid.free_mode && facts.same_epoch);
  if (auto ok = settle_span(frame, spec, facts); !ok) return std::unexpected(std::move(ok.error()));
  return finish_pair_setup(frame, spec, facts, grid.free_mode, runs, *lead_us);
}

std::expected<void, Refusal> UpscaleStage::before_next(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                                       const PairFacts& facts) {
  if (auto ok = span_b_early(); !ok) return ok;
  if (!drba()) return {};
  // Measured and without a cut, the pair leaves a as the frame before for the next pair.
  drba_.continuous = facts.scores.has_value() && !pair_cut(facts);
  return drba_next(frame, spec, facts.same_epoch);
}

// --- Free grid and skipped frames ---

// What the free grid knows about the instant: the master clock predicted at the end of the computation
// (measured video latency included), the display's minimum gap and the measured service time, in content
// time.
core::FreeInputs UpscaleStage::free_inputs(const DecodedFrame& frame) const {
  core::FreeInputs inputs;
  const std::int64_t at = host_now_us();
  const auto [step_real, gap_real] = setup_.live->free_step(at, heavy_pair_);
  double rate = 1.0;
  const ClockSnapshot now = setup_.clock != nullptr ? setup_.clock->snapshot() : ClockSnapshot{};
  const bool running = now.valid && now.epoch == frame.epoch && now.rate > 0.0;
  if (running) rate = now.rate;
  const auto media = [rate](std::int64_t real_us) {
    return static_cast<std::int64_t>(std::llround(static_cast<double>(real_us) * rate));
  };
  inputs.min_gap_us = std::max<std::int64_t>(media(gap_real), 1);
  inputs.step_us = media(step_real);
  inputs.max_instants = free_instants_limit(engines_.kind());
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

bool UpscaleStage::passed(const DecodedFrame& frame, const DecodedFrame& next) {
  if (setup_.clock == nullptr || frame.pts_us == kNoPts || next.pts_us == kNoPts) return false;
  const ClockSnapshot now = setup_.clock->snapshot();
  if (!now.valid || now.epoch != frame.epoch || now.rate <= 0.0) return false;
  // The next frame will be past when this one would be ready: this one would never appear.
  if (next.pts_us > ready_media_us(now, host_now_us(), 0, shared_.latency_us())) return false;
  // What follows restarts from the next frame, as at the start of an epoch: neither pair nor cadence grid
  // goes over the skipped frame. DistilDRBA keeps it as the frame before (keep_skipped).
  frames_.previous.reset();
  cadence_.reset();
  free_grid_.reset();
  drba_.continuous = false;
  keep_skipped(frame);
  ++skipped_;
  if (setup_.live) {
    setup_.live->count_skipped();
    // Fast mode: the skipped source owed its pair, which carries nothing ("Turn off interpolation if the
    // card cannot keep up", motion_cut.h).
    if (interpolates() && setup_.live->free_active()) setup_.live->count_owed(0);
  }
  return true;
}

// --- Writing the outputs ---

std::expected<RingStage::Output, Refusal> UpscaleStage::produce_source(const DecodedFrame& frame,
                                                                       std::int64_t pts_us,
                                                                       std::uint32_t slot,
                                                                       const gpu::RingWrite& sync) {
  lane_.use(gpu::Lane::Upscale);
  std::expected<void, Refusal> ok;
  if (warps_spanned()) {
    ok = span_current().and_then([&] { return write_slot(spanned(frames_.current()), slot, sync); });
  } else if (reuse_span_ && output_has_source_) {
    ok = write_slot(output_->tensor(), slot, sync);  // SPAN of the previous frame, identical
  } else {
    ok = finish(frames_.now().rgb->tensor(), slot, sync);
  }
  if (!ok) return std::unexpected(std::move(ok.error()));
  output_has_source_ = setup_.engine != nullptr;
  shown_source_ = true;
  frames_.close_pair();
  return source_output(pts_us != kNoPts ? pts_us : frame.pts_us, frame.id);
}

std::expected<void, Refusal> UpscaleStage::interpolate_unspanned(std::uint32_t output, float t) {
  if (!by_motion() && !drba()) return interpolate_image(t);
  if (drba_motion()) return interpolate_drba_motion(output, false, Target{.tensor = &middle()});
  if (drba()) return interpolate_drba(output);
  const gpu::Tensor& now = frames_.now().rgb->tensor();
  return interpolate_by_motion(output, frames_.before().rgb->tensor(), smooth_first_ ? smooth_b_rgb() : now,
                               Target{.tensor = &middle()});
}

std::expected<RingStage::Output, Refusal> UpscaleStage::produce_spanned_middle(const DecodedFrame& frame,
                                                                               std::uint32_t output,
                                                                               std::uint32_t slot,
                                                                               const gpu::RingWrite& sync,
                                                                               Output made) {
  const gpu::RingTarget ring{.slot = &setup_.slots[slot], .sync = sync};
  const Target out = ring_direct_ ? Target{.ring = &ring} : Target{.tensor = &middle_out()};
  if (smooth_first_) {
    if (auto ok = span_smooth_b(); !ok) return std::unexpected(std::move(ok.error()));
  }
  const gpu::Tensor& b_spanned =
      smooth_first_ ? spanned_[span_ahead_buf_]->tensor() : spanned(frames_.current());
  if (auto ok = blame_motion(
          drba_motion() ? interpolate_drba_motion(output, true, out)
                        : interpolate_by_motion(output, spanned(frames_.current() ^ 1U), b_spanned, out));
      !ok) {
    return std::unexpected(std::move(ok.error()));
  }
  lane_.use(gpu::Lane::Upscale);
  if (out.tensor != nullptr) {
    if (auto ok = write_slot(*out.tensor, slot, sync); !ok) return std::unexpected(std::move(ok.error()));
  }
  if (output + 1 >= outputs_) frames_.close_pair();
  made.repeated = drba_held_;
  made.graded = pair_graded();
  return held_b(made, frame, output);
}

std::expected<RingStage::Output, Refusal> UpscaleStage::produce_direct_middle(const DecodedFrame& frame,
                                                                              std::uint32_t output,
                                                                              std::uint32_t slot,
                                                                              const gpu::RingWrite& sync,
                                                                              Output made) {
  const gpu::RingTarget ring{.slot = &setup_.slots[slot], .sync = sync};
  const gpu::Tensor& now = frames_.now().rgb->tensor();
  if (auto ok =
          blame_motion(interpolate_by_motion(output, frames_.before().rgb->tensor(),
                                             smooth_first_ ? smooth_b_rgb() : now, Target{.ring = &ring}));
      !ok)
    return std::unexpected(std::move(ok.error()));
  lane_.use(gpu::Lane::Upscale);
  output_has_source_ = false;
  if (output + 1 >= outputs_) frames_.close_pair();
  made.repeated = drba_held_;
  return held_b(made, frame, output);
}

std::expected<RingStage::Output, Refusal> UpscaleStage::produce(const DecodedFrame& frame,
                                                                std::uint32_t output, std::uint32_t slot,
                                                                std::uint64_t wait_value,
                                                                std::uint64_t signal_value) {
  KIRARI_TRACE("upscale.produce");
  if (span_body_enqueued_us_ > 0) {
    span_body_headroom_us_ += host_now_us() - std::exchange(span_body_enqueued_us_, 0);
    ++span_body_seen_;
  }
  const Instant& instant = instants_[std::min<std::size_t>(output, instants_.size() - 1)];
  if (late_fate_now_ && instant_late(frame, output))
    ++late_computed_;  // between fate and here: must not
                       // happen
  const gpu::RingWrite sync{.wait_value = wait_value, .signal_value = signal_value};
  const bool b_early = copy_pair_ && instant.t < 1.0F;  // b written at an intermediate instant
  if (instant.t >= 1.0F || b_early) return produce_source(frame, instant.pts_us, slot, sync);
  // Intermediate frame, between the previous one and this one (rife_runs asks for the previous one).
  if (!frames_.previous) return refuse(RefusalCode::SequenceOrder, "RIFE: no previous frame");
  middle_rank_ = middles_done_++;
  Output made{.pts_us = instant.pts_us,
              .left = frames_.previous->id,
              .right = smooth_first_ ? smooth_b_.id : frame.id,
              .debanded = frames_.debanded};
  drba_held_ = false;
  shown_source_ = false;
  lane_.use(gpu::Lane::Interpolate);
  next_middle();  // the other buffer: SPAN or the ring write may still be reading the previous one
  if (warps_spanned()) return produce_spanned_middle(frame, output, slot, sync, made);
  if (by_motion() && ring_direct_) return produce_direct_middle(frame, output, slot, sync, made);
  if (auto ok = blame_motion(interpolate_unspanned(output, instant.t)); !ok)
    return std::unexpected(std::move(ok.error()));
  lane_.use(gpu::Lane::Upscale);
  if (auto ok = finish(middle(), slot, sync); !ok) return std::unexpected(std::move(ok.error()));
  output_has_source_ = false;
  // ×1.5: the frame is not on this pair's grid, it only serves as the next one.
  if (output + 1 >= outputs_) frames_.close_pair();
  made.repeated = drba_held_;
  return held_b(made, frame, output);
}

}  // namespace kirari::app::play
