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
    if (auto ok = ahead_.forget(); !ok) return ok;
    if (auto ok = motion_.settle(); !ok) return ok;
  }
  motion_.forget();
  return {};
}

std::expected<void, Refusal> UpscaleStage::ingest_arrival(const DecodedFrame& frame,
                                                          const gpu::IngestSpec& spec) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  lane_.use(gpu::Lane::Measure);  // ingestion, pair measurements, next frame ahead
  frames_.arrive(frame);
  gmfss_.pair_ready = false;  // another working frame at the head: the pair must be redone
  passes_.new_pair();
  if (auto ok = engines_.follow(frame, frames_.previous, [this] { return leave_engine(); }); !ok) return ok;
  const bool ingested =
      engines_.looks_ahead() && ahead_.take(frame, spec);  // already, behind the previous one
  adopt_gmfss_ahead(frame, ingested);
  if (drba()) {
    if (auto ok = drba_arrive(frame, spec); !ok) return std::unexpected(std::move(ok.error()));
  } else if (!ingested) {
    auto debanded = temporal_.ingest(frame, spec, frames_.now().rgb->tensor());
    if (!debanded) return std::unexpected(std::move(debanded.error()));
    frames_.debanded = *debanded;
  }
  // The analysis reads the stabilized frame: after TemporalFix's deferred pass (temporal_settle).
  if (!temporal_.defers()) analysis_.start(frame, frames_.now().rgb->tensor());
  if (frames_.now().reduced && !ingested && !std::exchange(drba_.small_taken, false)) {  // downscaled by Area
    if (auto ok = ops.ingest(frame, gpu::IngestSpec{}, frames_.now().reduced->tensor()); !ok)
      return std::unexpected(std::move(ok.error()));
  }
  return {};
}

std::expected<std::int64_t, Refusal> UpscaleStage::measure_pair(const DecodedFrame& frame, PairFacts& facts) {
  if (!facts.same_epoch) motion_.forget();  // start or jump: the previous motion no longer says anything
  // DistilDRBA also measures a "source only" pair (factor 1): without it, the next pair would not have the
  // measurements of the side before. SPAN alone and SPAN tiles: every pair, at N = 1 too.
  if (!(facts.factor > 1 || drba() || span_.measures_pairs()) || !facts.same_epoch) return 0;
  const auto asked = std::chrono::steady_clock::now();
  auto scores = drba() ? drba_scores(frame) : ahead_.scores();
  // Only the last waits: the final log summarizes them, memory stays bounded.
  const auto waited =
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - asked).count();
  keep_scores_wait(waited);
  if (!scores) return std::unexpected(std::move(scores.error()));
  facts.scores = *scores;
  pairs_.judge(frame, facts);
  if (pair_cut(facts)) motion_.forget();
  return waited;
}

std::expected<void, Refusal> UpscaleStage::settle_span(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                                       const PairFacts& facts) {
  // Keep the poses: the previous pair counts if it really precedes this one.
  const bool held = !pair_cut(facts) && pair_held(facts);
  motion_.new_pair(facts.same_epoch, held);
  // Held drawing: the anchor's upscaled frame serves this one, without a SPAN pass. The series is judged
  // against the anchor and not pair by pair: a slow fade does not freeze the image (upscale_reuse.h).
  auto reused = span_.settle(frame, facts,
                             {.held = held,
                              .reduce = spec.reduce,
                              .intermediates = plan_.intermediates,
                              .shown_source = shown_source_});
  if (!reused) return std::unexpected(std::move(reused.error()));
  // Deferred TemporalFix: a reused held drawing is not shown, its pass is avoided.
  if (temporal_.defers()) {
    if (auto ok = temporal_.settle(frame, *reused); !ok) return std::unexpected(std::move(ok.error()));
    analysis_.start(frame, frames_.now().rgb->tensor());
  }
  return {};
}

void UpscaleStage::record_pair_flags(const DecodedFrame& frame, const PairFacts& facts, bool free_mode,
                                     bool runs, std::int64_t lead_us) {
  // After a held drawing, b appears at 1/2 without a pass or warp (poses_copy): a single frame written.
  copy_pair_ = runs && setup_.skip_held && by_motion() && setup_.live && setup_.live->keep_poses() &&
               motion_.before_held() && plan_.intermediates > 0;
  copy_written_ = false;
  b_shown_ = false;
  late_fate_now_ = setup_.late_fate && free_mode && !copy_pair_ && setup_.clock != nullptr;
  // Held drawing that takes over the previous frame's upscale, whose frame is on screen: the source is bit
  // for bit the one displayed, neither written nor presented.
  held_same_ = setup_.skip_held && !runs && plan_.outputs == 1 && span_.reused() && shown_source_;
  const int written = copy_pair_ ? 1 : held_same_ ? 0 : static_cast<int>(plan_.outputs);
  // A single entry per pair: a second one, with the same identifier, would hide the heavy flag.
  if (free_mode && facts.same_epoch) {
    grid_.account(frame, facts, written, lead_us, copy_pair_);
  }
}

std::expected<std::uint32_t, Refusal> UpscaleStage::finish_pair_setup(const DecodedFrame& frame,
                                                                      const gpu::IngestSpec& spec,
                                                                      const PairFacts& facts, bool free_mode,
                                                                      bool runs, std::int64_t lead_us) {
  record_pair_flags(frame, facts, free_mode, runs, lead_us);
  if (plan_.intermediates > 0) motion_.next_middle();
  if (plan_.intermediates > 0 && !copy_pair_ && (setup_.rife != nullptr || by_motion())) {
    if (auto ok = blame_motion(passes_.prepare(motion_.first_instant())); !ok)
      return std::unexpected(std::move(ok.error()));
  }
  if (auto ok = before_next(frame, spec, facts); !ok) return std::unexpected(std::move(ok.error()));
  // Before RIFE and SPAN of this frame: the next frame, if it is waiting, ingested and measured. SPAN alone,
  // the lead only serves the measurement: a refusal waits for the arrival of the next frame, which will
  // report it again.
  if (auto ok = engines_.looks_ahead() ? ahead_.look(frame, spec, span_.measures_pairs())
                                       : std::expected<void, Refusal>{};
      !ok && !engines_.span_alone())
    return std::unexpected(std::move(ok.error()));
  // RIFE passes without a slot (upscale_early.cpp).
  return blame_motion(run_early()).transform([this] { return plan_.outputs; });
}

std::expected<void, Refusal> UpscaleStage::run_early() {
  if (auto ok = motion_.early(!late_fate_now_ && !copy_pair_); !ok) return ok;
  if (gmfss_only()) {
    if (auto ok = run_gmfss_early(); !ok) return ok;
  }
  return run_gmfss_ahead();  // behind all the work of the current pair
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
  const OutputGrid::Pace pace = grid_.pace();
  // Fast mode, anticipated strong motion: the middle measurement of the previous pair, read back before this
  // one's grid, says whether it will be heavy (RIFE at every instant).
  const bool anticipates = pace.free && by_motion();
  if (anticipates) {
    if (auto ok = motion_.settle(); !ok) return std::unexpected(std::move(ok.error()));
  }
  const auto grid = grid_.advance(frame, pace, anticipates && motion_.strong());
  if (!grid) return std::unexpected(grid.error());
  if (grid->all_late && gmfss_only() && gmfss_.ahead_adopted) ++gmfss_.ahead_adopted_all_late;
  PairFacts facts{.factor = grid->wanted,
                  .same_epoch = frames_.previous && frames_.previous->epoch == frame.epoch,
                  .gap_us = frames_.previous ? pts_gap_us(frames_.previous->pts_us, frame.pts_us) : 0,
                  .useful_area = analysis_.useful_area()};
  auto lead_us = measure_pair(frame, facts);
  if (!lead_us) return std::unexpected(std::move(lead_us.error()));
  // Smooth: decisions from the pair measurements (upscale_smooth.cpp).
  // b's SPAN buffer may receive that of a copy that no longer takes over a's: b redoes its own.
  if (smooth_.advance(frame, facts, grid->on_grid)) span_.forget_ahead();
  if (auto ok = smooth_.decide(frame, spec, facts, grid->on_grid, motion_.last_held()); !ok)
    return std::unexpected(std::move(ok.error()));
  const bool runs = grid->on_grid && (smooth_.leading() || rife_runs(facts));
  // Auto mode: only the pairs that loaded the GPU say whether it keeps up; at ×1 nothing runs, time alone
  // counts. Scene cut or held drawing: no verdict, but the engine lives. Only a new epoch (seek, reload)
  // starts the measurement over: a source skipped for lateness leaves no pair, but the card is still behind.
  const bool new_epoch = !seen_epoch_ || *seen_epoch_ != frame.epoch;
  seen_epoch_ = frame.epoch;
  if (interpolates() && setup_.live && new_epoch) setup_.live->auto_settle(host_now_us());
  uninterpolated_ =
      grid->on_grid && !runs && facts.factor > 1 && facts.scores && (pair_cut(facts) || pair_held(facts));
  grid_.plan(frame, *grid, runs, facts.same_epoch);
  middles_done_ = 0;
  if (auto ok = settle_span(frame, spec, facts); !ok) return std::unexpected(std::move(ok.error()));
  return finish_pair_setup(frame, spec, facts, grid->free, runs, *lead_us);
}

std::expected<void, Refusal> UpscaleStage::before_next(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                                       const PairFacts& facts) {
  // B is on the grid: even if all instants become Late, late() prepares its SPAN for the next pair.
  const bool b_written = plan_.intermediates > 0 && plan_.at(plan_.outputs - 1).t >= 1.0F && !copy_pair_;
  if (auto ok = span_.early(b_written); !ok) return ok;
  if (!drba()) return {};
  // Measured and without a cut, the pair leaves a as the frame before for the next pair.
  drba_.continuous = facts.scores.has_value() && !pair_cut(facts);
  return drba_next(frame, spec, facts.same_epoch);
}

// --- Skipped frames ---

bool UpscaleStage::passed(const DecodedFrame& frame, const DecodedFrame& next) {
  if (!grid_.overtaken(frame, next)) return false;
  // What follows restarts from the next frame, as at the start of an epoch: neither pair nor cadence grid
  // goes over the skipped frame. DistilDRBA keeps it as the frame before (keep_skipped).
  frames_.previous.reset();
  grid_.restart();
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

RingStage::Output UpscaleStage::source_output(std::int64_t pts_us, SourceId id) const {
  return Output{.pts_us = pts_us,
                .left = id,
                .right = id,
                .uninterpolated = uninterpolated_,
                .debanded = frames_.debanded,
                .graded = span_.source_graded()};
}

std::expected<RingStage::Output, Refusal> UpscaleStage::produce_source(const DecodedFrame& frame,
                                                                       std::int64_t pts_us,
                                                                       std::uint32_t slot,
                                                                       const gpu::RingWrite& sync) {
  lane_.use(gpu::Lane::Upscale);
  if (auto ok = span_.write_source(slot, sync); !ok) return std::unexpected(std::move(ok.error()));
  shown_source_ = true;
  frames_.close_pair();
  return source_output(pts_us != kNoPts ? pts_us : frame.pts_us, frame.id);
}

std::expected<void, Refusal> UpscaleStage::interpolate_unspanned(std::uint32_t output, float t) {
  if (!by_motion() && !drba()) return gmfss_only() ? run_gmfss(t, middle()) : passes_.image(t, middle());
  if (drba_motion()) return interpolate_drba_motion(output, Target{.tensor = &middle()});
  if (drba()) return interpolate_drba(output);
  return motion_.interpolate(output, middles_done_ == 1,
                             {.a = frames_.before().rgb->tensor(), .b = smooth_.right().rgb->tensor()},
                             Target{.tensor = &middle()});
}

std::expected<RingStage::Output, Refusal> UpscaleStage::produce_spanned_middle(const DecodedFrame& frame,
                                                                               std::uint32_t output,
                                                                               std::uint32_t slot,
                                                                               const gpu::RingWrite& sync,
                                                                               Output made) {
  const gpu::RingTarget ring = writer_.target(slot, sync);
  const Target out = writer_.direct() ? Target{.ring = &ring} : Target{.tensor = &middle_out()};
  if (auto ok = span_.smooth_right(); !ok) return std::unexpected(std::move(ok.error()));
  if (auto ok =
          blame_motion(drba_motion() ? interpolate_drba_motion(output, out)
                                     : motion_.interpolate(output, middles_done_ == 1, span_.sources(), out));
      !ok) {
    return std::unexpected(std::move(ok.error()));
  }
  lane_.use(gpu::Lane::Upscale);
  if (out.tensor != nullptr) {
    if (auto ok = writer_.write(*out.tensor, slot, sync); !ok) return std::unexpected(std::move(ok.error()));
  }
  if (plan_.last(output)) frames_.close_pair();
  made.repeated = drba_held_;
  made.graded = span_.pair_graded();
  return held_b(made, frame, output);
}

std::expected<RingStage::Output, Refusal> UpscaleStage::produce_direct_middle(const DecodedFrame& frame,
                                                                              std::uint32_t output,
                                                                              std::uint32_t slot,
                                                                              const gpu::RingWrite& sync,
                                                                              Output made) {
  const gpu::RingTarget ring = writer_.target(slot, sync);
  if (auto ok = blame_motion(motion_.interpolate(
          output, middles_done_ == 1,
          {.a = frames_.before().rgb->tensor(), .b = smooth_.right().rgb->tensor()}, Target{.ring = &ring}));
      !ok)
    return std::unexpected(std::move(ok.error()));
  lane_.use(gpu::Lane::Upscale);
  if (plan_.last(output)) frames_.close_pair();
  made.repeated = drba_held_;
  return held_b(made, frame, output);
}

std::expected<RingStage::Output, Refusal> UpscaleStage::produce(const DecodedFrame& frame,
                                                                std::uint32_t output, std::uint32_t slot,
                                                                std::uint64_t wait_value,
                                                                std::uint64_t signal_value) {
  KIRARI_TRACE("upscale.produce");
  span_.submitting();
  const OutputPlan::Instant& instant = plan_.at(output);
  if (late_fate_now_ && grid_.late(frame, output))
    ++late_computed_;  // between fate and here: must not happen
  const gpu::RingWrite sync{.wait_value = wait_value, .signal_value = signal_value};
  const bool b_early = copy_pair_ && instant.t < 1.0F;  // b written at an intermediate instant
  if (instant.t >= 1.0F || b_early) return produce_source(frame, instant.pts_us, slot, sync);
  // Intermediate frame, between the previous one and this one (rife_runs asks for the previous one).
  if (!frames_.previous) return refuse(RefusalCode::SequenceOrder, "RIFE: no previous frame");
  ++middles_done_;
  Output made{.pts_us = instant.pts_us,
              .left = frames_.previous->id,
              .right = smooth_.right_at().id,
              .debanded = frames_.debanded};
  drba_held_ = false;
  shown_source_ = false;
  lane_.use(gpu::Lane::Interpolate);
  next_middle();  // the other buffer: SPAN or the ring write may still be reading the previous one
  if (warps_spanned()) return produce_spanned_middle(frame, output, slot, sync, made);
  if (by_motion() && writer_.direct()) return produce_direct_middle(frame, output, slot, sync, made);
  if (auto ok = blame_motion(interpolate_unspanned(output, instant.t)); !ok)
    return std::unexpected(std::move(ok.error()));
  lane_.use(gpu::Lane::Upscale);
  if (auto ok = span_.write_created(middle(), slot, sync); !ok) return std::unexpected(std::move(ok.error()));
  // ×1.5: the frame is not on this pair's grid, it only serves as the next one.
  if (plan_.last(output)) frames_.close_pair();
  made.repeated = drba_held_;
  return held_b(made, frame, output);
}

}  // namespace kirari::app::play
