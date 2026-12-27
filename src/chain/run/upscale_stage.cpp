// The gpu stage: the contract is in upscale_stage.h. Here, the arrival of a frame (ingestion, analysis,
// cadence grid, pair measurements and decisions: outputs) and the writing of each of its outputs (produce).
#include "chain/run/upscale_stage.h"

#include <chrono>
#include <format>
#include <utility>

#include "chain/run/stage_blame.h"
#include "core/clock.h"
#include "core/trace.h"
#include "kernels/spec/distil_drba.h"

namespace kirari::app::play {

// --- Arrival of a frame ---

std::expected<void, Refusal> UpscaleStage::leave_engine() {
  if (engines_.drba()) {
    if (auto ok = drba_.forget_next(); !ok) return ok;
  } else {
    if (auto ok = ahead_.forget(); !ok) return ok;
    if (auto ok = blame_motion(motion_.settle()); !ok) return ok;
  }
  motion_.forget();
  return {};
}

std::expected<void, Refusal> UpscaleStage::ingest_arrival(const DecodedFrame& frame,
                                                          const gpu::IngestSpec& spec) {
  lane_.use(gpu::Lane::Measure);  // ingestion, pair measurements, next frame ahead
  frames_.arrive(frame);
  passes_.new_pair();
  if (auto ok = engines_.follow(frame, frames_.previous, [this] { return leave_engine(); }); !ok) return ok;
  // Already ingested, behind the previous one?
  const bool ingested = engines_.looks_ahead() && ahead_.take(frame, spec);
  gmfss_.arrive(frame, ingested);
  if (engines_.drba()) {
    if (auto ok = drba_.arrive(frame, spec); !ok) return ok;
  } else if (!ingested) {
    auto debanded = temporal_.ingest(frame, spec, frames_.renew(frames_.now()));
    if (!debanded) return std::unexpected(std::move(debanded.error()));
    frames_.head.debanded = *debanded;
  }
  // The analysis reads the stabilized frame: after TemporalFix's deferred pass (settle_span).
  if (!temporal_.defers()) analysis_.start(frame, frames_.now().rgb->tensor());
  return {};
}

std::expected<std::int64_t, Refusal> UpscaleStage::measure_pair(const DecodedFrame& frame, PairFacts& facts,
                                                                bool free_mode) {
  if (!facts.same_epoch) motion_.forget();  // start or jump: the previous motion no longer says anything
  // A "source only" pair (factor 1) is measured too by DistilDRBA, or the next pair would not have the
  // measurements of the side before; in Fast mode, where a held drawing or a cut that the card reduced to its
  // source is not one more interpolated frame missing (OutputGrid::account); by SPAN alone and SPAN tiles. A
  // late pair reads what was measured ahead for it: without it, SPAN's reuse measures again and waits.
  const bool wanted =
      facts.factor > 1 || free_mode || engines_.drba() || span_.measures_pairs() || ahead_.measured();
  if (!wanted || !facts.same_epoch) return 0;
  const auto asked = std::chrono::steady_clock::now();
  auto scores = engines_.drba() ? drba_.scores(frame) : ahead_.scores();
  // Only the last waits: the final log summarizes them, memory stays bounded.
  const auto waited =
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - asked).count();
  scores_waits_.keep(waited);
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
                              .shown_source = before_shown() && !grain_moves_});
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
  // DistilDRBA judges its own sides (drba_fate), unless no instant reaches the side of b.
  const bool poses =
      (engines_.by_motion() || engines_.gmfss_only()) && setup_.live && setup_.live->keep_poses();
  const bool before_b = engines_.drba() && !kernels::drba_call(plan_.at(plan_.outputs - 1).t).on_b;
  copy_pair_ =
      runs && setup_.skip_held && (poses || before_b) && motion_.before_held() && plan_.intermediates > 0;
  copy_written_ = false;
  b_shown_ = false;
  gmfss_.new_pair(runs, motion_.before_held());
  late_fate_now_ = setup_.late_fate && free_mode && !copy_pair_ && setup_.clock != nullptr;
  // Held drawing that takes over the previous frame's upscale, whose frame is on screen: the source is bit
  // for bit the one displayed, neither written nor presented.
  held_same_ =
      setup_.skip_held && !grain_moves_ && !runs && plan_.outputs == 1 && span_.reused() && before_shown();
  const int written = copy_pair_ && !grain_moves_ ? 1 : held_same_ ? 0 : static_cast<int>(plan_.outputs);
  // A single entry per pair: a second one, with the same identifier, would hide the heavy flag.
  if (free_mode && facts.same_epoch) {
    grid_.account(frame, facts, written, lead_us, copy_pair_);
  }
}

std::expected<void, Refusal> UpscaleStage::finish_pair_setup(const DecodedFrame& frame,
                                                             const gpu::IngestSpec& spec,
                                                             const PairFacts& facts) {
  if (plan_.intermediates > 0) motion_.next_middle();
  if (plan_.intermediates > 0 && !copy_pair_ && (setup_.rife != nullptr || engines_.by_motion())) {
    if (auto ok = blame_motion(passes_.prepare(motion_.first_instant())); !ok) return ok;
  }
  // B is on the grid: even if all instants become Late, late() prepares its SPAN for the next pair.
  const bool b_written = plan_.intermediates > 0 && plan_.at(plan_.outputs - 1).t >= 1.0F && !copy_pair_;
  if (auto ok = span_.early(b_written); !ok) return ok;
  // Before the engine and SPAN of this frame: the next frame, if it is waiting, ingested and measured.
  if (engines_.drba()) {
    // Measured and without a cut, the pair leaves a as the frame before for the next pair.
    const DrbaStage::PairState pair{.measured = facts.same_epoch,
                                    .continuous = facts.scores && !pair_cut(facts),
                                    .before_held = motion_.before_held()};
    if (auto ok = drba_.next(frame, spec, pair); !ok) return ok;
  } else if (engines_.looks_ahead()) {
    // SPAN alone, the lead only serves the measurement: a refusal waits for the arrival of the next frame,
    // which will report it again.
    auto ok = ahead_.look(frame, spec, span_.measures_pairs());
    if (!ok && !engines_.span_alone()) return ok;
  }
  return blame_motion(run_early());
}

std::expected<void, Refusal> UpscaleStage::run_early() {
  const bool allowed = !late_fate_now_ && !copy_pair_;
  if (auto ok = motion_.early(allowed); !ok) return ok;
  if (auto ok = gmfss_.early(allowed); !ok) return ok;
  return gmfss_.run_ahead(allowed);  // behind all the work of the current pair
}

std::expected<OutputGrid::Step, Refusal> UpscaleStage::plan_grid(const DecodedFrame& frame) {
  const OutputGrid::Pace pace = grid_.pace();
  // Fast mode, anticipated strong motion: the middle measurement of the previous pair, read back before this
  // one's grid, says whether it will be heavy (RIFE at every instant).
  const bool anticipates = pace.free && engines_.by_motion();
  if (anticipates) {
    if (auto ok = blame_motion(motion_.settle()); !ok) return std::unexpected(std::move(ok.error()));
  }
  auto step = grid_.advance(frame, pace, anticipates && motion_.strong());
  if (step && step->all_late) gmfss_.all_late();
  return step;
}

bool UpscaleStage::fits(const DecodedFrame& frame) const {
  return frame.width == setup_.source_width && frame.height == setup_.source_height;
}

std::expected<std::uint32_t, Refusal> UpscaleStage::outputs(const DecodedFrame& frame) {
  KIRARI_TRACE("upscale.outputs");
  if (!fits(frame)) {
    return refuse(RefusalCode::SourceResized,
                  std::format("{}x{} (the chain was at {}x{})", frame.width, frame.height,
                              setup_.source_width, setup_.source_height));
  }
  const gpu::IngestSpec spec{.reduce = setup_.live ? setup_.live->reduction() : gpu::Reduction{}};
  if (auto ok = ingest_arrival(frame, spec); !ok) return std::unexpected(std::move(ok.error()));
  const auto grid = plan_grid(frame);
  if (!grid) return std::unexpected(grid.error());
  PairFacts facts{.factor = grid->wanted,
                  .same_epoch = frames_.follows(frame),
                  .gap_us = frames_.previous ? pts_gap_us(frames_.previous->pts_us, frame.pts_us) : 0,
                  .useful_area = analysis_.useful_area()};
  const auto lead_us = measure_pair(frame, facts, grid->free);
  if (!lead_us) return std::unexpected(lead_us.error());
  // Smooth: decisions from the pair measurements (upscale_smooth.cpp).
  // b's SPAN buffer may receive that of a copy that no longer takes over a's: b redoes its own.
  if (smooth_.advance(frame, facts, grid->on_grid)) span_.forget_ahead();
  // No hold starts to blend on a pair that is already late.
  if (auto ok = smooth_.decide(frame, spec, facts, grid->on_grid && !grid->all_late, motion_.last_held());
      !ok)
    return std::unexpected(std::move(ok.error()));
  const bool runs = grid->on_grid && (smooth_.leading() || rife_runs(facts));
  // Auto mode: only the pairs that loaded the GPU say whether it keeps up; at ×1 nothing runs, time alone
  // counts. Scene cut or held drawing: no verdict, but the engine lives. Only a new epoch (seek, reload)
  // starts the measurement over: a source skipped for lateness leaves no pair, but the card is still behind.
  const bool new_epoch = !seen_epoch_ || *seen_epoch_ != frame.epoch;
  seen_epoch_ = frame.epoch;
  if (engines_.interpolates() && setup_.live && new_epoch) setup_.live->auto_settle(host_now_us());
  const bool cut = pair_cut(facts);
  const bool held = !cut && pair_held(facts);
  uninterpolated_ = grid->on_grid && !runs && facts.factor > 1 && facts.scores && (cut || held);
  grid_.plan(
      frame, *grid,
      {.same_epoch = facts.same_epoch, .runs = runs, .held = held, .cut = cut, .left_shown = before_shown()});
  middles_done_ = 0;
  grain_moves_ = moves_grain(frame);
  if (auto ok = settle_span(frame, spec, facts); !ok) return std::unexpected(std::move(ok.error()));
  record_pair_flags(frame, facts, grid->free, runs, *lead_us);
  if (auto ok = finish_pair_setup(frame, spec, facts); !ok) return std::unexpected(std::move(ok.error()));
  return plan_.outputs;
}

bool UpscaleStage::moves_grain(const DecodedFrame& frame) const {
  return setup_.skip_held && (!setup_.live || setup_.live->film_grain()) &&
         (frame.grain || (frames_.previous && frames_.previous->grain));
}

// --- Skipped frames ---

bool UpscaleStage::passed(const DecodedFrame& frame, const DecodedFrame& next) {
  // A new size is refused on its first frame, late or not: the chain reopens on that one (resized()).
  if (!fits(frame) || !grid_.overtaken(frame, next)) return false;
  // What follows restarts from the next frame, as at the start of an epoch: neither pair nor cadence grid
  // goes over the skipped frame. DistilDRBA keeps it as the frame before.
  frames_.previous.reset();
  grid_.restart();
  drba_.skipped(frame);
  ++skipped_;
  if (setup_.live) {
    setup_.live->count_skipped();
    // Fast mode: the skipped source owed its pair, which carries nothing ("Turn off interpolation if the
    // card cannot keep up", motion_cut.h).
    if (engines_.interpolates() && setup_.live->free_active()) setup_.live->count_owed();
  }
  return true;
}

// --- Writing the outputs ---

std::expected<RingStage::Output, Refusal> UpscaleStage::produce_source(const DecodedFrame& frame,
                                                                       std::int64_t pts_us,
                                                                       std::uint32_t slot,
                                                                       const gpu::RingWrite& sync) {
  lane_.use(gpu::Lane::Upscale);
  if (auto ok = span_.write_source(slot, sync); !ok) return std::unexpected(std::move(ok.error()));
  shown_ = frame.id;
  frames_.close_pair();
  return Output{.pts_us = pts_us != kNoPts ? pts_us : frame.pts_us,
                .left = frame.id,
                .right = frame.id,
                .uninterpolated = uninterpolated_,
                .debanded = frames_.head.debanded,
                .graded = span_.source_graded()};
}

std::expected<RingStage::Output, Refusal> UpscaleStage::produce_before(std::int64_t pts_us,
                                                                       std::uint32_t slot,
                                                                       const gpu::RingWrite& sync) {
  if (!frames_.previous) return refuse(RefusalCode::SequenceOrder, "no source before the pair");
  lane_.use(gpu::Lane::Upscale);
  if (auto ok = span_.write_before(slot, sync); !ok) return std::unexpected(std::move(ok.error()));
  const SourceAt& before = *frames_.previous;
  shown_ = before.id;
  return Output{.pts_us = pts_us,
                .left = before.id,
                .right = before.id,
                .debanded = before.debanded,
                .graded = span_.before_graded(),
                .shown = before};
}

std::expected<RingStage::Output, Refusal> UpscaleStage::produce_again(const DecodedFrame& frame,
                                                                      const OutputPlan::Instant& instant,
                                                                      std::uint32_t slot,
                                                                      const gpu::RingWrite& sync) {
  const bool source = again_ == Again::Source;
  auto made =
      source ? produce_source(frame, instant.pts_us, slot, sync) : produce_before(instant.pts_us, slot, sync);
  if (!made) return made;
  made->again = instant.in_pair;
  made->repeated = true;
  // b is on screen: the source, late, can be left (left_late).
  if (source && instant.t < 1.0F) ++middles_done_;
  if (engines_.drba()) drba_.shown_again();
  return made;
}

std::expected<void, Refusal> UpscaleStage::interpolate(std::uint32_t output, const Target& out) {
  const WarpSources from = engines_.warps_spanned() ? span_.sources()
                                                    : WarpSources{.a = frames_.before().rgb->tensor(),
                                                                  .b = smooth_.right().rgb->tensor()};
  if (engines_.drba()) return drba_.interpolate(output, from, out);
  if (engines_.by_motion()) return motion_.interpolate(output, middles_done_ == 1, from, out);
  const float t = plan_.at(output).t;
  return engines_.gmfss_only() ? gmfss_.interpolate(t, *out.tensor) : passes_.image(t, *out.tensor);
}

std::expected<RingStage::Output, Refusal> UpscaleStage::produce(const DecodedFrame& frame,
                                                                std::uint32_t output, std::uint32_t slot,
                                                                std::uint64_t wait_value,
                                                                std::uint64_t signal_value) {
  KIRARI_TRACE("upscale.produce");
  span_.submitting();
  const OutputPlan::Instant& instant = plan_.at(output);
  if (left_late(frame, output)) ++late_computed_;  // between fate and here: must not happen
  grid_.served(output);
  const gpu::RingWrite sync{.wait_value = wait_value, .signal_value = signal_value};
  if (instant.left) {
    auto left = produce_before(instant.pts_us, slot, sync);
    if (left) left->before_pair = true;
    return left;
  }
  if (again_ != Again::No) return produce_again(frame, instant, slot, sync);
  const bool b_early = copy_pair_ && instant.t < 1.0F;  // b written at an intermediate instant
  if (instant.t >= 1.0F || b_early) return produce_source(frame, instant.pts_us, slot, sync);
  // Intermediate frame, between the previous one and this one (rife_runs asks for the previous one).
  if (!frames_.previous) return refuse(RefusalCode::SequenceOrder, "RIFE: no previous frame");
  ++middles_done_;
  Output made{.pts_us = instant.pts_us,
              .left = frames_.previous->id,
              .right = smooth_.right_at().id,
              .t = instant.in_pair,
              .debanded = frames_.head.debanded,
              .file_us = file_between(*frames_.previous, frames_.head, instant.pts_us),
              .between = Between{.from_us = frames_.previous->pts_us,
                                 .to_us = smooth_.right_at().pts_us,
                                 .at = static_cast<double>(instant.t)}};
  shown_.reset();
  lane_.use(gpu::Lane::Interpolate);
  middle_at_ =
      (middle_at_ + 1) % copies_;  // the other buffer: the slot's write may still read the previous one
  const gpu::RingTarget ring = writer_.target(slot, sync);
  const Target out =
      writer_.direct() ? Target{.ring = &ring} : Target{.tensor = &middles_[middle_at_]->tensor()};
  if (auto ok = span_.smooth_right(); !ok) return std::unexpected(std::move(ok.error()));
  if (auto ok = blame_motion(interpolate(output, out)); !ok) return std::unexpected(std::move(ok.error()));
  lane_.use(gpu::Lane::Upscale);
  if (out.tensor != nullptr) {
    if (auto ok = span_.write_created(*out.tensor, slot, sync); !ok)
      return std::unexpected(std::move(ok.error()));
  }
  // ×1.5: the frame is not on this pair's grid, it only serves as the next one.
  if (plan_.last(output)) frames_.close_pair();
  made.graded = span_.pair_graded();
  made.repeated = engines_.drba() && drba_.copied();
  // DistilDRBA, instant written for held b: the source frame itself (left == right), on screen afterwards.
  if (setup_.skip_held && made.repeated && instant.t >= 0.5F) {
    made.left = frame.id;
    made.right = frame.id;
    made.t = {.num = 0, .den = 1};
    shown_ = frame.id;
  } else if (made.repeated) {
    made.between->at = 0.0;  // the drawing before, copied
  }
  return made;
}

}  // namespace kirari::app::play
