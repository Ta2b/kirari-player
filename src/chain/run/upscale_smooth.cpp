// Smooth (the menu's "Smooth held drawings", play.toml interpolation.smooth_held_drawings; --smooth-drawings
// for a run): a drawing held over two to six sources (a, then
// its copies) followed by a new drawing b blends into a single motion from a to b, instead of staying frozen
// and then jumping. Each leading pair of the hold (a copy, the next one) interpolates a → b at u = (k + t) /
// n, the held copy itself included, at u = (k + 1) / n; the last pair (last copy, b) resumes at u = (n - 1 +
// t) / n (rife_plan.h, smooth_hold_u). b is read ahead: the next frame after the first copy for a hold of two
// sources (ahead_), further otherwise (smooth_far_rgb_), the stage waiting kSmoothMaxHold - 1 frames behind
// the head (frames_ahead). A cut, a missing frame or a longer hold keep the source pace. The idea comes from
// TheAnimeScripter's --smooth_dedup; none of its code.
#include <array>
#include <cstdint>
#include <expected>
#include <utility>

#include "chain/run/stage_blame.h"
#include "chain/run/upscale_stage.h"
#include "kernels/spec/detect.h"

namespace kirari::app::play {

std::expected<void, Refusal> UpscaleStage::allocate_smooth() {
  gpu::Backend& backend = *setup_.backend;
  const auto alloc = [&](std::unique_ptr<gpu::TensorBuffer>& into, int width,
                         int height) -> std::expected<void, Refusal> {
    auto tensor = backend.alloc_tensor(gpu::TensorType::F16, gpu::Shape{.dims = {1, 3, height, width}});
    if (!tensor) return std::unexpected(std::move(tensor.error()));
    into = std::move(*tensor);
    return {};
  };
  if (auto ok = alloc(smooth_far_rgb_, setup_.work_width, setup_.work_height); !ok) return ok;
  if (frames_.now().reduced) return alloc(smooth_far_small_, setup_.rife_width, setup_.rife_height);
  return {};
}

void UpscaleStage::smooth_stop() {
  smooth_first_ = false;
  smooth_second_ = false;
  smooth_hold_ = 0;
  smooth_far_ = false;
  // b's SPAN buffer may receive that of a copy that no longer takes over a's: b redoes its own.
  span_ahead_.reset();
}

void UpscaleStage::smooth_advance(const DecodedFrame& frame, PairFacts& facts, bool on_grid) {
  if (!smooth_first_) {
    if (smooth_second_) smooth_stop();  // the hold is over
    return;
  }
  const std::uint32_t rank = smooth_rank_ + 1;
  const bool last = rank + 1 == smooth_hold_;
  // A leading pair is done on the grid, without a cut; the last one arrives with b. Otherwise (seek, frame
  // skipped for being late, interpolation turned off during the hold) the hold stops: the pair resumes its
  // pace.
  const bool kept = facts.same_epoch && (last ? frame.id == smooth_b_.id
                                              : frame.id != smooth_b_.id && on_grid && !pair_cut(facts));
  if (!kept) {
    smooth_stop();
    return;
  }
  smooth_rank_ = rank;
  smooth_first_ = !last;
  smooth_second_ = last;
}

std::expected<void, Refusal> UpscaleStage::smooth_decide(const DecodedFrame& frame,
                                                         const gpu::IngestSpec& spec, const PairFacts& facts,
                                                         bool on_grid) {
  if (!smooth_possible() || !on_grid || !facts.same_epoch || !facts.scores || smooth_first_ || smooth_second_)
    return {};
  if (pair_cut(facts) || !kernels::is_held(facts.scores->worst_block)) return {};
  if (setup_.live && setup_.live->keep_poses())
    return {};  // the poses have their own handling of held
                // drawings
  // a must start the drawing: the previous pair was already holding (hold too long, or already judged): the
  // source pace stays.
  if (now_ == PairMotion::Still) return {};
  if (!engines_.looks_ahead() || !ahead_.rgb || !ahead_scores_ || next() == nullptr) return {};
  if (auto ok = look_ahead(frame, spec, true); !ok) return ok;
  if (ahead_.ticket == 0 || !ahead_.id) return {};
  auto scores = setup_.backend->kernels()->scores_take(std::exchange(ahead_.ticket, 0));
  if (!scores) return std::unexpected(std::move(scores.error()));
  ahead_taken_ = std::pair{frame.id, *scores};
  // A cut behind the copy keeps the source pace.
  if (cut_measured(*scores, frame.pts_us, next()->pts_us)) return {};
  std::uint32_t hold = 2;
  if (kernels::is_held(scores->worst_block)) {  // the next one still holds: b is further
    auto found = smooth_find_b(frame, spec);
    if (!found) return std::unexpected(std::move(found.error()));
    if (*found == 0) return {};
    hold = *found;
  }
  smooth_first_ = true;
  smooth_rank_ = 0;
  smooth_hold_ = hold;
  smooth_far_ = hold > 2;
  smooth_spanned_ = false;
  const DecodedFrame& target = *next(hold - 1);
  smooth_b_ = SourceAt{.pts_us = target.pts_us, .id = target.id, .epoch = target.epoch};
  ++smoothed_holds_[hold];
  return {};
}

std::expected<std::uint32_t, Refusal> UpscaleStage::smooth_find_b(const DecodedFrame& frame,
                                                                  const gpu::IngestSpec& spec) {
  if (!smooth_far_rgb_) return 0U;
  gpu::KernelOps& ops = *setup_.backend->kernels();
  // The current copy (frame) is a up to the measurement: each frame of the hold is compared with it, and not
  // with the previous one, so that a slow fade, held pair by pair, does not pass for a single drawing.
  for (std::uint32_t hold = 3; hold <= kSmoothMaxHold; ++hold) {
    const DecodedFrame* candidate = next(hold - 1);
    if (candidate == nullptr || candidate->width != setup_.source_width ||
        candidate->height != setup_.source_height)
      return 0U;
    // The measurement is made at RIFE's size when it exists: the working size is only ingested for the b
    // found, not for each copy still held (one full-size ingestion fewer per candidate).
    if (smooth_far_small_) {
      if (auto ok = ops.ingest(*candidate, gpu::IngestSpec{}, smooth_far_small_->tensor()); !ok)
        return std::unexpected(std::move(ok.error()));
    } else {
      auto debanded = ingest_source(*candidate, spec, smooth_far_rgb_->tensor());
      if (!debanded) return std::unexpected(std::move(debanded.error()));
      smooth_far_debanded_ = *debanded;
    }
    const gpu::Tensor& far = smooth_far_small_ ? smooth_far_small_->tensor() : smooth_far_rgb_->tensor();
    auto scores = ops.scores_now(decision_source(frames_.now().at_rife()), decision_source(far));
    if (!scores) return std::unexpected(std::move(scores.error()));
    if (cut_measured(*scores, frame.pts_us, candidate->pts_us)) return 0U;
    if (!kernels::is_held(scores->worst_block)) {  // b: the new drawing
      if (smooth_far_small_) {
        auto debanded = ingest_source(*candidate, spec, smooth_far_rgb_->tensor());
        if (!debanded) return std::unexpected(std::move(debanded.error()));
        smooth_far_debanded_ = *debanded;
      }
      return hold;
    }
  }
  return 0U;  // hold of more than kSmoothMaxHold sources: a pose, the source pace stays
}

std::expected<void, Refusal> UpscaleStage::span_smooth_b() {
  if (smooth_spanned_) return {};
  smooth_spanned_ = true;
  // The buffer the copies do not take (they take over a's): the one where b's SPAN would go anyway.
  span_ahead_buf_ = span_of_[frames_.current() ^ 1U] ^ 1U;
  span_ahead_ = smooth_b_.id;
  const gpu::Lane back = lane_.now();
  lane_.use(gpu::Lane::Upscale);
  const std::array inputs{smooth_b_rgb()};
  std::array results{spanned_[span_ahead_buf_]->tensor()};
  auto ok = blame_stage(setup_.backend->enqueue(*setup_.engine, inputs, results), kSpanRefusalKey);
  if (ok)
    ok = grade_spanned(span_ahead_buf_, smooth_b_, smooth_far_ ? smooth_far_debanded_ : ahead_.debanded);
  lane_.use(back);
  return ok;
}

}  // namespace kirari::app::play
