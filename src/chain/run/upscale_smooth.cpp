#include "chain/run/upscale_smooth.h"

#include <utility>

#include "core/log.h"
#include "kernels/spec/detect.h"

namespace kirari::app::play {

std::expected<void, Refusal> SmoothHold::allocate() {
  gpu::Backend& backend = *setup_.backend;
  if (auto ok = alloc_planes(backend, far_frame_.rgb, 3, setup_.work_width, setup_.work_height); !ok)
    return ok;
  if (!frames_.now().reduced) return {};
  return alloc_planes(backend, far_frame_.reduced, 3, setup_.rife_width, setup_.rife_height);
}

void SmoothHold::stop() {
  leading_ = false;
  closing_ = false;
  hold_ = 0;
  far_ = false;
}

bool SmoothHold::advance(const DecodedFrame& frame, const PairFacts& facts, bool on_grid) {
  if (!leading_) {
    if (!closing_) return false;
    stop();  // the hold is over
    return true;
  }
  const std::uint32_t rank = rank_ + 1;
  const bool last = rank + 1 == hold_;
  // A leading pair is done on the grid, without a cut; the last one arrives with b. Otherwise (seek, frame
  // skipped for being late, interpolation turned off during the hold) the hold stops: the pair resumes its
  // pace.
  const bool kept =
      facts.same_epoch && (last ? frame.id == b_.id : frame.id != b_.id && on_grid && !pair_cut(facts));
  if (!kept) {
    stop();
    return true;
  }
  rank_ = rank;
  leading_ = !last;
  closing_ = last;
  return false;
}

std::expected<void, Refusal> SmoothHold::decide(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                                const PairFacts& facts, bool on_grid, bool before_held) {
  if (!shared_.engines.smooths() || !on_grid || !facts.same_epoch || !facts.scores || leading_ || closing_)
    return {};
  if (pair_cut(facts) || !pair_held(facts)) return {};
  if (setup_.live && setup_.live->keep_poses()) return {};  // the poses have their own held drawings
  // a must start the drawing: the previous pair was already holding (hold too long, or already judged): the
  // source pace stays.
  if (before_held) return {};
  const DecodedFrame* after = shared_.next(1);
  if (after == nullptr) return {};
  auto scores = ahead_.scores_at_once(frame, spec);
  if (!scores) return std::unexpected(std::move(scores.error()));
  if (!*scores) return {};
  // A cut behind the copy keeps the source pace.
  if (pairs_.cut_between(**scores, frame.pts_us, after->pts_us)) return {};
  std::uint32_t hold = 2;
  if (kernels::is_held((*scores)->worst_block)) {  // the next one still holds: b is further
    auto found = find_b(frame, spec);
    if (!found) return std::unexpected(std::move(found.error()));
    if (*found == 0) return {};
    hold = *found;
  }
  leading_ = true;
  rank_ = 0;
  hold_ = hold;
  far_ = hold > 2;
  const DecodedFrame& target = *shared_.next(hold - 1);
  b_ = SourceAt{.pts_us = target.pts_us, .id = target.id, .epoch = target.epoch};
  ++holds_[hold];
  return {};
}

std::expected<std::uint32_t, Refusal> SmoothHold::find_b(const DecodedFrame& frame,
                                                         const gpu::IngestSpec& spec) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  const auto ingest = [&](const DecodedFrame& source) -> std::expected<void, Refusal> {
    auto debanded = ingest_.ingest(source, spec, far_frame_.rgb->tensor());
    if (!debanded) return std::unexpected(std::move(debanded.error()));
    far_debanded_ = *debanded;
    return {};
  };
  // The current copy (frame) is a up to the measurement: each frame of the hold is compared with it, and not
  // with the previous one, so that a slow fade, held pair by pair, does not pass for a single drawing.
  for (std::uint32_t hold = 3; hold <= kSmoothMaxHold; ++hold) {
    const DecodedFrame* candidate = shared_.next(hold - 1);
    if (candidate == nullptr || candidate->width != setup_.source_width ||
        candidate->height != setup_.source_height)
      return 0U;
    // The measurement is made at RIFE's size when it exists: the working size is only ingested for the b
    // found, not for each copy still held (one full-size ingestion fewer per candidate).
    const bool reduced = far_frame_.reduced != nullptr;
    auto ok = reduced ? ops.ingest(*candidate, gpu::IngestSpec{}, far_frame_.reduced->tensor())
                      : ingest(*candidate);
    if (!ok) return std::unexpected(std::move(ok.error()));
    auto scores = ops.scores_now(ingest_.decision_source(frames_.now().at_rife()),
                                 ingest_.decision_source(far_frame_.at_rife()));
    if (!scores) return std::unexpected(std::move(scores.error()));
    if (pairs_.cut_between(*scores, frame.pts_us, candidate->pts_us)) return 0U;
    if (kernels::is_held(scores->worst_block)) continue;
    if (reduced) ok = ingest(*candidate);
    if (!ok) return std::unexpected(std::move(ok.error()));
    return hold;  // b: the new drawing
  }
  return 0U;  // hold of more than kSmoothMaxHold sources: a pose, the source pace stays
}

void SmoothHold::log() const {
  if (!setup_.smooth_drawings) return;
  const auto& h = holds_;
  log_channel("gpu")->info(
      "Smooth: {} holds blended into one motion (over 2 sources: {}, 3: {}, 4: {}, 5: {}, 6: {})",
      h[2] + h[3] + h[4] + h[5] + h[6], h[2], h[3], h[4], h[5], h[6]);
}

}  // namespace kirari::app::play
