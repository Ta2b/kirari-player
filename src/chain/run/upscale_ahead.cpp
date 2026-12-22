#include "chain/run/upscale_ahead.h"

#include "core/trace.h"

namespace kirari::app::play {

std::expected<void, Refusal> LookAhead::allocate() {
  gpu::Backend& backend = *setup_.backend;
  if (auto ok = alloc_planes(backend, next_.rgb, 3, setup_.work_width, setup_.work_height); !ok) return ok;
  if (!frames_.now().reduced) return {};
  return alloc_planes(backend, next_.reduced, 3, setup_.rife_width, setup_.rife_height);
}

bool LookAhead::take(const DecodedFrame& frame, const gpu::IngestSpec& spec) {
  const bool ready = holds(frame, spec.reduce);
  id_.reset();
  if (!ready) {
    ticket_ = 0;
    return false;
  }
  // The current buffer (the frame before the previous one) will receive the next one.
  std::swap(frames_.now(), next_);
  frames_.debanded = debanded_;
  return true;
}

std::expected<gpu::PairScores, Refusal> LookAhead::scores() {
  KIRARI_TRACE("rife.scores");
  gpu::KernelOps& ops = *setup_.backend->kernels();
  if (auto taken = std::exchange(taken_, std::nullopt);
      taken && frames_.previous && taken->first == frames_.previous->id)
    return taken->second;  // Smooth: read back ahead
  const std::uint64_t ticket = std::exchange(ticket_, 0);
  if (ticket != 0 && frames_.previous && left_ == frames_.previous->id) {
    if (auto taken = ops.scores_take(ticket)) return taken;
  }
  return ops.scores_now(ingest_.decision_source(frames_.before().at_rife()),
                        ingest_.decision_source(frames_.now().at_rife()));
}

bool LookAhead::next_pair_measured() const {
  if (setup_.live == nullptr) return true;
  if (setup_.live->quiet()) return false;  // hidden, or the interface first: the grid interpolates nothing
  if (setup_.live->free_active()) return true;
  const Factor factor = setup_.live->factor_now();
  return factor.num > factor.den;
}

std::expected<void, Refusal> LookAhead::look(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                             bool always) {
  ticket_ = 0;
  return measure_next(frame, spec, always);
}

std::expected<void, Refusal> LookAhead::measure_next(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                                     bool always) {
  const DecodedFrame* after = shared_.next(1);
  if (after == nullptr || after->width != setup_.source_width || after->height != setup_.source_height)
    return {};
  // Already ingested ahead earlier in this pair (Smooth): nothing to redo.
  if (holds(*after, spec.reduce)) return {};
  gpu::KernelOps& ops = *setup_.backend->kernels();
  auto debanded = ingest_.ingest(*after, spec, next_.rgb->tensor());
  if (!debanded) return std::unexpected(std::move(debanded.error()));
  debanded_ = *debanded;
  if (next_.reduced) {
    if (auto ok = ops.ingest(*after, gpu::IngestSpec{}, next_.reduced->tensor()); !ok) return ok;
  }
  id_ = after->id;
  epoch_ = after->epoch;
  reduce_ = spec.reduce;
  ticket_ = 0;
  if (!measures_ || !(always || next_pair_measured())) return {};
  auto ticket = ops.scores_start(ingest_.decision_source(frames_.now().at_rife()),
                                 ingest_.decision_source(next_.at_rife()));
  if (!ticket) {
    if (ticket.error().code != RefusalCode::FormatUnsupported)
      return std::unexpected(std::move(ticket.error()));
    measures_ = false;  // the ingestion ahead still serves
    return {};
  }
  ticket_ = *ticket;
  left_ = frame.id;
  return {};
}

std::expected<std::optional<gpu::PairScores>, Refusal> LookAhead::scores_at_once(
    const DecodedFrame& frame, const gpu::IngestSpec& spec) {
  if (!measures_) return std::nullopt;
  if (auto ok = measure_next(frame, spec, true); !ok) return std::unexpected(std::move(ok.error()));
  if (ticket_ == 0 || !id_) return std::nullopt;
  auto scores = setup_.backend->kernels()->scores_take(std::exchange(ticket_, 0));
  if (!scores) return std::unexpected(std::move(scores.error()));
  taken_ = std::pair{frame.id, *scores};
  return *scores;
}

std::expected<void, Refusal> LookAhead::forget() {
  if (const std::uint64_t pending = std::exchange(ticket_, 0); pending != 0) {
    if (auto taken = setup_.backend->kernels()->scores_take(pending); !taken)
      return std::unexpected(std::move(taken.error()));
  }
  id_.reset();
  return {};
}

}  // namespace kirari::app::play
