// Fast mode at constant step, "one frame at a time" producer (UpscaleSetup::late_fate): the pts of each
// instant is compared with the predicted clock just before its computation, and not only at the arrival of
// the pair. A past instant is neither computed nor written (Fate::Late); the late source keeps its SPAN when
// the next pair reads it (warp after SPAN), without being written: no source is computed to be dropped.
#include <algorithm>
#include <cstdint>
#include <expected>
#include <limits>
#include <utility>

#include "chain/run/frame_latency.h"
#include "chain/run/upscale_stage.h"

namespace kirari::app::play {
namespace {

// The planned pts gap between two consecutive instants; 0: unknown (no instant before, missing or decreasing
// pts).
std::int64_t planned_gap(std::int64_t before_us, std::int64_t pts_us) {
  return before_us != kNoPts && pts_us != kNoPts && pts_us > before_us ? pts_us - before_us : 0;
}

}  // namespace

void UpscaleStage::resync_grids(bool unrun, bool free_mode) {
  if (!unrun) return;
  if (cadence_) cadence_->resync();
  if (free_mode) free_grid_.resync();
}

// Free Fast mode: main counts an instant skipped or dropped as missed, never the gap wanted by the grid (a
// heavy step of two vsyncs at 165 Hz, a starved pair): each output carries the gap since the previous planned
// instant, including one skipped for being late. The same walk as outputs() for the kept instants.
void UpscaleStage::plan_gaps(const DecodedFrame& frame, const core::CadenceStep* step, std::size_t late,
                             bool on) {
  if (!on) {
    planned_pts_ = kNoPts;  // the pair's instants, new, are 0: unknown
    return;
  }
  const auto next = [this](std::int64_t pts) { return planned_gap(std::exchange(planned_pts_, pts), pts); };
  if (step == nullptr) {
    instants_[0].gap_us = next(frame.pts_us);
    return;
  }
  std::uint32_t kept = 0;
  std::size_t skipped = 0;
  for (const core::OutputInstant& at : step->instants()) {
    const bool source = at.is_source() && !smooth_.leading();
    const std::int64_t pts = at.pts_us.value_or(frame.pts_us);  // the one outputs() gives the frame
    const std::int64_t gap = next(pts);
    if (!source && skipped < late) {
      ++skipped;
      continue;
    }
    if (kept < outputs_) instants_[kept++].gap_us = gap;
  }
}

std::int64_t UpscaleStage::planned_gap_us(std::uint32_t output) const {
  return instants_[std::min<std::size_t>(output, instants_.size() - 1)].gap_us;
}

bool UpscaleStage::instant_late(const DecodedFrame& frame, std::uint32_t output,
                                std::int64_t margin_us) const {
  if (setup_.clock == nullptr) return false;
  const Instant& instant = instants_[std::min<std::size_t>(output, instants_.size() - 1)];
  const std::int64_t pts = instant.pts_us != kNoPts ? instant.pts_us : frame.pts_us;
  if (pts == kNoPts) return false;
  const ClockSnapshot now = setup_.clock->snapshot();
  if (!now.valid || now.epoch != frame.epoch || now.rate <= 0.0) return false;
  const auto margin = static_cast<std::int64_t>(static_cast<double>(margin_us) * now.rate);
  return pts < ready_media_us(now, host_now_us(), 0, shared_.latency_us()) + margin;
}

// A Fast mode pair with one frame. Reduced to its source by the step alone (FreeGrid::starved), it brings
// down the service time estimate, which nothing measures any more. An interpolated and computed frame is
// measured. Any other lone frame (cut, held drawing, copy of a pose) says nothing.
void UpscaleStage::expect_pair(std::uint32_t id, int written, std::int64_t lead_us, bool free, bool runs) {
  LonePair lone = LonePair::Source;
  if (free && free_grid_.starved()) {
    lone = LonePair::Starved;
  } else if (runs && outputs_ == 1 && intermediates_ == 1 && !copy_pair_) {
    lone = LonePair::Interpolated;
  }
  setup_.live->auto_expect(id, written, lead_us, free && heavy_pair_, lone);
}

// A Fast mode pair: its frames enter the rate (FreeRate) and the count of "Turn off interpolation if the card
// cannot keep up" (motion_cut.h): a moving pair owes at least one interpolated frame. A cut or a held drawing
// owes none; a pair reduced to its source because RIFE is late (the Fast mode spacing, or N = 1 at constant
// step) owes one without carrying it.
void UpscaleStage::count_free(const PairFacts& facts, int written, bool source_only) {
  if (written > 0) setup_.live->free_produced(written, host_now_us());
  if (intermediates_ > 0) {
    setup_.live->count_owed(intermediates_);
    return;
  }
  const bool by_design = facts.scores && (pair_cut(facts) || pair_held(facts));
  if (source_only && !by_design) setup_.live->count_owed(0);
}

std::expected<void, Refusal> UpscaleStage::late(const DecodedFrame& frame, std::uint32_t output) {
  ++late_dropped_;
  if (setup_.live) setup_.live->auto_unexpect(frame.id.value, 1);
  // DistilDRBA, side b held: the output in charge of writing b was judged Write, then became late while
  // waiting for a slot. b is not on screen: the next output (the source) writes it. The copy of a pose
  // (copy_written_) does not have this case: late_fate_now_ is off for it.
  if (b_shown_ && output == b_output_) b_shown_ = false;
  const Instant& instant = instants_[std::min<std::size_t>(output, instants_.size() - 1)];
  const bool last = output + 1 >= outputs_;
  // If no output has materialized B yet, the warp of the next pair needs its SPAN, even when the grid had
  // only scheduled intermediate frames and all of them are past.
  if (instant.t >= 1.0F || (last && warps_spanned() && !spanned_now_)) {
    if (warps_spanned()) {
      if (auto ok = span_current(); !ok) return ok;
    }
    output_has_source_ = false;  // the upscaled output is no longer this source's
    shown_source_ = false;
  }
  // The last output of the pair: the source stays the frame before the next one, written or not.
  if (last) frames_.close_pair();
  return {};
}

}  // namespace kirari::app::play
