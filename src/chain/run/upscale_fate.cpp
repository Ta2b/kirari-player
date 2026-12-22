// The fate of each output of the gpu stage (upscale_stage.h, RingStage): written, left (already on screen),
// or late. DistilDRBA's held sides and the copy of a pose after a held drawing decide there which output
// writes b.
#include <cstdint>

#include "chain/run/upscale_stage.h"
#include "kernels/spec/distil_drba.h"

namespace kirari::app::play {

RingStage::Fate UpscaleStage::fate(const DecodedFrame& frame, std::uint32_t output) {
  if (held_same_) return Fate::Same;
  // DistilDRBA also leaves an instant already past, before judging its held side; a dropped pass is not
  // amortized over any other instant.
  if (late_fate_now_ && grid_.late(frame, output)) return Fate::Late;
  if (setup_.skip_held && drba()) return drba_fate(output);
  if (!copy_pair_) return Fate::Write;
  const OutputPlan::Instant& instant = plan_.at(output);
  if (poses_copy(true, true, instant.t) == PoseCopy::Before) return Fate::Same;
  if (copy_written_) return output == b_output_ ? Fate::Write : Fate::Same;
  copy_written_ = true;
  b_output_ = output;  // the first instant after 1/2: b, at its pts; the following ones are already on screen
  return Fate::Write;
}

void UpscaleStage::skip(const DecodedFrame& frame, std::uint32_t output) {
  if (setup_.skip_held && drba()) {
    if (setup_.live) setup_.live->auto_unexpect(frame.id.value, 1);
    // The source, or the last output of a pair without a source (like late()): this frame stays the frame
    // before the next one.
    if (plan_.at(output).t >= 1.0F || plan_.last(output)) {
      frames_.close_pair();
    }
    return;
  }
  // The held source is not written: the stage holds it as the last one seen, as after a write.
  if (!held_same_) return;
  // SpanStage::reused: the upscale of the previous frame serves this one, without computation (cannot fail).
  if (auto ok = span_.current(); !ok) return;
  frames_.close_pair();
}

// Fast mode at constant step, "one frame at a time" producer (UpscaleSetup::late_fate): the pts of each
// instant is compared with the predicted clock just before its computation, and not only at the arrival of
// the pair. A past instant is neither computed nor written; the late source keeps its SPAN when the next pair
// reads it (warp after SPAN), without being written: no source is computed to be dropped.
std::expected<void, Refusal> UpscaleStage::late(const DecodedFrame& frame, std::uint32_t output) {
  ++late_dropped_;
  if (setup_.live) setup_.live->auto_unexpect(frame.id.value, 1);
  // DistilDRBA, side b held: the output in charge of writing b was judged Write, then became late while
  // waiting for a slot. b is not on screen: the next output (the source) writes it. The copy of a pose
  // (copy_written_) does not have this case: late_fate_now_ is off for it.
  if (b_shown_ && output == b_output_) b_shown_ = false;
  const OutputPlan::Instant& instant = plan_.at(output);
  const bool last = plan_.last(output);
  // If no output has materialized B yet, the warp of the next pair needs its SPAN, even when the grid had
  // only scheduled intermediate frames and all of them are past.
  if (instant.t >= 1.0F || (last && span_.awaited())) {
    if (auto ok = span_.current(); !ok) return ok;
    span_.source_dropped();
    shown_source_ = false;
  }
  // The last output of the pair: the source stays the frame before the next one, written or not.
  if (last) frames_.close_pair();
  return {};
}

RingStage::Output UpscaleStage::held_b(Output made, const DecodedFrame& frame, std::uint32_t output) {
  const bool on_b = plan_.at(output).t >= 0.5F;
  if (setup_.skip_held && drba() && drba_held_ && on_b) {
    made.left = frame.id;
    made.right = frame.id;
    shown_source_ = true;
  }
  return made;
}

// DistilDRBA: a held side returns the frame of that side without a pass. Before ½ (side a held), the display
// already shows a; from ½ (side b held), the first instant writes b, the following ones and the source are
// already on screen.
RingStage::Fate UpscaleStage::drba_fate(std::uint32_t output) {
  const OutputPlan::Instant& instant = plan_.at(output);
  if (instant.t >= 1.0F) return b_shown_ && output != b_output_ ? Fate::Same : Fate::Write;
  const kernels::DrbaCall call = kernels::drba_call(instant.t);
  if (call.on_b && !settle_after_scores()) return Fate::Write;  // the error comes out at produce
  if (!drba_side_held(call)) return Fate::Write;
  if (!call.on_b) return shown_source_ ? Fate::Same : Fate::Write;
  if (b_shown_) return output == b_output_ ? Fate::Write : Fate::Same;
  b_shown_ = true;
  b_output_ = output;
  return Fate::Write;
}

}  // namespace kirari::app::play
