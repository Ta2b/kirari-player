// The fate of each output of the gpu stage (upscale_stage.h, RingStage): written, left (already on screen),
// or late. DistilDRBA's held sides and the copy of a pose after a held drawing decide there which output
// writes b.
#include <algorithm>
#include <cstdint>

#include "chain/run/upscale_stage.h"
#include "kernels/spec/distil_drba.h"

namespace kirari::app::play {

RingStage::Fate UpscaleStage::fate(const DecodedFrame& frame, std::uint32_t output) {
  if (held_same_) return Fate::Same;
  // DistilDRBA also leaves an instant already past, before judging its held side; a dropped pass is not
  // amortized over any other instant.
  if (late_fate_now_ && instant_late(frame, output)) return Fate::Late;
  if (setup_.skip_held && drba()) return drba_fate(output);
  if (!copy_pair_) return Fate::Write;
  const Instant& instant = instants_[std::min<std::size_t>(output, instants_.size() - 1)];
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
    if (instants_[std::min<std::size_t>(output, instants_.size() - 1)].t >= 1.0F || output + 1 >= outputs_) {
      previous_ = Previous{.pts_us = frame.pts_us, .id = frame.id, .epoch = frame.epoch};
    }
    return;
  }
  // The held source is not written: the stage holds it as the last one seen, as after a write.
  if (!held_same_) return;
  // reuse_span_: the upscale of the previous frame serves this one, without computation (cannot fail).
  if (auto ok = span_current(); !ok) return;
  previous_ = Previous{.pts_us = frame.pts_us, .id = frame.id, .epoch = frame.epoch};
}

RingStage::Output UpscaleStage::held_b(Output made, const DecodedFrame& frame, std::uint32_t output) {
  const bool on_b = instants_[std::min<std::size_t>(output, instants_.size() - 1)].t >= 0.5F;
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
  const Instant& instant = instants_[std::min<std::size_t>(output, instants_.size() - 1)];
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
