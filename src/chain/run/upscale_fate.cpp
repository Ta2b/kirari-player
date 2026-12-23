// The fate of each output of the gpu stage (upscale_stage.h, RingStage): written, left (already on screen),
// or late. DistilDRBA's held sides and the copy of a pose after a held drawing decide there which output
// writes b.
#include <cstdint>
#include <utility>

#include "chain/run/upscale_stage.h"
#include "kernels/spec/distil_drba.h"

namespace kirari::app::play {

// A source is only left if its pair already put an interpolated frame on screen, and if that saves its SPAN.
// The one the stage kept (passed) is the newest image there is: a chain slower than the video keeps it just
// after its pts, and leaving it would freeze the screen, its SPAN done for nothing.
bool UpscaleStage::left_late(const DecodedFrame& frame, std::uint32_t output) const {
  if (!late_fate_now_) return false;
  const bool source = plan_.at(output).t >= 1.0F;
  if (source && (middles_done_ == 0 || engines_.warps_spanned())) return false;
  return grid_.late(frame, output);
}

RingStage::Fate UpscaleStage::on_screen(Again source) {
  // a only if SPAN's output of it is still there: its grain is not worth a pass.
  if (!grain_moves_ || (source == Again::Before && !(before_shown() && span_.before_ready())))
    return Fate::Same;
  again_ = source;
  return Fate::Write;
}

RingStage::Fate UpscaleStage::fate(const DecodedFrame& frame, std::uint32_t output) {
  again_ = Again::No;
  if (held_same_) return Fate::Same;
  // DistilDRBA also leaves an instant already past, before judging its held side; a dropped pass is not
  // amortized over any other instant.
  if (left_late(frame, output)) return Fate::Late;
  if (plan_.at(output).left) return Fate::Write;
  if (setup_.skip_held && engines_.drba() && !copy_pair_) return drba_fate(output);
  if (!copy_pair_) return Fate::Write;
  // Without an instant from 1/2 on, the last one, the nearest to it, writes b: a next pair that holds b would
  // bring it one source late.
  const OutputPlan::Instant& instant = plan_.at(output);
  if (poses_copy(true, true, instant.t) == PoseCopy::Before && !plan_.last(output))
    return on_screen(Again::Before);
  // The first instant after 1/2: b, at its pts; the following ones are already on screen.
  if (!std::exchange(copy_written_, true)) b_output_ = output;
  return writes_b(output);
}

RingStage::Fate UpscaleStage::writes_b(std::uint32_t output) {
  const Fate again = on_screen(Again::Source);
  return output == b_output_ ? Fate::Write : again;
}

void UpscaleStage::skip(const DecodedFrame& frame, std::uint32_t output) {
  grid_.served(output);
  // The copy of a pose only announced the frame that writes b, unless its grain moves.
  if ((copy_pair_ ? grain_moves_ : engines_.drba()) && setup_.live)
    setup_.live->auto_unexpect(frame.id.value, 1, plan_.at(output).t >= 1.0F);
  if (held_same_) shown_ = frame.id;  // bit for bit the image on screen
  if (!plan_.last(output)) return;
  // The next pair warps from this frame, written or not. Its SPAN was done by the output that wrote it, or is
  // the previous frame's (SpanStage::reused): current() computes nothing here, and cannot fail.
  if (auto ok = span_.current(); !ok) return;
  frames_.close_pair();
}

// Fast mode, "one frame at a time" producer (UpscaleSetup::late_fate): the pts of each instant is compared
// with the predicted clock just before its computation, and not only at the arrival of the pair. A past
// instant is neither computed nor written (left_late).
std::expected<void, Refusal> UpscaleStage::late(const DecodedFrame& frame, std::uint32_t output) {
  ++late_dropped_;
  if (plan_.at(output).left) return {};  // not one of the pair's frames
  if (setup_.live) setup_.live->auto_unexpect(frame.id.value, 1, plan_.at(output).t >= 1.0F);
  // DistilDRBA, side b held: the output in charge of writing b was judged Write, then became late while
  // waiting for a slot. b is not on screen: the next output (the source) writes it. The copy of a pose
  // (copy_written_) does not have this case: late_fate_now_ is off for it.
  if (b_shown_ && output == b_output_) b_shown_ = false;
  if (!plan_.last(output)) return {};
  // If no output has materialized B yet, the warp of the next pair needs its SPAN, even when the grid had
  // only scheduled intermediate frames and all of them are past. The source stays the frame before the next
  // one, written or not.
  if (auto ok = span_.current(); !ok) return ok;
  span_.source_dropped();
  frames_.close_pair();
  return {};
}

// DistilDRBA: a held side returns the frame of that side without a pass. Before ½ (side a held), the display
// already shows a; from ½ (side b held), the first instant writes b, the following ones and the source are
// already on screen.
RingStage::Fate UpscaleStage::drba_fate(std::uint32_t output) {
  const OutputPlan::Instant& instant = plan_.at(output);
  if (instant.t >= 1.0F) return b_shown_ ? writes_b(output) : Fate::Write;
  const auto held = drba_.side_held(instant.t);
  if (!held || !*held) return Fate::Write;  // an error comes out at produce
  if (!kernels::drba_call(instant.t).on_b) return before_shown() ? on_screen(Again::Before) : Fate::Write;
  if (!std::exchange(b_shown_, true)) b_output_ = output;
  return writes_b(output);
}

}  // namespace kirari::app::play
