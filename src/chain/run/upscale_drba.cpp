// DistilDRBA in the gpu stage (upscale_stage.h, kernels/spec/distil_drba.h): four working frames, the frame
// before the pair (drba_.before), a and b (rgb_), and the one after (drba_.after), ingested as soon as it
// arrives behind b (RingStage::next) and measured against b; its measurements are reused when it becomes b.
// The buffers rotate without copying: the old frame before receives the next one.
//
// An intermediate frame: two rife_input in 7 planes, (img0, img1) and (img1, img2) at instant u of drba_call,
// one graph pass, then rife_crop. Without the frame on one side (start of epoch, cut, end of stream), the
// missing side repeats the center frame like the head and the end of infer.py. A held side (identical
// drawing) returns the frame of that side without a network pass.
#include <array>
#include <chrono>
#include <cstdint>
#include <span>
#include <string>
#include <utility>

#include "chain/run/stage_blame.h"
#include "chain/run/upscale_stage.h"
#include "core/trace.h"
#include "kernels/spec/detect.h"
#include "kernels/spec/distil_drba.h"
#include "kernels/spec/resample.h"
#include "kernels/spec/rife.h"

namespace kirari::app::play {

// --- Buffers and arrival of a frame ---

std::expected<void, Refusal> UpscaleStage::allocate_drba() {
  gpu::Backend& backend = *setup_.backend;
  // Motion variant: motion is estimated at RIFE's size (720p for larger work), on downscaled copies of the
  // four frames, and the warp deforms the working frames.
  const kernels::RifeGeometry g = drba_geometry();
  const auto alloc = [&](std::unique_ptr<gpu::TensorBuffer>& into, int channels, int width,
                         int height) -> std::expected<void, Refusal> {
    auto tensor =
        backend.alloc_tensor(gpu::TensorType::F16, gpu::Shape{.dims = {1, channels, height, width}});
    if (!tensor) return std::unexpected(std::move(tensor.error()));
    into = std::move(*tensor);
    return {};
  };
  for (auto* frame : {&drba_.before, &drba_.after}) {
    if (auto ok = alloc(*frame, 3, setup_.work_width, setup_.work_height); !ok) return ok;
  }
  if (frames_.now().reduced) {
    for (auto* frame : {&drba_.small_before, &drba_.small_after}) {
      if (auto ok = alloc(*frame, 3, setup_.rife_width, setup_.rife_height); !ok) return ok;
    }
  }
  for (auto* input : {&drba_.pair01, &drba_.pair12}) {
    if (auto ok = alloc(*input, kernels::kDistilDrbaInputPlanes, g.padded_width, g.padded_height); !ok)
      return ok;
  }
  const std::span<const std::string> names = setup_.distil_drba->input_names();
  if (names.size() != 2 || names[0] != "pair01" || names[1] != "pair12") {
    return refuse(RefusalCode::InputMismatch, "DistilDRBA: inputs \"pair01\" and \"pair12\" expected");
  }
  if (setup_.drba_motion) {
    if (auto ok = alloc(drba_.flow, 4, g.padded_width, g.padded_height); !ok) return ok;
    return alloc(drba_.mask, 1, g.padded_width, g.padded_height);
  }
  return alloc(rife_out_, 3, g.padded_width, g.padded_height);
}

std::expected<void, Refusal> UpscaleStage::drba_arrive(const DecodedFrame& frame,
                                                       const gpu::IngestSpec& spec) {
  // The current buffer holds the frame before a: it moves into before, which gives its buffer back.
  std::swap(drba_.before, frames_.now().rgb);
  if (frames_.now().reduced) std::swap(drba_.small_before, frames_.now().reduced);
  drba_.small_taken = false;
  const auto filled01 = std::exchange(drba_.filled01, {});
  const auto filled12 = std::exchange(drba_.filled12, {});
  drba_.before_ok = drba_.continuous && frames_.previous && frames_.previous->epoch == frame.epoch;
  const bool from_previous = drba_.before_ok && !drba_.bridge_ticket;
  drba_.continuous = false;
  if (drba_.bridge_ticket) {
    // The frame before is the skipped frame: kept if nothing cuts it from the resume frame.
    const auto ticket = drba_.bridge_ticket.value();
    drba_.bridge_ticket.reset();
    auto bridged = setup_.backend->kernels()->scores_take(ticket);
    if (!bridged) return std::unexpected(std::move(bridged.error()));
    drba_.before_ok = frames_.previous && frames_.previous->epoch == frame.epoch &&
                      !cut_measured(*bridged, drba_.bridge_left_pts_us, drba_.bridge_right_pts_us);
  }
  // b is already ingested if it arrived behind the previous frame, with the current downscale: a downscale
  // changed in the menu meanwhile makes it be ingested again, like take_ahead.
  if (drba_.after_id == frame.id && drba_.after_epoch == frame.epoch && drba_.after_reduce == spec.reduce) {
    std::swap(frames_.now().rgb, drba_.after);
    if (frames_.now().reduced) {
      std::swap(frames_.now().reduced, drba_.small_after);
      drba_.small_taken = true;
    }
    drba_.after_id.reset();
    frames_.debanded = drba_.after_debanded;
    // The second half of (A, B) and the first of (B, C) read the same frames (A, B, C). They only changed
    // places: the buffer recycled for the next one is not part of the trio.
    const gpu::Tensor& before = frames_.now().reduced ? drba_.small_before->tensor() : drba_.before->tensor();
    const gpu::Tensor& a = frames_.before().at_rife();
    const gpu::Tensor& b = frames_.now().at_rife();
    const bool same_triplet =
        filled01.first == &before && filled01.second == &a && filled12.first == &a && filled12.second == &b;
    if (from_previous && same_triplet) {
      drba_.filled01 = filled01;
      drba_.filled12 = filled12;
    }
    return {};
  }
  drba_.after_id.reset();
  drba_.after_scores.reset();
  drba_.after_ticket.reset();
  auto debanded = ingest_source(frame, spec, frames_.now().rgb->tensor());
  if (!debanded) return std::unexpected(std::move(debanded.error()));
  frames_.debanded = *debanded;
  return {};
}

// --- Measurements of (b, after) ---

void UpscaleStage::keep_scores_wait(std::int64_t waited_us) {
  scores_waits_.keep(waited_us);
}

std::expected<void, Refusal> UpscaleStage::settle_after_scores(bool timed) {
  if (!drba_.after_ticket) return {};
  const std::uint64_t ticket = *drba_.after_ticket;
  // From ×2 the ticket is read back here, at the first instant on the b side, and not in outputs(): without
  // this timer the final profile would give DistilDRBA a zero wait.
  const auto asked = std::chrono::steady_clock::now();
  auto scores = setup_.backend->kernels()->scores_take(ticket);
  if (timed)
    keep_scores_wait(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - asked)
            .count());
  // The ticket is only erased after a successful readback: an error returned to drba_fate comes out at the
  // next produce instead of being lost.
  if (!scores) return std::unexpected(std::move(scores.error()));
  drba_.after_ticket.reset();
  scores->left = drba_.ticket_left;
  scores->right = drba_.ticket_right;
  drba_.after_scores = *scores;
  drba_.after_ok = !cut_measured(*scores, drba_.left_pts_us, drba_.right_pts_us);
  drba_.after_held = drba_.after_ok && kernels::is_held(scores->worst_block);
  return {};
}

bool UpscaleStage::cut_measured(const gpu::PairScores& scores, std::int64_t left_pts_us,
                                std::int64_t right_pts_us) const {
  PairFacts facts{.scores = scores, .useful_area = useful_area_};
  if (setup_.live && left_pts_us != kNoPts && right_pts_us != kNoPts) {
    facts.known_cut = setup_.live->cuts().cut_between(left_pts_us, right_pts_us);
    facts.cut_burst = cut_burst_.after_cut(left_pts_us);
  }
  return pair_cut(facts);
}

std::expected<gpu::PairScores, Refusal> UpscaleStage::drba_scores(const DecodedFrame& frame) {
  // Without a timer: outputs() already measures this whole call.
  if (auto ok = settle_after_scores(false); !ok) return std::unexpected(std::move(ok.error()));
  if (drba_.after_scores && drba_.after_scores->right == frame.id) {
    gpu::PairScores kept = *drba_.after_scores;
    drba_.after_scores.reset();
    return kept;
  }
  drba_.after_scores.reset();
  return setup_.backend->kernels()->scores_now(decision_source(frames_.before().at_rife()),
                                               decision_source(frames_.now().at_rife()));
}

kernels::RifeGeometry UpscaleStage::drba_geometry() const {
  return kernels::rife_geometry(setup_.rife_width, setup_.rife_height);
}

std::expected<void, Refusal> UpscaleStage::drba_next(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                                     bool measure) {
  KIRARI_TRACE("drba.ingest");
  drba_.after_ok = false;
  drba_.after_held = false;
  drba_.after_ticket.reset();
  gpu::KernelOps& ops = *setup_.backend->kernels();
  if (std::exchange(drba_.bridge, false)) {
    // Resume after a skipped frame: it (rgb_ on the other side) against this one, read back at the next.
    if (auto ticket = ops.scores_start(decision_source(frames_.before().at_rife()),
                                       decision_source(frames_.now().at_rife()))) {
      drba_.bridge_ticket = *ticket;
      drba_.bridge_right_pts_us = frame.pts_us;
    }
  }
  const DecodedFrame* after = next();
  // A frame of another size is not ingested (like look_ahead): it then arrives as the current frame, and its
  // SourceResized refusal reopens the chain.
  if (after == nullptr || after->width != setup_.source_width || after->height != setup_.source_height)
    return {};
  auto debanded = ingest_source(*after, spec, drba_.after->tensor());
  if (!debanded) return std::unexpected(std::move(debanded.error()));
  drba_.after_debanded = *debanded;
  if (drba_.small_after) {
    if (auto ok = ops.ingest(*after, gpu::IngestSpec{}, drba_.small_after->tensor()); !ok) return ok;
  }
  drba_.after_id = after->id;
  drba_.after_epoch = after->epoch;
  drba_.after_reduce = spec.reduce;
  drba_.left_pts_us = frame.pts_us;
  drba_.right_pts_us = after->pts_us;
  if (!measure) return {};
  // The measurement is made on the downscaled copies when they exist, as under RIFE: the held-drawing
  // threshold is tuned at that size, and the pair costs fewer pixels read there.
  const gpu::Tensor& measured_after = drba_.small_after ? drba_.small_after->tensor() : drba_.after->tensor();
  if (auto ticket =
          ops.scores_start(decision_source(frames_.now().at_rife()), decision_source(measured_after))) {
    drba_.after_ticket = *ticket;
    drba_.ticket_left = frame.id;
    drba_.ticket_right = after->id;
    return {};
  }
  auto scores = ops.scores_now(decision_source(frames_.now().at_rife()), decision_source(measured_after));
  if (!scores) return std::unexpected(std::move(scores.error()));
  scores->left = frame.id;
  scores->right = after->id;
  drba_.after_scores = *scores;
  drba_.after_ok = !cut_measured(*scores, drba_.left_pts_us, drba_.right_pts_us);
  drba_.after_held = drba_.after_ok && kernels::is_held(scores->worst_block);
  return {};
}

void UpscaleStage::keep_skipped(const DecodedFrame& frame) {
  drba_.bridge = false;
  drba_.bridge_ticket.reset();
  if (!drba() || drba_.after_id != frame.id || drba_.after_epoch != frame.epoch) return;
  // Its measurement against the frame before is no longer used: read back (the GPU finished it) so as not to
  // leave it in flight.
  if (drba_.after_ticket) {
    const auto ticket = drba_.after_ticket.value();
    drba_.after_ticket.reset();
    [[maybe_unused]] const auto dropped = setup_.backend->kernels()->scores_take(ticket);
  }
  drba_.after_scores.reset();
  drba_.after_id.reset();
  // The skipped frame takes the place of the last computed one, which is no longer used: at the resume, it
  // moves into before as the frame before the pair.
  std::swap(frames_.now().rgb, drba_.after);
  if (frames_.now().reduced) std::swap(frames_.now().reduced, drba_.small_after);
  frames_.renumber();
  drba_.bridge = true;
  drba_.bridge_left_pts_us = frame.pts_us;
}

// --- Network passes ---

std::expected<void, Refusal> UpscaleStage::run_drba(const kernels::DrbaCall& call,
                                                    std::span<gpu::Tensor> results) {
  KIRARI_TRACE("drba.pair");
  gpu::KernelOps& ops = *setup_.backend->kernels();
  // The downscaled copies when motion is estimated smaller than the work (motion variant).
  const bool at_rife = frames_.now().reduced != nullptr;
  const gpu::Tensor& a = frames_.before().at_rife();
  const gpu::Tensor& b = frames_.now().at_rife();
  const gpu::Tensor& before = at_rife ? drba_.small_before->tensor() : drba_.before->tensor();
  const gpu::Tensor& after = at_rife ? drba_.small_after->tensor() : drba_.after->tensor();
  const bool whole = call.on_b ? drba_.after_ok : drba_.before_ok;
  const gpu::Tensor& img0 = call.on_b ? a : (whole ? before : a);
  const gpu::Tensor& img1 = call.on_b ? b : a;
  const gpu::Tensor& img2 = call.on_b ? (whole ? after : b) : b;
  // Returns true when the six RGB planes have been taken over.
  const auto fill = [&](gpu::TensorBuffer& input, DrbaBuffers::Filled& filled, const gpu::Tensor& first,
                        const gpu::Tensor& second, bool reads_time) -> std::expected<bool, Refusal> {
    if (drba_.time_only && filled.first == &first && filled.second == &second) {
      if (!reads_time || ops.rife_time(input.tensor(), call.u)) return true;
      drba_.time_only = false;
    }
    filled = {};
    if (auto ok = ops.rife_input(first, second, call.u, input.tensor()); !ok)
      return std::unexpected(ok.error());
    filled = {.first = &first, .second = &second};
    return false;
  };
  auto times01 = fill(*drba_.pair01, drba_.filled01, img0, img1, true);
  if (!times01) return std::unexpected(std::move(times01.error()));
  // The fused network does not read the time plane of pair12, even when it must re-encode the trio.
  auto times12 = fill(*drba_.pair12, drba_.filled12, img1, img2, !setup_.drba_fused);
  if (!times12) return std::unexpected(std::move(times12.error()));
  // The same frames, another instant: the fused engine keeps their downscales and their encodings.
  if (*times01 && *times12) setup_.distil_drba->next_times_only();
  const std::array inputs{drba_.pair01->tensor(), drba_.pair12->tensor()};
  if (auto ok = setup_.backend->enqueue(*setup_.distil_drba, inputs, results); !ok)
    return blame_stage(std::move(ok), kMotionRefusalKey);
  ++drba_.runs;
  if (!whole) ++drba_.edges;
  return {};
}

// Held side: (before, a) without motion, DistilDRBA keeps a until ½; (b, after) without motion, it returns b
// from ½. That is what the pass would compute: the frame is copied, without a pass (animation on twos, on
// threes).
bool UpscaleStage::drba_side_held(const kernels::DrbaCall& call) const {
  return call.on_b ? drba_.after_held : drba_.before_ok && before_ == PairMotion::Still;
}

std::expected<void, Refusal> UpscaleStage::interpolate_drba(std::uint32_t output) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  const kernels::DrbaCall call = kernels::drba_call(instants_[output].t);
  if (call.on_b) {
    if (auto ok = settle_after_scores(); !ok) return ok;
  }
  if (drba_side_held(call)) {
    ++drba_.held;
    drba_held_ = true;
    return ops.resample((call.on_b ? frames_.now() : frames_.before()).rgb->tensor(), kernels::Filter::Area,
                        middle());
  }
  std::array results{rife_out_->tensor()};
  if (auto ok = run_drba(call, results); !ok) return ok;
  return ops.rife_crop(rife_out_->tensor(), middle());
}

std::expected<void, Refusal> UpscaleStage::copy_out(const gpu::Tensor& image, const Target& out) const {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  if (out.ring != nullptr) return ops.write_ring(image, *out.ring->slot, out.ring->sync);
  return ops.resample(image, kernels::Filter::Area, *out.tensor);
}

std::expected<void, Refusal> UpscaleStage::interpolate_drba_motion(std::uint32_t output, bool spanned_images,
                                                                   const Target& out) {
  const kernels::DrbaCall call = kernels::drba_call(instants_[output].t);
  if (call.on_b) {
    if (auto ok = settle_after_scores(); !ok) return ok;
  }
  const bool held = drba_side_held(call);
  if (!held) {
    std::array results{drba_.flow->tensor(), drba_.mask->tensor()};
    if (auto ok = run_drba(call, results); !ok) return ok;
  }
  // SPAN of b after the pass: it does not wait for it on the GPU. The frames are read afterwards
  // (span_current chooses b's buffer).
  if (spanned_images) {
    if (auto ok = span_current(); !ok) return ok;
  }
  const gpu::Tensor& a = spanned_images ? spanned(frames_.current() ^ 1U) : frames_.before().rgb->tensor();
  const gpu::Tensor& b = spanned_images ? spanned(frames_.current()) : frames_.now().rgb->tensor();
  if (held) {
    ++drba_.held;
    drba_held_ = true;
    return copy_out(call.on_b ? b : a, out);
  }
  // The graph's final warp reads the center frame (flow 0-1, mask weight) and the one on the chosen side
  // (flow 2-3): a then b before ½, b then a from ½. The motion is that of the instant, as is; the instant
  // passed to the warp (t from a, or 1 − t from b) only serves the global motion. Estimated at RIFE's size in
  // its padded planes: the warp scales the motion to the work.
  const kernels::RifeGeometry g = drba_geometry();
  const gpu::Motion motion{
      .flow = drba_.flow->tensor(),
      .mask = drba_.mask->tensor(),
      .area =
          kernels::Window{.x = g.left, .y = g.top, .width = setup_.rife_width, .height = setup_.rife_height},
      .at_instant = true};
  const float t = instants_[output].t;
  return call.on_b ? blend(b, a, motion, 1.0F - t, out) : blend(a, b, motion, t, out);
}

}  // namespace kirari::app::play
