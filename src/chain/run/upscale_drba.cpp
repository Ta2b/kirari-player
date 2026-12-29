#include "chain/run/upscale_drba.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <string>
#include <utility>

#include "chain/run/stage_blame.h"
#include "core/log.h"
#include "core/trace.h"
#include "kernels/spec/detect.h"
#include "kernels/spec/distil_drba.h"
#include "kernels/spec/rife.h"

namespace kirari::app::play {

// --- Buffers ---

std::expected<void, Refusal> DrbaStage::allocate() {
  gpu::Backend& backend = *setup_.backend;
  const kernels::RifeGeometry g =
      kernels::rife_geometry(setup_.work_width, setup_.work_height, kernels::kDrbaAlign);
  for (WorkFrame* frame : {&before_, &after_}) {
    if (auto ok = alloc_planes(backend, frame->rgb, 3, setup_.work_width, setup_.work_height); !ok) return ok;
  }
  for (Input& input : inputs_) {
    if (auto ok = alloc_planes(backend, input.planes, kernels::kDistilDrbaInputPlanes, g.padded_width,
                               g.padded_height);
        !ok)
      return ok;
  }
  const std::span<const std::string> names = setup_.distil_drba->input_names();
  if (names.size() != 2 || names[0] != "pair01" || names[1] != "pair12") {
    return refuse(RefusalCode::InputMismatch, "DistilDRBA: inputs \"pair01\" and \"pair12\" expected");
  }
  if (!setup_.drba_motion) return alloc_planes(backend, out_, 3, g.padded_width, g.padded_height);
  if (auto ok = alloc_planes(backend, flow_, 4, g.padded_width, g.padded_height); !ok) return ok;
  return alloc_planes(backend, mask_, 1, g.padded_width, g.padded_height);
}

// --- Arrival of a frame ---

std::expected<void, Refusal> DrbaStage::arrive(const DecodedFrame& frame, const gpu::IngestSpec& spec) {
  // The current buffer holds the frame before a: it moves into before_, which gives its buffer back.
  std::swap(before_, frames_.now());
  before_ok_ = std::exchange(continuous_, false) && frames_.follows(frame);
  if (const auto ticket = std::exchange(bridge_ticket_, std::nullopt)) {
    // The frame before is the skipped frame: kept if nothing cuts it from the resume frame.
    auto bridged = setup_.backend->kernels()->scores_take(*ticket);
    if (!bridged) return std::unexpected(std::move(bridged.error()));
    before_ok_ = frames_.follows(frame) && !pairs_.cut_between(*bridged, bridge_left_us_, bridge_right_us_);
  }
  // b is already ingested if it arrived behind the previous frame, with the current downscale: a downscale
  // changed in the menu meanwhile makes it be ingested again, like LookAhead::take.
  if (after_id_ == frame.id && after_epoch_ == frame.epoch && after_reduce_ == spec.reduce) {
    std::swap(frames_.now(), after_);
    after_id_.reset();
    frames_.head.debanded = after_debanded_;
    return {};
  }
  after_id_.reset();
  after_scores_.reset();
  after_ticket_.reset();
  auto debanded = ingest_.ingest(frame, spec, frames_.renew(frames_.now()));
  if (!debanded) return std::unexpected(std::move(debanded.error()));
  frames_.head.debanded = *debanded;
  return {};
}

// --- Measurements of (b, after) ---

void DrbaStage::keep_scores(const gpu::PairScores& scores) {
  after_scores_ = scores;
  after_scores_->left = b_at_.id;
  after_scores_->right = after_at_.id;
  after_ok_ = !pairs_.cut_between(scores, shot_us(b_at_), shot_us(after_at_));
  after_held_ = after_ok_ && kernels::is_held(scores.worst_block);
}

std::expected<void, Refusal> DrbaStage::settle(bool timed) {
  if (!after_ticket_) return {};
  // From ×2 the ticket is read back here, at the first instant on the b side, and not at the arrival of the
  // next pair: without this timer the final profile would give DistilDRBA a zero wait.
  const auto asked = std::chrono::steady_clock::now();
  auto scores = setup_.backend->kernels()->scores_take(*after_ticket_);
  if (timed)
    waits_.keep(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - asked)
            .count());
  // The ticket is only erased after a successful readback: an error met by the fate of an output comes out at
  // the next produce instead of being lost.
  if (!scores) return std::unexpected(std::move(scores.error()));
  after_ticket_.reset();
  keep_scores(*scores);
  return {};
}

std::expected<gpu::PairScores, Refusal> DrbaStage::scores(const DecodedFrame& frame) {
  // Without a timer: the stage already measures this whole call.
  if (auto ok = settle(false); !ok) return std::unexpected(std::move(ok.error()));
  if (const auto kept = std::exchange(after_scores_, std::nullopt); kept && kept->right == frame.id)
    return *kept;
  return setup_.backend->kernels()->scores_now(ingest_.decision_source(frames_.before().rgb->tensor()),
                                               ingest_.decision_source(frames_.now().rgb->tensor()));
}

std::expected<void, Refusal> DrbaStage::next(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                             const PairState& pair) {
  KIRARI_TRACE("drba.ingest");
  continuous_ = pair.continuous;
  before_held_ = pair.before_held;
  after_ok_ = false;
  after_held_ = false;
  after_ticket_.reset();
  gpu::KernelOps& ops = *setup_.backend->kernels();
  const gpu::Tensor& b = frames_.now().rgb->tensor();
  if (std::exchange(bridge_, false)) {
    // Resume after a skipped frame: it (the previous working frame) against this one, read back at the next.
    if (auto ticket = ops.scores_start(ingest_.decision_source(frames_.before().rgb->tensor()),
                                       ingest_.decision_source(b))) {
      bridge_ticket_ = *ticket;
      bridge_right_us_ = shot_us(frame);
    }
  }
  const DecodedFrame* after = shared_.next(1);
  // A frame of another size is not ingested (like LookAhead): it then arrives as the current frame, and its
  // SourceResized refusal reopens the chain.
  if (after == nullptr || after->width != setup_.source_width || after->height != setup_.source_height)
    return {};
  auto debanded = ingest_.ingest(*after, spec, frames_.renew(after_));
  if (!debanded) return std::unexpected(std::move(debanded.error()));
  after_debanded_ = *debanded;
  after_id_ = after->id;
  after_epoch_ = after->epoch;
  after_reduce_ = spec.reduce;
  if (!pair.measured) return {};
  b_at_ = source_at(frame);
  after_at_ = source_at(*after);
  const gpu::Tensor& left = ingest_.decision_source(b);
  const gpu::Tensor& right = ingest_.decision_source(after_.rgb->tensor());
  if (auto ticket = ops.scores_start(left, right)) {
    after_ticket_ = *ticket;
    return {};
  }
  auto scores = ops.scores_now(left, right);
  if (!scores) return std::unexpected(std::move(scores.error()));
  keep_scores(*scores);
  return {};
}

void DrbaStage::skipped(const DecodedFrame& frame) {
  continuous_ = false;
  bridge_ = false;
  bridge_ticket_.reset();
  if (!shared_.engines.drba() || after_id_ != frame.id || after_epoch_ != frame.epoch) return;
  // Its measurement against the frame before is no longer used: read back (the GPU finished it) so as not to
  // leave it in flight.
  if (const auto ticket = std::exchange(after_ticket_, std::nullopt)) {
    [[maybe_unused]] const auto dropped = setup_.backend->kernels()->scores_take(*ticket);
  }
  after_scores_.reset();
  after_id_.reset();
  // The skipped frame takes the place of the last computed one, which is no longer used: at the resume, it
  // moves into before_ as the frame before the pair.
  std::swap(frames_.now(), after_);
  bridge_ = true;
  bridge_left_us_ = shot_us(frame);
}

std::expected<void, Refusal> DrbaStage::forget_next() {
  for (auto* ticket : {&after_ticket_, &bridge_ticket_}) {
    if (const auto pending = std::exchange(*ticket, std::nullopt)) {
      if (auto taken = setup_.backend->kernels()->scores_take(*pending); !taken)
        return std::unexpected(std::move(taken.error()));
    }
  }
  after_scores_.reset();
  after_id_.reset();
  bridge_ = false;
  continuous_ = false;
  return {};
}

// --- Network passes ---

DrbaStage::Input& DrbaStage::input_of(const std::array<std::uint64_t, 2>& wanted,
                                      const std::array<std::uint64_t, 2>& other) {
  if (const auto held = std::ranges::find(inputs_, wanted, &Input::images); held != inputs_.end())
    return *held;
  Input* oldest = nullptr;
  for (Input& input : inputs_) {
    if (input.images != other && (oldest == nullptr || input.used < oldest->used)) oldest = &input;
  }
  return *oldest;
}

std::expected<void, Refusal> DrbaStage::fill(Input& input, const WorkFrame& first, const WorkFrame& second,
                                             float u, bool reads_time) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  const std::array wanted{first.serial, second.serial};
  if (time_op_ && input.images == wanted) {
    if (!reads_time || ops.rife_time(input.planes->tensor(), u)) return {};
    time_op_ = false;
  }
  input.images = {};
  const gpu::Tensor &a = first.rgb->tensor(), &b = second.rgb->tensor(), &planes = input.planes->tensor();
  std::expected<void, Refusal> ok;
  // The variant that gives an image warps the frames from its input.
  bool placed = frames_op_ && setup_.drba_motion;
  if (placed) {
    ok = ops.rife_frames(a, b, u, planes);
    placed = frames_op_ = ok || ok.error().code != RefusalCode::FormatUnsupported;
  }
  if (!placed) ok = ops.rife_input(a, b, u, planes);
  if (ok) input.images = wanted;
  return ok;
}

std::expected<void, Refusal> DrbaStage::run(const kernels::DrbaCall& call, std::span<gpu::Tensor> results) {
  KIRARI_TRACE("drba.pair");
  const WorkFrame& a = frames_.before();
  const WorkFrame& b = frames_.now();
  const bool whole = call.on_b ? after_ok_ : before_ok_;
  const WorkFrame& img0 = call.on_b || !whole ? a : before_;
  const WorkFrame& img1 = call.on_b ? b : a;
  const WorkFrame& img2 = call.on_b && whole ? after_ : b;
  const std::array first{img0.serial, img1.serial}, second{img1.serial, img2.serial};
  Input& pair01 = input_of(first, second);
  if (auto ok = fill(pair01, img0, img1, call.u, true); !ok) return ok;
  // The fused network does not read the time plane of pair12.
  Input& pair12 = input_of(second, first);
  if (auto ok = fill(pair12, img1, img2, call.u, !setup_.drba_fused); !ok) return ok;
  pair01.used = pair12.used = runs_ + 1;
  encoded_.announce(*setup_.distil_drba, {img0.serial, img1.serial, img2.serial});
  const std::array inputs{pair01.planes->tensor(), pair12.planes->tensor()};
  if (auto ok = setup_.backend->enqueue(*setup_.distil_drba, inputs, results); !ok) {
    encoded_.forget();
    return blame_stage(std::move(ok), kMotionRefusalKey);
  }
  ++runs_;
  if (!whole) ++edges_;
  return {};
}

// --- Outputs ---

// Held side: (before, a) without motion, DistilDRBA keeps a until ½; (b, after) without motion, it returns b
// from ½. That is what the pass would compute: the frame is copied, without a pass (animation on twos, on
// threes).
std::expected<bool, Refusal> DrbaStage::side_held(float t) {
  if (!kernels::drba_call(t).on_b) return before_ok_ && before_held_;
  if (auto ok = settle(true); !ok) return std::unexpected(std::move(ok.error()));
  return after_held_;
}

std::expected<void, Refusal> DrbaStage::interpolate(std::uint32_t output, const WarpSources& from,
                                                    const Target& out) {
  const float t = plan_.instants[output].t;
  const kernels::DrbaCall call = kernels::drba_call(t);
  const auto held = side_held(t);
  if (!held) return std::unexpected(held.error());
  copied_ = false;
  if (!*held && !setup_.drba_motion) {
    std::array results{out_->tensor()};
    if (auto ok = run(call, results); !ok) return ok;
    return setup_.backend->kernels()->rife_crop(out_->tensor(), *out.tensor);
  }
  if (!*held) {
    std::array results{flow_->tensor(), mask_->tensor()};
    if (auto ok = run(call, results); !ok) return ok;
  }
  // SPAN of b after the pass: it does not wait for it on the GPU.
  if (auto ok = span_.pair(); !ok) return ok;
  if (*held) {
    ++held_;
    copied_ = true;
    return copy_out(setup_, call.on_b ? from.b : from.a, out);
  }
  // The graph's final warp reads the center frame (flow 0-1, mask weight) and the one on the chosen side
  // (flow 2-3): a then b before ½, b then a from ½. The motion is that of the instant, as is; the instant
  // passed to the warp (t from a, or 1 − t from b) only serves the global motion. Estimated at the
  // working size in its padded planes: the warp scales the motion to its images.
  const kernels::RifeGeometry g =
      kernels::rife_geometry(setup_.work_width, setup_.work_height, kernels::kDrbaAlign);
  const gpu::Motion motion{
      .flow = flow_->tensor(),
      .mask = mask_->tensor(),
      .area =
          kernels::Window{.x = g.left, .y = g.top, .width = setup_.work_width, .height = setup_.work_height},
      .at_instant = true};
  return call.on_b ? blend(setup_, {.a = from.b, .b = from.a}, motion, 1.0F - t, out)
                   : blend(setup_, from, motion, t, out);
}

void DrbaStage::log() const {
  if (setup_.distil_drba == nullptr) return;
  log_channel("gpu")->info(
      "DistilDRBA: {} passes, of which {} without the frame on one side (start, cut); {} instants without "
      "a pass "
      "(held side)",
      runs_, edges_, held_);
  encoded_.log("DistilDRBA");
}

}  // namespace kirari::app::play
