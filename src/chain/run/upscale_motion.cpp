// RIFE in the gpu stage (upscale_stage.h): RIFE's image at each instant, or its motion variant, warped at the
// output (kernels/spec/warp.h). Motion variant: one pass at the middle of the pair, whose maximum motion says
// whether it is enough for the whole pair; otherwise one pass at each instant. Without "keep the poses", a
// pair with a single instant outside the middle only has the pass of that instant. When the previous pair
// moved a lot, the middle pass is skipped: RIFE runs at every instant from the start (×3: two passes instead
// of three), and the maximum motion of the first instant, scaled to the middle and read back without waiting
// at the next pair, says whether it takes the middle pass back. Without the poses, every other pair waits for
// the maximum motion of its own middle, with the poses as without: decided on the previous pair, the first
// strong pair after a calm one kept the extrapolated middle (doubled outlines).
#include <algorithm>
#include <array>
#include <chrono>
#include <utility>

#include "chain/run/stage_blame.h"
#include "chain/run/upscale_stage.h"
#include "core/trace.h"
#include "kernels/spec/rife.h"
#include "kernels/spec/warp.h"

namespace kirari::app::play {

namespace {

// The motion of a RIFE pass at the very instant of the output (direct mode, strong pair): the warp reads it
// as is, and the global motion takes it at that instant (kernels/spec/warp_pan.h).
gpu::Motion at_instant(const gpu::Motion& motion) {
  gpu::Motion read = motion;
  read.at_instant = true;
  return read;
}

}  // namespace

// --- RIFE input ---

std::expected<void, Refusal> UpscaleStage::prepare_rife_input() {
  // The first instant RIFE will estimate: the middle for the motion variant, unless the strong motion of the
  // previous pair makes it skip (direct_run_, decided at the first instant; rife_time corrects a wrong
  // forecast).
  const bool direct = motion_direct(instants_[0].t);
  const float t = by_motion() && !direct ? 0.5F : instants_[0].t;
  rife_pair_ = (rife_pair_ + 1) % copies_;
  return write_rife_pair(t);
}

std::expected<void, Refusal> UpscaleStage::write_rife_pair(float t) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  const gpu::Tensor& a = frames_.before().at_rife();
  const gpu::Tensor& b = smooth_.right().at_rife();
  std::expected<void, Refusal> ok;
  bool written = false;
  if (rife_mesh_[rife_pair_] && rife_pair_op_) {
    ok = ops.rife_pair(a, b, t, rife_in());
    written = ok || ok.error().code != RefusalCode::FormatUnsupported;
    if (!written) rife_pair_op_ = false;
  }
  if (!written) {
    ok = ops.rife_input(a, b, t, rife_in());
    rife_mesh_[rife_pair_] = ok.has_value();
  }
  // Smoothed B is not the current source: its encoding will not serve as A for the next pair.
  rife_in_images_[rife_pair_] = {ok ? frames_.serial_before() : 0U,
                                 ok && !smooth_.leading() ? frames_.serial_now() : 0U};
  rife_in_pair_ = ok.has_value();
  rife_in_t_ = t;
  return ok;
}

std::expected<void, Refusal> UpscaleStage::fill_rife_input(float t) {
  KIRARI_TRACE("rife.pair");
  if (rife_in_pair_ && rife_in_t_ == t) return {};
  gpu::KernelOps& ops = *setup_.backend->kernels();
  if (rife_in_pair_ && rife_time_) {
    auto ok = ops.rife_time(rife_in(), t);
    if (ok) rife_in_t_ = t;
    if (ok || ok.error().code != RefusalCode::FormatUnsupported) return ok;
    rife_time_ = false;
  }
  return write_rife_pair(t);
}

bool UpscaleStage::motion_direct(float t) const {
  if (!by_motion() || !flow_max_async_ || (setup_.live && setup_.live->keep_poses())) return false;
  return (strong_motion_ && intermediates_ > 1) || (intermediates_ == 1 && t != 0.5F);
}

// --- RIFE passes ---

std::expected<void, Refusal> UpscaleStage::enqueue_rife(gpu::Engine& engine, std::span<gpu::Tensor> results) {
  return enqueue_on(engine, rife_in(), rife_in_images_[rife_pair_], rife_encoded_, results);
}

std::expected<void, Refusal> UpscaleStage::enqueue_on(gpu::Engine& engine, const gpu::Tensor& input,
                                                      const std::array<std::uint64_t, 2>& images,
                                                      RifeEncoded& last, std::span<gpu::Tensor> results) {
  // A frame number never comes back: equal numbers are the same pixels, in the same input buffer for the lone
  // instant. Another engine in between (half size) has its own encoding: nothing is announced.
  if (images[0] != 0 && images[1] != 0 && last.engine == &engine) {
    if (last.buffer == rife_pair_ && last.images == images) {
      engine.next_times_only();
      ++encodes_kept_;
    } else if (last.images[1] == images[0]) {
      engine.next_pair_follows();
      ++encodes_followed_;
    } else {
      ++encodes_after_gap_;  // the previous pair had no pass (held drawing, skipped instant)
    }
  } else {
    ++encodes_cold_;
  }
  const std::array inputs{input};
  auto queued = blame_stage(setup_.backend->enqueue(engine, inputs, results), kMotionRefusalKey);
  last = queued ? RifeEncoded{.engine = &engine, .buffer = rife_pair_, .images = images} : RifeEncoded{};
  return queued;
}

std::expected<void, Refusal> UpscaleStage::interpolate_image(float t) {
  if (gmfss_only()) return run_gmfss(t, middle());  // GMFSS alone, like RIFE image
  if (auto ok = fill_rife_input(t); !ok) return ok;
  std::array results{rife_out_->tensor()};
  if (auto ok = enqueue_rife(*setup_.rife, results); !ok) return ok;
  return setup_.backend->kernels()->rife_crop(rife_out_->tensor(), middle());
}

std::expected<void, Refusal> UpscaleStage::run_motion(float t, const gpu::Tensor& flow,
                                                      const gpu::Tensor& mask) {
  if (auto ok = fill_rife_input(t); !ok) return ok;
  std::array results{flow, mask};
  ++rife_runs_;
  return enqueue_rife(*setup_.rife_motion, results);
}

gpu::Motion UpscaleStage::mid_motion(std::uint32_t index) const {
  const MotionBuffers& mid = mids_[index];
  // RIFE estimates at its size, in its padded planes; the warp scales the motion.
  const kernels::RifeGeometry g = kernels::rife_geometry(setup_.rife_width, setup_.rife_height);
  return {.flow = mid.flow->tensor(),
          .mask = mid.mask->tensor(),
          .area = kernels::Window{
              .x = g.left, .y = g.top, .width = setup_.rife_width, .height = setup_.rife_height}};
}

// --- Motion measurement ---

void UpscaleStage::forget_motion() {
  strong_motion_ = false;
  pair_motion_ = 0.0F;
  motion_measured_ = false;
  motion_.known = false;  // a measurement still in flight is no longer valid
  rife_encoded_ = {};     // nor the encoding of the frames before the cut or the jump
}

std::expected<void, Refusal> UpscaleStage::settle_motion() {
  if (motion_.ticket == 0) return {};
  const std::uint64_t ticket = std::exchange(motion_.ticket, 0);
  auto biggest = setup_.backend->kernels()->flow_max_take(ticket);
  if (!biggest) return std::unexpected(std::move(biggest.error()));
  motion_measured_ = motion_.known;
  if (motion_.known) {
    pair_motion_ = *biggest * motion_.scale;
    strong_motion_ = pair_motion_ >= kernels::single_run_motion(setup_.rife_height);
  }
  return {};
}

std::expected<bool, Refusal> UpscaleStage::measure_own_pair(const gpu::Motion& middle, float t) {
  // The pair is decided on its own measurement, as without poses, if an instant outside the middle remains:
  // decided on the previous pair, the first strong pair after a calm one kept the extrapolated middle. One
  // host wait per such pair, SPAN of b queued before it when the warp follows it.
  if (!flow_max_async_ || (intermediates_ <= 1 && t == 0.5F)) return false;
  gpu::KernelOps& ops = *setup_.backend->kernels();
  auto ticket = ops.flow_max_start(middle);
  if (!ticket) return false;
  if (warps_spanned()) {
    if (auto ok = span_current(); !ok) return std::unexpected(std::move(ok.error()));
  }
  auto biggest = ops.flow_max_take(*ticket);
  if (!biggest) return std::unexpected(std::move(biggest.error()));
  pair_motion_ = *biggest;
  strong_motion_ = pair_motion_ >= kernels::single_run_motion(setup_.rife_height);
  return true;
}

// --- Warp at the output ---

std::expected<void, Refusal> UpscaleStage::interpolate_direct(std::uint32_t output, float t,
                                                              const gpu::Motion& other,
                                                              const WarpSources& from, const Target& out) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  // In direct mode, every instant takes its own pass (strong_pass).
  auto run = strong_for(output, t, other);
  if (!run) return std::unexpected(std::move(run.error()));
  // Pass queued at the arrival of the pair: the measurement of the first instant is already launched there
  // (run_early).
  if (first_middle() && !(early_.ready && early_.runs[output])) {
    // At the first instant s, the largest displacement is max(s, 1 − s) of the pair's, against 1/2 at the
    // middle: scaled to the middle (and to RIFE) for the threshold, read back at the next pair.
    auto ticket = ops.flow_max_start(*run);
    if (ticket) {
      motion_ = PendingMotion{.ticket = *ticket, .scale = 0.5F / std::max(t, 1.0F - t), .known = true};
    } else {
      flow_max_async_ = false;
    }
  }
  if (warps_spanned()) {
    if (auto ok = span_current(); !ok) return ok;
  }
  return blend(setup_, from, at_instant(*run), t, out);
}

// --- Pair decision and interpolated output ---

// The maximum motion of the middle read back by the host (ticket 0: measured on the spot), its wait in the
// final profile ("motion wait"): the readback follows RIFE and flow_max on the interpolation lane, the lowest
// one.
std::expected<float, Refusal> UpscaleStage::read_motion(std::uint64_t ticket, const gpu::Motion& middle) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  const auto asked = std::chrono::steady_clock::now();
  auto biggest = ticket != 0 ? ops.flow_max_take(ticket) : ops.flow_max_now(middle);
  motion_waits_.keep(
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - asked)
          .count());
  return biggest;
}

std::expected<void, Refusal> UpscaleStage::begin_motion_pair(float t) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  const gpu::Motion middle = mid_motion(mid_);
  poses_ = setup_.live && setup_.live->keep_poses();
  single_run_ = false;
  if (auto ok = settle_motion(); !ok) return ok;
  // Keeping the poses asks for the middle's motion at each instant: a single pass, at the middle.
  direct_run_ = motion_direct(t);
  if (direct_run_) {
    ++multi_pairs_;
    ++direct_pairs_;
    // The middle is not estimated: the next pair does not keep the poses from it.
    now_ = PairMotion::Unknown;
    return {};
  }
  // RIFE at the middle; if more than one frame remains to be made, its maximum motion says whether this pass
  // is enough (kernels/spec/warp.h, threshold set at RIFE's height).
  if (auto ok = run_motion(0.5F, middle.flow, middle.mask); !ok) return ok;
  if (poses_) {
    single_run_ = true;
    // A strong pair has RIFE at each instant, and not the extrapolated middle. Measured at each pair, a
    // single intermediate frame included: in Fast mode on a loaded GPU (or at ×1.5), the single instant
    // rarely falls at 1/2, and without a measurement it would keep the extrapolated middle in full motion
    // (hatching, doubled outlines). A pair whose only instant is the middle measures in the background, for
    // the next pair's direct decision (settle_motion).
    auto measured = measure_own_pair(middle, t);
    if (!measured) return std::unexpected(std::move(measured.error()));
    // The middle did not change: the next pair takes back the measurement already read, or the one still in
    // flight.
    motion_measured_ = *measured;
    if (flow_max_async_ && !*measured) {
      if (auto ticket = ops.flow_max_start(middle))
        motion_ = PendingMotion{.ticket = *ticket, .scale = 1.0F, .known = true};
      else
        flow_max_async_ = false;
    }
    if (strong_motion_ && (intermediates_ > 1 || t != 0.5F)) ++multi_pairs_;
  } else if (intermediates_ > 1) {
    // The pair is decided on its own middle, read back here: decided on the previous pair, the first strong
    // pair after a calm one kept the extrapolated middle (doubled outlines), for a host wait never measured.
    // Warp after SPAN: SPAN of b queued between the measurement and its readback, which does not wait for it.
    auto ticket = ops.flow_max_start(middle);
    std::expected<float, Refusal> biggest;
    if (ticket) {
      if (warps_spanned()) {
        if (auto ok = span_current(); !ok) return ok;
      }
      biggest = read_motion(*ticket, middle);
    } else {
      flow_max_async_ = false;
      biggest = read_motion(0, middle);
    }
    if (!biggest) return std::unexpected(std::move(biggest.error()));
    motion_measured_ = flow_max_async_;
    pair_motion_ = *biggest;
    single_run_ = *biggest < kernels::single_run_motion(setup_.rife_height);
    strong_motion_ = !single_run_;
    if (single_run_) {
      ++single_pairs_;
    } else {
      ++multi_pairs_;
    }
  }
  now_ = PairMotion::Moving;
  return {};
}

bool UpscaleStage::strong_pass(float t) const {
  if (direct_run_) return true;
  // Fewer passes on strong pairs (trial): the instant near the middle is derived from it, as on a calm pair;
  // only the instants that the extended middle no longer serves go through RIFE again.
  if (poses_ && strong_motion_ && t != 0.5F && setup_.live && setup_.live->strong_middle() &&
      middle_reaches(pair_motion_, t, kernels::single_run_motion(setup_.rife_height)))
    return false;
  // Keep the poses, strong motion: RIFE at the exact instant (RIFE's strength), the poses only apply to calm
  // pairs, where the extrapolated middle does not leave a double outline.
  if (poses_ && strong_motion_ && t != 0.5F) return true;
  if (poses_ && before_ != PairMotion::Unknown) return false;
  if (single_run_ || t == 0.5F) return false;
  return true;  // strong motion: RIFE at this instant, its motion as is
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::expected<void, Refusal> UpscaleStage::interpolate_by_motion(std::uint32_t output,
                                                                 const WarpSources& from, const Target& out) {
  const float t = instants_[output].t;
  const gpu::Motion middle = mid_motion(mid_);
  // Motion of an instant other than the middle, as is (t = 1/2 for the warp: "estimated").
  const gpu::Motion other{.flow = flow_->tensor(), .mask = mask_->tensor(), .area = middle.area};
  // The pair is decided at its first intermediate frame, unless its arrival already did it (run_early).
  if (first_middle() && !early_.ready) {
    if (auto ok = begin_motion_pair(t); !ok) return ok;
  }
  if (direct_run_) return interpolate_direct(output, t, other, from, out);
  // Warp after SPAN: b upscaled here (if the readback of the maximum motion has not already queued it), after
  // the RIFE pass and the measurement the host waits for: they do not go behind SPAN.
  if (warps_spanned()) {
    if (auto ok = span_current(); !ok) return ok;
  }
  if (strong_pass(t)) {
    auto run = strong_for(output, t, other);
    if (!run) return std::unexpected(std::move(run.error()));
    return blend(setup_, from, at_instant(*run), t, out);
  }
  if (strong_motion_ && t != 0.5F) ++strong_derived_;
  // Strong pair: its other instants are RIFE at the exact instant (strong_pass), without poses; its middle
  // follows the same law. With the poses after a held drawing, the middle would jump to b between linear 1/4
  // and 3/4: the next frame would move backward (backward steps every other pair on a fast-moving drawing on
  // twos).
  if (poses_ && before_ != PairMotion::Unknown && !strong_motion_) {
    const gpu::Motion previous = mid_motion(mid_ ^ 1U);
    return blend_poses(setup_, from, middle, before_ == PairMotion::Moving ? &previous : nullptr, t, out);
  }
  return blend(setup_, from, middle, t, out);
}

}  // namespace kirari::app::play
