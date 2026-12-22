#include "chain/run/upscale_motion.h"

#include <algorithm>
#include <chrono>
#include <utility>

#include "chain/run/rife_plan.h"
#include "core/log.h"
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

// --- Buffers and passes ---

std::expected<void, Refusal> RifeMotion::allocate(Buffers& into) const {
  const kernels::RifeGeometry g = kernels::rife_geometry(setup_.work_width, setup_.work_height);
  if (!into.flow) {
    if (auto ok = alloc_planes(*setup_.backend, into.flow, 4, g.padded_width, g.padded_height); !ok)
      return ok;
  }
  if (into.mask) return {};
  return alloc_planes(*setup_.backend, into.mask, 1, g.padded_width, g.padded_height);
}

std::expected<void, Refusal> RifeMotion::allocate() {
  if (setup_.rife_motion == nullptr) return {};
  for (Buffers* buffers : {&mids_[0], &mids_[1], &other_}) {
    if (auto ok = allocate(*buffers); !ok) return ok;
  }
  return {};
}

gpu::Motion RifeMotion::motion_of(const Buffers& buffers) const {
  // RIFE estimates at its size, in its padded planes; the warp scales the motion.
  const kernels::RifeGeometry g = kernels::rife_geometry(setup_.work_width, setup_.work_height);
  return {.flow = buffers.flow->tensor(),
          .mask = buffers.mask->tensor(),
          .area = kernels::Window{
              .x = g.left, .y = g.top, .width = setup_.work_width, .height = setup_.work_height}};
}

std::expected<gpu::Motion, Refusal> RifeMotion::run(float t, const gpu::Motion& into) {
  std::array results{into.flow, into.mask};
  if (auto ok = passes_.run(*setup_.rife_motion, t, results); !ok)
    return std::unexpected(std::move(ok.error()));
  return into;
}

std::expected<gpu::Motion, Refusal> RifeMotion::instant_motion(std::uint32_t output, float t) {
  if (early_.ready && output < early_.runs.size()) {
    if (const auto& queued = early_.runs[output]) return *queued;
  }
  return run(t, motion_of(other_));
}

// --- The previous pairs ---

void RifeMotion::new_pair(bool follows, bool held) {
  before_ = follows ? now_ : PairMotion::Unknown;
  now_ = held ? PairMotion::Still : PairMotion::Unknown;
}

void RifeMotion::forget() {
  strong_ = false;
  motion_ = 0.0F;
  pending_.known = false;  // a measurement still in flight is no longer valid
  passes_.forget();
}

void RifeMotion::keep_measure(float biggest) {
  motion_ = biggest;
  strong_ = biggest >= kernels::single_run_motion(setup_.work_height);
}

std::expected<void, Refusal> RifeMotion::settle() {
  if (pending_.ticket == 0) return {};
  const std::uint64_t ticket = std::exchange(pending_.ticket, 0);
  auto biggest = read_back(ticket, {});
  if (!biggest) return std::unexpected(std::move(biggest.error()));
  if (pending_.known) keep_measure(*biggest * pending_.scale);
  return {};
}

// --- Motion measurement ---

void RifeMotion::measure_for_next(const gpu::Motion& motion, float scale) {
  if (auto ticket = setup_.backend->kernels()->flow_max_start(motion))
    pending_ = Pending{.ticket = *ticket, .scale = scale, .known = true};
  else
    measures_ahead_ = false;
}

void RifeMotion::measure_direct(const gpu::Motion& motion, float t) {
  // At the first instant s, the largest displacement is max(s, 1 − s) of the pair's, against 1/2 at the
  // middle: scaled to the middle (and to RIFE) for the threshold, read back at the next pair.
  measure_for_next(motion, 0.5F / std::max(t, 1.0F - t));
}

std::expected<bool, Refusal> RifeMotion::measure_own_pair(const gpu::Motion& middle, float t) {
  // The pair is decided on its own measurement, as without poses, if an instant outside the middle remains:
  // decided on the previous pair, the first strong pair after a calm one kept the extrapolated middle. One
  // host wait per such pair, SPAN of b queued before it when the warp follows it.
  if (!measures_ahead_ || (plan_.intermediates <= 1 && t == 0.5F)) return false;
  auto ticket = setup_.backend->kernels()->flow_max_start(middle);
  if (!ticket) return false;
  if (auto ok = span_.current(); !ok) return std::unexpected(std::move(ok.error()));
  auto biggest = read_back(*ticket, middle);
  if (!biggest) return std::unexpected(std::move(biggest.error()));
  keep_measure(*biggest);
  return true;
}

// A maximum motion read back by the host (ticket 0: that of motion, measured on the spot), its wait in the
// final profile ("wait from motion"): the readback follows RIFE and flow_max on the interpolation lane, the
// lowest one.
std::expected<float, Refusal> RifeMotion::read_back(std::uint64_t ticket, const gpu::Motion& motion) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  const auto asked = std::chrono::steady_clock::now();
  auto biggest = ticket != 0 ? ops.flow_max_take(ticket) : ops.flow_max_now(motion);
  waits_.keep(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - asked)
                  .count());
  return biggest;
}

// --- Pair decision ---

bool RifeMotion::goes_direct(float t) const {
  if (!shared_.engines.by_motion() || !measures_ahead_ || (setup_.live && setup_.live->keep_poses()))
    return false;
  return (strong_ && plan_.intermediates > 1) || (plan_.intermediates == 1 && t != 0.5F);
}

float RifeMotion::first_instant() const {
  const float t = plan_.instants[0].t;
  return shared_.engines.by_motion() && !goes_direct(t) ? 0.5F : t;
}

std::expected<void, Refusal> RifeMotion::decide(float t) {
  poses_ = setup_.live && setup_.live->keep_poses();
  single_run_ = false;
  if (auto ok = settle(); !ok) return ok;
  // Keeping the poses asks for the middle's motion at each instant: a single pass, at the middle.
  direct_ = goes_direct(t);
  if (direct_) {
    // The middle is not estimated: the next pair does not keep the poses from it.
    now_ = PairMotion::Unknown;
    count_passes();
    return {};
  }
  // RIFE at the middle; if more than one frame remains to be made, its maximum motion says whether this pass
  // is enough (kernels/spec/warp.h, threshold set at the working height).
  const gpu::Motion middle = motion_of(mids_[mid_]);
  if (auto ran = run(0.5F, middle); !ran) return std::unexpected(std::move(ran.error()));
  std::expected<void, Refusal> ok;
  if (poses_) {
    ok = decide_with_poses(middle, t);
  } else if (plan_.intermediates > 1) {
    ok = decide_on_middle(middle);
  }
  if (!ok) return ok;
  now_ = PairMotion::Moving;
  count_passes();
  return {};
}

std::expected<void, Refusal> RifeMotion::decide_with_poses(const gpu::Motion& middle, float t) {
  single_run_ = true;
  // A strong pair has RIFE at each instant, and not the extrapolated middle. Measured at each pair, a single
  // intermediate frame included: in Fast mode on a loaded GPU (or at ×1.5), the single instant rarely falls
  // at 1/2, and without a measurement it would keep the extrapolated middle in full motion (hatching, doubled
  // outlines). A pair whose only instant is the middle measures in the background, for the next pair's direct
  // decision (settle).
  auto measured = measure_own_pair(middle, t);
  if (!measured) return std::unexpected(std::move(measured.error()));
  if (measures_ahead_ && !*measured) measure_for_next(middle, 1.0F);
  return {};
}

std::expected<void, Refusal> RifeMotion::decide_on_middle(const gpu::Motion& middle) {
  // The pair is decided on its own middle, read back here: decided on the previous pair, the first strong
  // pair after a calm one kept the extrapolated middle (doubled outlines), for a host wait never measured.
  // Warp after SPAN: SPAN of b queued between the measurement and its readback, which does not wait for it.
  auto ticket = setup_.backend->kernels()->flow_max_start(middle);
  if (ticket) {
    if (auto ok = span_.current(); !ok) return ok;
  } else {
    measures_ahead_ = false;
  }
  auto biggest = read_back(ticket ? *ticket : 0, middle);
  if (!biggest) return std::unexpected(std::move(biggest.error()));
  motion_ = *biggest;
  single_run_ = *biggest < kernels::single_run_motion(setup_.work_height);
  strong_ = !single_run_;
  return {};
}

void RifeMotion::count_passes() {
  std::uint32_t passes = direct_ ? 0 : 1;  // the middle
  for (std::uint32_t k = 0; k < plan_.outputs; ++k) {
    const float t = plan_.instants[k].t;
    if (t < 1.0F && own_pass(t)) ++passes;
  }
  ++(passes > 1 ? multi_pairs_ : single_pairs_);
  if (direct_ && passes > 1) ++direct_pairs_;
}

bool RifeMotion::own_pass(float t) const {
  if (direct_) return true;
  // Fewer passes on strong pairs (trial): the instant near the middle is derived from it, as on a calm pair;
  // only the instants that the extended middle no longer serves go through RIFE again.
  if (poses_ && strong_ && t != 0.5F && setup_.live && setup_.live->strong_middle() &&
      middle_reaches(motion_, t, kernels::single_run_motion(setup_.work_height)))
    return false;
  // Keep the poses, strong motion: RIFE at the exact instant (RIFE's strength), the poses only apply to calm
  // pairs, where the extrapolated middle does not leave a double outline.
  if (poses_ && strong_ && t != 0.5F) return true;
  if (poses_ && before_ != PairMotion::Unknown) return false;
  if (single_run_ || t == 0.5F) return false;
  return true;  // strong motion: RIFE at this instant, its motion as is
}

// --- Interpolated output ---

std::expected<void, Refusal> RifeMotion::interpolate(std::uint32_t output, bool first,
                                                     const WarpSources& from, const Target& out) {
  const float t = plan_.instants[output].t;
  if (first && !early_.ready) {
    if (auto ok = decide(t); !ok) return ok;
  }
  if (direct_) {
    // Taken from the start at every instant, its measurement of the first one read back at the next pair. A
    // pass queued at the arrival of the pair was measured there.
    const bool queued = early_.ready && early_.runs[output];
    auto motion = instant_motion(output, t);
    if (!motion) return std::unexpected(std::move(motion.error()));
    if (first && !queued) measure_direct(*motion, t);
    if (auto ok = span_.pair(); !ok) return ok;
    return blend(setup_, from, at_instant(*motion), t, out);
  }
  // Warp after SPAN: b upscaled here (if the readback of the maximum motion has not already queued it), after
  // the RIFE pass and the measurement the host waits for: they do not go behind SPAN.
  if (auto ok = span_.pair(); !ok) return ok;
  if (own_pass(t)) {
    auto motion = instant_motion(output, t);
    if (!motion) return std::unexpected(std::move(motion.error()));
    return blend(setup_, from, at_instant(*motion), t, out);
  }
  if (strong_ && t != 0.5F) ++strong_derived_;
  const gpu::Motion middle = motion_of(mids_[mid_]);
  // Strong pair: its other instants are RIFE at the exact instant (own_pass), without poses; its middle
  // follows the same law. With the poses after a held drawing, the middle would jump to b between linear 1/4
  // and 3/4: the next frame would move backward (backward steps every other pair on a fast-moving drawing on
  // twos).
  if (poses_ && before_ != PairMotion::Unknown && !strong_) {
    const gpu::Motion previous = motion_of(mids_[mid_ ^ 1U]);
    return blend_poses(setup_, from, middle, before_ == PairMotion::Moving ? &previous : nullptr, t, out);
  }
  return blend(setup_, from, middle, t, out);
}

// --- Summary in the log ---

void RifeMotion::log() const {
  if (setup_.rife_motion != nullptr) {
    log_channel("gpu")->info(
        "RIFE motion: {} passes; {} pairs with one pass, {} with several (of which {} without a middle pass)",
        passes_.runs(), single_pairs_, multi_pairs_, direct_pairs_);
  }
  if (strong_derived_ != 0)
    log_channel("gpu")->info("strong pairs: {} instants deduced from the middle (fewer RIFE passes)",
                             strong_derived_);
}

void RifeMotion::log_early() const {
  if (early_.passes == 0) return;
  log_channel("gpu")->info(
      "RIFE: {} passes queued on the arrival of {} pairs, without waiting for their slot", early_.passes,
      early_.pairs);
}

}  // namespace kirari::app::play
