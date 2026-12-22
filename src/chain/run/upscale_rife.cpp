#include "chain/run/upscale_rife.h"

#include <utility>

#include "chain/run/stage_blame.h"
#include "core/log.h"
#include "core/trace.h"
#include "kernels/spec/rife.h"

namespace kirari::app::play {

std::expected<void, Refusal> RifePasses::allocate(std::uint32_t copies) {
  copies_ = copies;
  gpu::Backend& backend = *setup_.backend;
  const kernels::RifeGeometry g = kernels::rife_geometry(setup_.work_width, setup_.work_height);
  for (std::uint32_t i = 0; i < copies; ++i) {
    if (auto ok = alloc_planes(backend, inputs_[i], setup_.rife_planes, g.padded_width, g.padded_height); !ok)
      return ok;
  }
  if (setup_.rife == nullptr) return {};
  return alloc_planes(backend, out_, 3, g.padded_width, g.padded_height);
}

// --- Input ---

std::expected<void, Refusal> RifePasses::prepare(float t) {
  pair_ = (pair_ + 1) % copies_;
  return write_pair(t);
}

std::expected<void, Refusal> RifePasses::write_pair(float t) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  const gpu::Tensor& a = frames_.before().rgb->tensor();
  const gpu::Tensor& b = smooth_.right().rgb->tensor();
  std::expected<void, Refusal> ok;
  bool written = false;
  if (mesh_[pair_] && pair_op_) {
    ok = ops.rife_pair(a, b, t, input());
    written = ok || ok.error().code != RefusalCode::FormatUnsupported;
    if (!written) pair_op_ = false;
  }
  if (!written) {
    ok = ops.rife_input(a, b, t, input());
    mesh_[pair_] = ok.has_value();
  }
  // Smoothed B is not the current source: its encoding will not serve as A for the next pair.
  images_[pair_] = {ok ? frames_.serial_before() : 0U, ok && !smooth_.leading() ? frames_.serial_now() : 0U};
  in_pair_ = ok.has_value();
  in_t_ = t;
  return ok;
}

std::expected<void, Refusal> RifePasses::write_instant(float t) {
  KIRARI_TRACE("rife.pair");
  if (in_pair_ && in_t_ == t) return {};
  if (in_pair_ && time_op_) {
    auto ok = setup_.backend->kernels()->rife_time(input(), t);
    if (ok) in_t_ = t;
    if (ok || ok.error().code != RefusalCode::FormatUnsupported) return ok;
    time_op_ = false;
  }
  return write_pair(t);
}

// --- Passes ---

void RifePasses::announce(gpu::Engine& engine) {
  // A frame number never comes back: equal numbers are the same pixels, in the same input buffer for the lone
  // instant. Another engine in between has its own encoding: nothing is announced.
  const Images& images = images_[pair_];
  if (images[0] == 0 || images[1] == 0 || encoded_.engine != &engine) {
    ++cold_;
  } else if (encoded_.buffer == pair_ && encoded_.images == images) {
    engine.next_times_only();
    ++kept_;
  } else if (encoded_.images[1] == images[0]) {
    engine.next_pair_follows();
    ++followed_;
  } else {
    ++after_gap_;  // the previous pair had no pass (held drawing, skipped instant)
  }
}

std::expected<void, Refusal> RifePasses::run(gpu::Engine& engine, float t, std::span<gpu::Tensor> results) {
  if (auto ok = write_instant(t); !ok) return ok;
  ++runs_;
  announce(engine);
  const std::array inputs{input()};
  auto queued = blame_stage(setup_.backend->enqueue(engine, inputs, results), kMotionRefusalKey);
  encoded_ = queued ? Encoded{.engine = &engine, .buffer = pair_, .images = images_[pair_]} : Encoded{};
  return queued;
}

std::expected<void, Refusal> RifePasses::image(float t, const gpu::Tensor& into) {
  std::array results{out_->tensor()};
  if (auto ok = run(*setup_.rife, t, results); !ok) return ok;
  return setup_.backend->kernels()->rife_crop(out_->tensor(), into);
}

void RifePasses::log() const {
  if (kept_ + followed_ + after_gap_ + cold_ == 0) return;
  log_channel("gpu")->info(
      "RIFE: encoding reused on {} passes, B alone on {}, A and B on {} after a pair without a pass and "
      "{} "
      "cold",
      kept_, followed_, after_gap_, cold_);
}

}  // namespace kirari::app::play
