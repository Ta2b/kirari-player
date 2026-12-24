#include "chain/run/upscale_rife.h"

#include <utility>

#include "chain/run/stage_blame.h"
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
  const auto attempt = [&](bool& op, auto write) {
    if (written || !op) return;
    ok = (ops.*write)(a, b, t, input());
    written = op = ok || ok.error().code != RefusalCode::FormatUnsupported;
  };
  if (setup_.rife == nullptr) attempt(frames_op_, &gpu::KernelOps::rife_frames);
  if (mesh_[pair_]) attempt(pair_op_, &gpu::KernelOps::rife_pair);
  if (!written) {
    ok = ops.rife_input(a, b, t, input());
    mesh_[pair_] = ok.has_value();
  }
  // Smoothed B is not the current source: its encoding will not serve as A for the next pair.
  images_[pair_] = {ok ? frames_.before().serial : 0U, ok && !smooth_.leading() ? frames_.now().serial : 0U};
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

std::expected<void, Refusal> RifePasses::run(gpu::Engine& engine, float t, std::span<gpu::Tensor> results) {
  if (auto ok = write_instant(t); !ok) return ok;
  ++runs_;
  encoded_.announce(engine, images_[pair_], pair_);
  const std::array inputs{input()};
  auto queued = blame_stage(setup_.backend->enqueue(engine, inputs, results), kMotionRefusalKey);
  if (!queued) encoded_.forget();
  return queued;
}

std::expected<void, Refusal> RifePasses::image(float t, const gpu::Tensor& into) {
  std::array results{out_->tensor()};
  if (auto ok = run(*setup_.rife, t, results); !ok) return ok;
  return setup_.backend->kernels()->rife_crop(out_->tensor(), into);
}

}  // namespace kirari::app::play
