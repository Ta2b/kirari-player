// Proxy that each backend library places around the backend it returns: every virtual of Backend and
// KernelOps goes through a try, and an exception thrown in the library becomes a named refusal
// (VendorCallFailed, which cites the call) before crossing the module boundary. Calls that do not return a
// refusal return the cautious value (Unknown, nullopt, false, empty). The engines are not wrapped, since the
// backend recognizes its own by dynamic_cast: their virtuals (names, next_times_only, next_pair_follows) are
// called without this net.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/log.h"
#include "core/thread.h"
#include "gpu/backend.h"
#include "gpu/kernel_ops.h"

namespace kirari::gpu {
namespace guarded_detail {

template <class T>
inline constexpr bool kIsExpected = false;
template <class T, class E>
inline constexpr bool kIsExpected<std::expected<T, E>> = true;

// The current exception, to the "backend" log. Called in a catch.
inline void log_exception(std::string_view where) noexcept {
  try {
    log_channel("backend")->error("{}", refusal_from_exception(RefusalCode::VendorCallFailed, where).detail);
  } catch (...) {  // NOLINT(bugprone-empty-catch): the log itself failed, nothing more to do
  }
}

// fn(), or the exception's refusal if fn throws; a result that is not a std::expected then returns its
// default value (nullopt, false, empty), and the exception goes to the log: empty capabilities change the
// SPAN tier or remove the fused debanding, so the problem report must be able to say so.
template <class Fn, class R = std::invoke_result_t<Fn>>
R call(std::string_view where, Fn&& fn) noexcept {
  try {
    return std::forward<Fn>(fn)();
  } catch (...) {
    if constexpr (kIsExpected<R>) {
      return std::unexpected(refusal_from_exception(RefusalCode::VendorCallFailed, where));
    } else {
      log_exception(where);
      return R{};
    }
  }
}

// The calls without a return value (drain, use_lane, unmap_fences): nothing to return, but the exception goes
// to the log instead of being lost; a release that follows a failed drain or unmap_fences can then be read.
template <class Fn>
void call_void(std::string_view where, Fn&& fn) noexcept {
  try {
    std::forward<Fn>(fn)();
  } catch (...) {
    log_exception(where);
  }
}

}  // namespace guarded_detail

class GuardedKernelOps final : public KernelOps {
 public:
  explicit GuardedKernelOps(KernelOps* inner) : in_(inner) {}

  std::expected<void, Refusal> ingest(const DecodedFrame& frame, const IngestSpec& spec,
                                      const Tensor& rgb) override {
    return guarded_detail::call("ingest", [&] { return in_->ingest(frame, spec, rgb); });
  }
  std::expected<void, Refusal> resample(const Tensor& in, kernels::Filter filter,
                                        const Tensor& out) override {
    return guarded_detail::call("resample", [&] { return in_->resample(in, filter, out); });
  }
  std::expected<void, Refusal> rife_crop(const Tensor& padded, const Tensor& out) override {
    return guarded_detail::call("rife_crop", [&] { return in_->rife_crop(padded, out); });
  }
  std::expected<void, Refusal> warp_blend(const Tensor& a, const Tensor& b, const Motion& motion, float t,
                                          const Tensor& out) override {
    return guarded_detail::call("warp_blend", [&] { return in_->warp_blend(a, b, motion, t, out); });
  }
  std::expected<void, Refusal> write_ring(const Tensor& rgb, const RingSlotDesc& slot,
                                          const RingWrite& sync) override {
    return guarded_detail::call("write_ring", [&] { return in_->write_ring(rgb, slot, sync); });
  }
  std::expected<void, Refusal> read_ring(const RingSlotDesc& slot, const RingWrite& sync,
                                         const Tensor& rgb) override {
    return guarded_detail::call("read_ring", [&] { return in_->read_ring(slot, sync, rgb); });
  }
  std::expected<void, Refusal> rife_input(const Tensor& a, const Tensor& b, float t,
                                          const Tensor& input) override {
    return guarded_detail::call("rife_input", [&] { return in_->rife_input(a, b, t, input); });
  }
  std::expected<void, Refusal> rife_time(const Tensor& input, float t) override {
    return guarded_detail::call("rife_time", [&] { return in_->rife_time(input, t); });
  }
  std::expected<void, Refusal> gmfss_frames(const Tensor& a, const Tensor& b, const Tensor& frames) override {
    return guarded_detail::call("gmfss_frames", [&] { return in_->gmfss_frames(a, b, frames); });
  }
  std::expected<void, Refusal> soft_splat_fill(std::span<const SplatJob> jobs, const Tensor& time,
                                               float t) override {
    return guarded_detail::call("soft_splat_fill", [&] { return in_->soft_splat_fill(jobs, time, t); });
  }
  std::expected<void, Refusal> gmfss_pose_ratios(const Tensor& before, const Tensor& from_a,
                                                 const Tensor& from_b, const Tensor& ratios) override {
    return guarded_detail::call("gmfss_pose_ratios",
                                [&] { return in_->gmfss_pose_ratios(before, from_a, from_b, ratios); });
  }
  std::expected<void, Refusal> gmfss_pose_motions(const Tensor& ratios, std::span<const PosedMotion> motions,
                                                  float t) override {
    return guarded_detail::call("gmfss_pose_motions",
                                [&] { return in_->gmfss_pose_motions(ratios, motions, t); });
  }
  std::expected<void, Refusal> rife_pair(const Tensor& a, const Tensor& b, float t,
                                         const Tensor& input) override {
    return guarded_detail::call("rife_pair", [&] { return in_->rife_pair(a, b, t, input); });
  }
  std::expected<void, Refusal> rife_frames(const Tensor& a, const Tensor& b, float t,
                                           const Tensor& input) override {
    return guarded_detail::call("rife_frames", [&] { return in_->rife_frames(a, b, t, input); });
  }
  std::expected<PairScores, Refusal> scores_now(const Tensor& a, const Tensor& b) override {
    return guarded_detail::call("scores_now", [&] { return in_->scores_now(a, b); });
  }
  std::expected<std::uint64_t, Refusal> scores_start(const Tensor& a, const Tensor& b) override {
    return guarded_detail::call("scores_start", [&] { return in_->scores_start(a, b); });
  }
  std::expected<PairScores, Refusal> scores_take(std::uint64_t ticket) override {
    return guarded_detail::call("scores_take", [&] { return in_->scores_take(ticket); });
  }
  std::expected<float, Refusal> flow_max_now(const Motion& motion) override {
    return guarded_detail::call("flow_max_now", [&] { return in_->flow_max_now(motion); });
  }
  std::expected<std::uint64_t, Refusal> flow_max_start(const Motion& motion) override {
    return guarded_detail::call("flow_max_start", [&] { return in_->flow_max_start(motion); });
  }
  std::expected<float, Refusal> flow_max_take(std::uint64_t ticket) override {
    return guarded_detail::call("flow_max_take", [&] { return in_->flow_max_take(ticket); });
  }
  std::expected<void, Refusal> warp_blend_poses(const Tensor& a, const Tensor& b, const Motion& motion,
                                                const Motion* previous, float t, const Tensor& out) override {
    return guarded_detail::call("warp_blend_poses",
                                [&] { return in_->warp_blend_poses(a, b, motion, previous, t, out); });
  }
  std::expected<void, Refusal> warp_blend_ring(const Tensor& a, const Tensor& b, const Motion& motion,
                                               float t, const RingTarget& target) override {
    return guarded_detail::call("warp_blend_ring",
                                [&] { return in_->warp_blend_ring(a, b, motion, t, target); });
  }
  std::expected<void, Refusal> warp_blend_poses_ring(const Tensor& a, const Tensor& b, const Motion& motion,
                                                     const Motion* previous, float t,
                                                     const RingTarget& target) override {
    return guarded_detail::call("warp_blend_poses_ring", [&] {
      return in_->warp_blend_poses_ring(a, b, motion, previous, t, target);
    });
  }
  std::expected<void, Refusal> write_yuv(const Tensor& rgb, const YuvTarget& target) override {
    return guarded_detail::call("write_yuv", [&] { return in_->write_yuv(rgb, target); });
  }
  std::expected<void, Refusal> write_tensor(const Tensor& tensor, std::span<const std::byte> bytes) override {
    return guarded_detail::call("write_tensor", [&] { return in_->write_tensor(tensor, bytes); });
  }
  std::expected<void, Refusal> read_tensor(const Tensor& tensor, std::span<std::byte> bytes) override {
    return guarded_detail::call("read_tensor", [&] { return in_->read_tensor(tensor, bytes); });
  }
  std::expected<void, Refusal> deband(const Tensor& rgb) override {
    return guarded_detail::call("deband", [&] { return in_->deband(rgb); });
  }
  bool debands_on_ingest() const override {
    return guarded_detail::call("debands_on_ingest", [&] { return in_->debands_on_ingest(); });
  }
  std::optional<DeviceMemory> device_memory() override {
    return guarded_detail::call("device_memory", [&] { return in_->device_memory(); });
  }
  std::expected<std::uint64_t, Refusal> frame_stats_start(const Tensor& rgb,
                                                          kernels::FrameTransfer transfer) override {
    return guarded_detail::call("frame_stats_start", [&] { return in_->frame_stats_start(rgb, transfer); });
  }
  std::expected<std::optional<kernels::FrameStats>, Refusal> frame_stats_take(std::uint64_t ticket) override {
    return guarded_detail::call("frame_stats_take", [&] { return in_->frame_stats_take(ticket); });
  }
  std::expected<void, Refusal> health() override {
    return guarded_detail::call("health", [&] { return in_->health(); });
  }
  std::vector<GpuStageSummary> gpu_profile() override {
    return guarded_detail::call("gpu_profile", [&] { return in_->gpu_profile(); });
  }
  bool map_fences(std::span<std::byte> block) override {
    return guarded_detail::call("map_fences", [&] { return in_->map_fences(block); });
  }
  void unmap_fences(std::span<std::byte> block) override {
    guarded_detail::call_void("unmap_fences", [&] { in_->unmap_fences(block); });
  }

 private:
  KernelOps* in_;
};

class GuardedBackend final : public Backend {
 public:
  // The kernels live as long as the backend: their proxy is made once, here.
  explicit GuardedBackend(std::unique_ptr<Backend> inner) : in_(std::move(inner)) {
    if (KernelOps* ops = in_->kernels(); ops != nullptr) kernels_ = std::make_unique<GuardedKernelOps>(ops);
  }

  BackendCaps capabilities() const override {
    return guarded_detail::call("capabilities", [&] { return in_->capabilities(); });
  }
  std::expected<Artifact, Refusal> build(const ModelSpec& model, const ShapeSet& shapes,
                                         Progress& progress) override {
    return guarded_detail::call("build", [&] { return in_->build(model, shapes, progress); });
  }
  std::expected<std::unique_ptr<Engine>, Refusal> load(const Artifact& artifact) override {
    return guarded_detail::call("load", [&] { return in_->load(artifact); });
  }
  std::expected<std::unique_ptr<TensorBuffer>, Refusal> alloc_tensor(TensorType type,
                                                                     const Shape& shape) override {
    return guarded_detail::call("alloc_tensor", [&] { return in_->alloc_tensor(type, shape); });
  }
  KernelOps* kernels() override { return kernels_.get(); }
  std::expected<void, Refusal> enqueue(Engine& engine, std::span<const Tensor> inputs,
                                       std::span<Tensor> outputs) override {
    return guarded_detail::call("enqueue", [&] { return in_->enqueue(engine, inputs, outputs); });
  }
  std::expected<Fence, Refusal> signal() override {
    return guarded_detail::call("signal", [&] { return in_->signal(); });
  }
  std::expected<void, Refusal> wait(const Fence& fence) override {
    return guarded_detail::call("wait", [&] { return in_->wait(fence); });
  }
  void drain() override {
    guarded_detail::call_void("drain", [&] { in_->drain(); });
  }
  void use_lane(Lane lane) override {
    guarded_detail::call_void("use_lane", [&] { in_->use_lane(lane); });
  }
  std::expected<void, Refusal> enqueue_ring(Engine& engine, std::span<const Tensor> inputs,
                                            std::span<Tensor> outputs, const RingTarget& target) override {
    return guarded_detail::call("enqueue_ring",
                                [&] { return in_->enqueue_ring(engine, inputs, outputs, target); });
  }

 private:
  std::unique_ptr<Backend> in_;
  std::unique_ptr<GuardedKernelOps> kernels_;
};

}  // namespace kirari::gpu
