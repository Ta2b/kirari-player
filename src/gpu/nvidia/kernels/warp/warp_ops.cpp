// Warp and blend by RIFE's motion (warp.h) in the CUDA backend: warp_blend of the KernelOps contract,
// warp_blend_poses (keeping the poses) and flow_max_now, extensions of the vertical slice; their _ring
// variants write the image directly into the slot.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <format>
#include <span>
#include <string>
#include <utility>

#include "gpu/nvidia/backend.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/kernels/texel.h"
#include "gpu/nvidia/kernels/warp/warp.h"
#include "gpu/nvidia/sched/pool.h"
#include "gpu/nvidia/tensor_access.h"
#include "kernels/spec/warp.h"

namespace kirari::gpu::cuda {
namespace {

constexpr std::size_t kHistogramBytes = kernels::kFlowBins * sizeof(unsigned int);

// --- Input checks ---

// 1 × 4 flow and 1 × 1 mask of the same size, a non-empty window included in their planes. Without an output
// tensor, the warp writes into the ring's slot, of the images' size.
bool ring_fits(const RingTarget* ring, const Tensor& a) {
  return ring != nullptr && ring->slot != nullptr && ring->slot->width == width_of(a) &&
         ring->slot->height == height_of(a);
}

// Images a and b, and the output (a tensor, or the ring's slot), RGB FP16 of the same size; an instant in ]0,
// 1[.
std::expected<void, Refusal> check_warp_target(const Tensor& a, const Tensor& b, const Tensor* out,
                                               const RingTarget* ring, float t) {
  if (!fp16_planes(a, 3) || a.shape.dims != b.shape.dims || b.type != TensorType::F16 || b.handle == 0 ||
      (out != nullptr &&
       (a.shape.dims != out->shape.dims || out->type != TensorType::F16 || out->handle == 0))) {
    return refuse(RefusalCode::ShapeInvalid, "warp_blend: three RGB FP16 frames of the same size expected");
  }
  if (out == nullptr && !ring_fits(ring, a)) {
    return refuse(
        RefusalCode::ShapeInvalid,
        std::format("warp_blend_ring: slot of the frames' size {}x{} expected", width_of(a), height_of(a)));
  }
  if (!(t > 0.0F && t < 1.0F))
    return refuse(RefusalCode::FieldOutOfRange, std::format("warp_blend: instant {}", t));
  return {};
}

std::expected<void, Refusal> check_motion(const Motion& motion) {
  if (!fp16_planes(motion.flow, 4) || !fp16_planes(motion.mask, 1) ||
      motion.flow.shape.dims[2] != motion.mask.shape.dims[2] ||
      motion.flow.shape.dims[3] != motion.mask.shape.dims[3]) {
    return refuse(RefusalCode::ShapeInvalid, "motion: FP16 1×4 flow and 1×1 mask of the same size expected");
  }
  if (const int width = width_of(motion.mask); width != texel_row(width, Texels::kOneHalf)) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("motion: rows of {} points, a multiple of {} expected", width,
                              texel_row(1, Texels::kOneHalf)));
  }
  const kernels::Window& w = motion.area;
  if (w.x < 0 || w.y < 0 || w.width < 1 || w.height < 1 || w.width > width_of(motion.flow) - w.x ||
      w.height > height_of(motion.flow) - w.y) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("motion: window {}x{} at ({}, {}) outside the planes {}x{}", w.width, w.height,
                              w.x, w.y, width_of(motion.flow), height_of(motion.flow)));
  }
  return {};
}

FlowPoints points_of(const Motion& motion) {
  return {.flow = tensor_address(motion.flow),
          .plane_width = width_of(motion.flow),
          .window_x = motion.area.x,
          .window_y = motion.area.y,
          .window_width = motion.area.width,
          .window_height = motion.area.height};
}

// The previous pair's motion, if there is one: same planes and same window as motion.
std::expected<void, Refusal> check_previous(const Motion& motion, const Motion* previous) {
  if (previous == nullptr) return {};
  if (auto ok = check_motion(*previous); !ok) return ok;
  if (previous->flow.shape.dims != motion.flow.shape.dims || previous->area.x != motion.area.x ||
      previous->area.y != motion.area.y || previous->area.width != motion.area.width ||
      previous->area.height != motion.area.height) {
    return refuse(RefusalCode::ShapeInvalid, "warp_blend_poses: motions of two different pairs");
  }
  return {};
}

}  // namespace

// --- The four inputs of the warp ---

std::expected<void, Refusal> CudaBackend::warp_blend(const Tensor& a, const Tensor& b, const Motion& motion,
                                                     float t, const Tensor& out) {
  return warp(a, b, motion, Poses{}, t, Target{.out = &out});
}

std::expected<void, Refusal> CudaBackend::warp_blend_poses(const Tensor& a, const Tensor& b,
                                                           const Motion& motion, const Motion* previous,
                                                           float t, const Tensor& out) {
  if (auto ok = check_previous(motion, previous); !ok) return ok;
  return warp(a, b, motion, Poses{.keep = true, .previous = previous}, t, Target{.out = &out});
}

std::expected<void, Refusal> CudaBackend::warp_blend_ring(const Tensor& a, const Tensor& b,
                                                          const Motion& motion, float t,
                                                          const RingTarget& ring) {
  return warp(a, b, motion, Poses{}, t, Target{.ring = &ring});
}

std::expected<void, Refusal> CudaBackend::warp_blend_poses_ring(const Tensor& a, const Tensor& b,
                                                                const Motion& motion, const Motion* previous,
                                                                float t, const RingTarget& ring) {
  if (auto ok = check_previous(motion, previous); !ok) return ok;
  return warp(a, b, motion, Poses{.keep = true, .previous = previous}, t, Target{.ring = &ring});
}

void CudaBackend::forget_pan(std::span<const std::uintptr_t> writes) {
  const auto written = [&](std::uintptr_t handle) {
    return handle != 0 && std::ranges::find(writes, handle) != writes.end();
  };
  if (written(pan_source_.a.handle) || written(pan_source_.b.handle)) pan_source_ = {};
}

// --- The warp ---

std::expected<void, Refusal> CudaBackend::warp(const Tensor& a, const Tensor& b, const Motion& motion,
                                               const Poses& poses, float t, const Target& target) {
  const Tensor* out = target.out;
  if (auto ok = check_warp_target(a, b, out, target.ring, t); !ok) return ok;
  if (auto ok = check_motion(motion); !ok) return ok;
  if (auto ok = bind_joined(target.ring); !ok) return ok;
  const auto textures = textures_of(motion);
  if (!textures) return std::unexpected(textures.error());
  WarpBlendParams params{.a = tensor_address(a),
                         .b = tensor_address(b),
                         .width = width_of(a),
                         .height = height_of(a),
                         .motion = *textures,
                         .window_x = motion.area.x,
                         .window_y = motion.area.y,
                         .window_width = motion.area.width,
                         .window_height = motion.area.height,
                         .time = t,
                         .cubic = motion.warp == kernels::RifeWarp::CatmullRom,
                         .from_middle = poses.keep || (t != 0.5F && !motion.at_instant),
                         .pan_time = motion.at_instant && !poses.keep ? t : 0.5F,
                         .keep_poses = poses.keep,
                         .out = out != nullptr ? tensor_address(*out) : nullptr};
  const std::array reads{a.handle, b.handle, motion.flow.handle, motion.mask.handle,
                         poses.previous != nullptr ? poses.previous->flow.handle : std::uintptr_t{0}};
  // The backend's scratch of the warp (the global motion, the pose field) under fixed keys, as the output: a
  // warp queued on another lane waits for the one still reading them, and the field's reallocation frees
  // nothing still read.
  const std::array writes{reinterpret_cast<std::uintptr_t>(&pan_estimate_),
                          reinterpret_cast<std::uintptr_t>(&pose_field_), out != nullptr ? out->handle : 0};
  if (auto ok = order(reads, std::span(writes).first(out != nullptr ? 3 : 2)); !ok) return ok;
  if (motion.pan_lock && !poses.keep) {
    if (auto ok = estimate_pan(a, b, params); !ok) return ok;
  }
  return launch_into(target, "warp and blend", [&](RingSurface surface) {
    WarpBlendParams into = params;
    into.surface = surface;
    return launch_warp(into, motion, poses.previous);
  });
}

std::expected<MotionTextures, Refusal> CudaBackend::textures_of(const Motion& motion) {
  const TexelImage flow{
      .height = height_of(motion.flow), .width = width_of(motion.flow), .texels = Texels::kColoursInHalves};
  TexelImage mask = flow;
  mask.texels = Texels::kOneHalf;
  MotionTextures to;
  cudaError_t error = motion_textures_.on(tensor_address(motion.flow), flow, to.flow);
  if (error == cudaSuccess) error = motion_textures_.on(tensor_address(motion.mask), mask, to.mask);
  if (auto ok = cuda_check(error, "cudaCreateTextureObject"); !ok) return std::unexpected(ok.error());
  return to;
}

// pan_global only depends on a and b (pan_time only enters at the warp): the pair's estimate serves all its
// warps as long as neither image is rewritten.
std::expected<void, Refusal> CudaBackend::estimate_pan(const Tensor& a, const Tensor& b,
                                                       WarpBlendParams& params) {
  if (pan_estimate_ == nullptr) {
    if (auto ok = pool_malloc(pan_estimate_, 4 * sizeof(float), stream_); !ok) return ok;
  }
  const PanSource source{
      .a = {a.handle, a.offset, a.shape}, .b = {b.handle, b.offset, b.shape}, .stream = stream_};
  if (pan_source_ != source) {
    pan_source_ = {};
    if (auto ok = cuda_check(launch_pan_global(params, pan_estimate_, stream_), "pan_global<<<>>>"); !ok)
      return ok;
    pan_source_ = source;
  }
  params.pan = pan_estimate_;
  return {};
}

std::expected<void, Refusal> CudaBackend::launch_warp(const WarpBlendParams& base, const Motion& motion,
                                                      const Motion* previous) {
  WarpBlendParams params = base;
  if (params.keep_poses) {
    const auto points =
        static_cast<std::size_t>(params.window_width) * static_cast<std::size_t>(params.window_height);
    if (points > pose_field_points_) {
      if (pose_field_ != nullptr) cudaFreeAsync(pose_field_, stream_);
      pose_field_ = nullptr;
      pose_field_points_ = 0;
      if (auto ok = pool_malloc(pose_field_, points * sizeof(float), stream_); !ok) return ok;
      pose_field_points_ = points;
    }
    const cudaError_t launched =
        launch_pose_field(points_of(motion), previous != nullptr ? tensor_address(previous->flow) : nullptr,
                          params.time, pose_field_, stream_);
    if (auto ok = cuda_check(launched, "pose_field<<<>>>"); !ok) return ok;
    params.pose_field = pose_field_;
  }
  return cuda_check(launch_warp_blend(params, stream_), "warp_blend<<<>>>");
}

// --- The largest motion ---

std::expected<float, Refusal> CudaBackend::flow_max_now(const Motion& motion) {
  return flow_max_start(motion).and_then([&](std::uint64_t ticket) { return flow_max_take(ticket); });
}

std::expected<std::uint64_t, Refusal> CudaBackend::flow_max_start(const Motion& motion) {
  if (auto ok = check_motion(motion); !ok) return std::unexpected(std::move(ok.error()));
  const std::uint64_t ticket = flow_tickets_ + 1;
  FlowRead& slot = flow_reads_[ticket % flow_reads_.size()];
  std::expected<void, Refusal> ready = bind();
  if (ready) ready = reserve_readback(slot, kHistogramBytes);
  if (ready) ready = order({motion.flow.handle}, {reinterpret_cast<std::uintptr_t>(slot.device)});
  if (ready) ready = cuda_check(cudaMemsetAsync(slot.device, 0, kHistogramBytes, stream_), "cudaMemsetAsync");
  if (ready) {
    ready = cuda_check(launch_flow_max(points_of(motion), slot.device, stream_), "flow_max<<<>>>");
  }
  if (ready) {
    ready =
        cuda_check(cudaMemcpyAsync(slot.host, slot.device, kHistogramBytes, cudaMemcpyDeviceToHost, stream_),
                   "cudaMemcpyAsync");
  }
  if (ready) ready = cuda_check(cudaEventRecord(slot.done, stream_), "cudaEventRecord");
  if (!ready) return std::unexpected(std::move(ready.error()));
  flow_tickets_ = ticket;
  slot.ticket = ticket;
  slot.points =
      static_cast<std::uint64_t>(motion.area.width) * static_cast<std::uint64_t>(motion.area.height);
  return ticket;
}

std::expected<float, Refusal> CudaBackend::flow_max_take(std::uint64_t ticket) {
  FlowRead& slot = flow_reads_[ticket % flow_reads_.size()];
  if (ticket == 0 || slot.ticket != ticket)
    return refuse(RefusalCode::SequenceOrder, std::format("flow_max_take: ticket {} stale", ticket));
  // Intended host wait: relaunching RIFE at the other instants depends on this maximum.
  if (auto ok = wait_event(slot.done); !ok) return std::unexpected(std::move(ok.error()));
  slot.ticket = 0;
  return kernels::flow_percentile(slot.host, slot.points);
}

}  // namespace kirari::gpu::cuda
