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
#include "gpu/nvidia/kernels/warp/warp.h"
#include "gpu/nvidia/tensor_access.h"
#include "gpu/nvidia/tuned_device.h"
#include "kernels/spec/warp.h"

namespace kirari::gpu::cuda {
namespace {

constexpr std::size_t kHistogramBytes = kernels::kFlowBins * sizeof(unsigned int);
constexpr int kPackedWidth = 3840;
constexpr int kPackedHeight = 2160;
constexpr std::size_t kPackedPixels = std::size_t{kPackedWidth} * kPackedHeight;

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
  const kernels::Window& w = motion.area;
  if (w.x < 0 || w.y < 0 || w.width < 1 || w.height < 1 || w.width > width_of(motion.flow) - w.x ||
      w.height > height_of(motion.flow) - w.y) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("motion: window {}x{} at ({}, {}) outside the planes {}x{}", w.width, w.height,
                              w.x, w.y, width_of(motion.flow), height_of(motion.flow)));
  }
  return {};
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

void CudaBackend::invalidate_warp_pack(std::span<const std::uintptr_t> writes) {
  if (writes.empty()) return;
  const auto written = [&](std::uintptr_t handle) {
    return handle != 0 && std::ranges::find(writes, handle) != writes.end();
  };
  if (written(pan_source_.a.handle) || written(pan_source_.b.handle)) pan_source_ = {};
  if (warp_rgb_memory_ == nullptr) return;
  for (auto& source : warp_rgb_sources_) {
    if (source.handle != 0 && std::ranges::find(writes, source.handle) != writes.end()) source = {};
  }
}

// --- Interleaved RGB (×3 and above) ---

std::expected<bool, Refusal> CudaBackend::alloc_warp_pack() {
  if (warp_rgb_memory_ != nullptr) return true;
  const auto result = cudaMallocAsync(&warp_rgb_memory_, 2 * kPackedPixels * sizeof(uint2), stream_);
  if (result == cudaErrorMemoryAllocation) {
    const auto pending = clear_error();
    if (pending != cudaSuccess) return std::unexpected(lost_refusal(pending, "RGBA warp: allocation"));
    packed_warp_ = false;
    return false;
  }
  if (auto ok = cuda_check(result, "RGBA warp: allocation"); !ok) return std::unexpected(ok.error());
  warp_rgb_stream_ = stream_;
  return true;
}

bool CudaBackend::can_pack_warp(const WarpBlendParams& p) const {
  // reserved path: packed_warp
  return packed_warp_ && p.cubic && tuned_card(properties_) && p.width == kPackedWidth &&
         p.height == kPackedHeight;
}

std::expected<bool, Refusal> CudaBackend::pack_warp_sources(const Tensor& a, const Tensor& b,
                                                            const Tensor* out, WarpBlendParams& p) {
  const bool aliases_output = out != nullptr && (out->handle == a.handle || out->handle == b.handle);
  if (!can_pack_warp(p) || aliases_output) return false;
  if (warp_rgb_stream_ != nullptr && warp_rgb_stream_ != stream_) return false;
  auto ready = alloc_warp_pack();
  if (!ready || !*ready) return ready;
  const std::array sources{PackedWarpSource{a.handle, a.offset, a.shape},
                           PackedWarpSource{b.handle, b.offset, b.shape}};
  const std::array rgb{p.a, p.b};
  std::array<std::size_t, 2> slots{};
  for (std::size_t i = 0; i < slots.size(); ++i) {
    const auto found = std::ranges::find(warp_rgb_sources_, sources[i]);
    slots[i] = static_cast<std::size_t>(found - warp_rgb_sources_.begin());
  }
  if (slots[0] == 2) slots[0] = slots[1] == 0 ? 1 : 0;
  if (slots[1] == 2) slots[1] = sources[0] == sources[1] ? slots[0] : 1 - slots[0];
  const auto address = [this](std::size_t slot) {
    return static_cast<uint2*>(warp_rgb_memory_) + slot * kPackedPixels;
  };
  if (warp_rgb_sources_[slots[0]] != sources[0] || warp_rgb_sources_[slots[1]] != sources[1]) {
    GpuTiming& timing = stage("RGB layout of the warp");
    timing.begin(stream_);
    cudaError_t result = cudaSuccess;
    for (std::size_t i = 0; i < slots.size(); ++i) {
      auto& kept = warp_rgb_sources_[slots[i]];
      if (kept == sources[i]) continue;
      kept = {};
      result = launch_pack_warp_rgb(rgb[i], address(slots[i]), kPackedPixels, stream_);
      if (result != cudaSuccess) break;
      kept = sources[i];
    }
    timing.end(stream_);
    if (auto ok = cuda_check(result, "RGBA warp: layout"); !ok) return std::unexpected(ok.error());
  }
  p.a = address(slots[0]);
  p.b = address(slots[1]);
  return true;
}

// --- The warp ---

std::expected<void, Refusal> CudaBackend::warp(const Tensor& a, const Tensor& b, const Motion& motion,
                                               const Poses& poses, float t, const Target& target) {
  const Tensor* out = target.out;
  if (auto ok = check_warp_target(a, b, out, target.ring, t); !ok) return ok;
  if (auto ok = check_motion(motion); !ok) return ok;
  if (auto ok = bind_joined(target.ring); !ok) return ok;
  WarpBlendParams params{
      .a = tensor_address(a),
      .b = tensor_address(b),
      .width = width_of(a),
      .height = height_of(a),
      .flow = tensor_address(motion.flow),
      .mask = tensor_address(motion.mask),
      .plane_width = width_of(motion.flow),
      .plane_height = height_of(motion.flow),
      .window_x = motion.area.x,
      .window_y = motion.area.y,
      .window_width = motion.area.width,
      .window_height = motion.area.height,
      .time = t,
      .cubic = motion.warp == kernels::RifeWarp::CatmullRom,
      .from_middle = poses.keep || (t != 0.5F && !motion.at_instant),
      .pan_time = motion.at_instant && !poses.keep ? t : 0.5F,
      .keep_poses = poses.keep,
      .previous_flow = poses.previous != nullptr ? tensor_address(poses.previous->flow) : nullptr,
      .out = out != nullptr ? tensor_address(*out) : nullptr};
  const std::array reads{a.handle, b.handle, motion.flow.handle, motion.mask.handle,
                         poses.previous != nullptr ? poses.previous->flow.handle : std::uintptr_t{0}};
  // The backend's scratch of the warp (the global motion, the pose field) under fixed keys, as the output: a
  // warp queued on another lane waits for the one still reading them, and the field's reallocation frees
  // nothing still read.
  const std::array writes{reinterpret_cast<std::uintptr_t>(&pan_estimate_),
                          reinterpret_cast<std::uintptr_t>(&pose_field_), out != nullptr ? out->handle : 0};
  if (auto ok = order(reads, std::span(writes).first(out != nullptr ? 3 : 2)); !ok) return ok;
  // Global motion reads a and b as FP16 planes: before pack_warp_sources replaces them with the interleaved
  // RGB layout, which it would read as planes (wrong luminance, arbitrary offset).
  if (motion.pan_lock && !poses.keep) {
    if (auto ok = estimate_pan(a, b, params); !ok) return ok;
  }
  const auto packed = pack_warp_sources(a, b, out, params);
  if (!packed) return std::unexpected(packed.error());
  return launch_into(target, "warp and blend", [&](RingSurface surface) {
    WarpBlendParams into = params;
    into.surface = surface;
    return launch_warp(into, *packed);
  });
}

// pan_global only depends on a and b (pan_time only enters at the warp): under KIRARI_AB_WARP_PAN_ONCE, the
// pair's estimate serves all its warps as long as neither image is rewritten. Same kernel, same inputs, same
// reduction in shared memory: the same estimate.
std::expected<void, Refusal> CudaBackend::estimate_pan(const Tensor& a, const Tensor& b,
                                                       WarpBlendParams& params) {
  if (pan_estimate_ == nullptr) {
    if (auto ok =
            cuda_check(cudaMallocAsync(reinterpret_cast<void**>(&pan_estimate_), 4 * sizeof(float), stream_),
                       "cudaMallocAsync");
        !ok) {
      return ok;
    }
  }
  const PanSource source{
      .a = {a.handle, a.offset, a.shape}, .b = {b.handle, b.offset, b.shape}, .stream = stream_};
  if (!warp_pan_once_ || pan_source_ != source) {
    pan_source_ = {};
    if (auto ok = cuda_check(launch_pan_global(params, pan_estimate_, stream_), "pan_global<<<>>>"); !ok)
      return ok;
    if (warp_pan_once_) pan_source_ = source;
  }
  params.pan = pan_estimate_;
  return {};
}

std::expected<void, Refusal> CudaBackend::launch_warp(const WarpBlendParams& base, bool packed) {
  WarpBlendParams params = base;
  if (pose_field_on_ && params.keep_poses && params.from_middle) {
    const auto points =
        static_cast<std::size_t>(params.window_width) * static_cast<std::size_t>(params.window_height);
    if (points > pose_field_points_) {
      if (pose_field_ != nullptr) cudaFreeAsync(pose_field_, stream_);
      pose_field_ = nullptr;
      pose_field_points_ = 0;
      if (auto ok = cuda_check(
              cudaMallocAsync(reinterpret_cast<void**>(&pose_field_), points * sizeof(float), stream_),
              "cudaMallocAsync");
          !ok) {
        return ok;
      }
      pose_field_points_ = points;
    }
    if (auto ok = cuda_check(launch_pose_field(params, pose_field_, stream_), "pose_field<<<>>>"); !ok)
      return ok;
    params.pose_field = pose_field_;
  }
  if (packed) return cuda_check(launch_warp_blend_packed(params, stream_), "warp RGBA<<<>>>");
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
    const FlowMaxParams params{.flow = tensor_address(motion.flow),
                               .plane_width = width_of(motion.flow),
                               .plane_height = height_of(motion.flow),
                               .window_x = motion.area.x,
                               .window_y = motion.area.y,
                               .window_width = motion.area.width,
                               .window_height = motion.area.height,
                               .result = slot.device};
    ready = cuda_check(launch_flow_max(params, stream_), "flow_max<<<>>>");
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
