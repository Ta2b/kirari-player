// Keep poses on GMFSS in the CUDA backend (gpu/kernel_ops.h, nets/gmfss/poses.h): what the stage asks between
// the pair and the splats of the fusion.
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <span>

#include "gpu/nvidia/backend.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/nets/gmfss/poses.h"
#include "gpu/nvidia/tensor_access.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/gmfss_poses.h"

namespace kirari::gpu::cuda {
namespace {

bool motion_like(const Tensor& motion, const Tensor& ratios) {
  return fp16_planes(motion, kernels::kGmfssMotionChannels) && width_of(motion) == width_of(ratios) &&
         height_of(motion) == height_of(ratios);
}

// How many points of the ratios a point of the motion covers along an axis: 1, 2 or 4; 0: another size.
int covered(const Tensor& ratios, const Tensor& motion) {
  for (const int side : {1, 2, 4}) {
    if (width_of(ratios) == side * width_of(motion) && height_of(ratios) == side * height_of(motion))
      return side;
  }
  return 0;
}

}  // namespace

std::expected<void, Refusal> CudaBackend::gmfss_pose_ratios(const Tensor& before, const Tensor& from_a,
                                                            const Tensor& from_b, const Tensor& ratios) {
  const bool held = before.handle == 0;
  if (!fp16_planes(ratios, kernels::kGmfssRatioPlanes) || !motion_like(from_a, ratios) ||
      !motion_like(from_b, ratios) || (!held && !motion_like(before, ratios)))
    return refuse(RefusalCode::ShapeInvalid,
                  "gmfss_pose_ratios: FP16 motions of the first level and two planes of their size expected");
  if (auto ok = bind(); !ok) return ok;
  auto ok = held ? order({from_a.handle, from_b.handle}, {ratios.handle})
                 : order({before.handle, from_a.handle, from_b.handle}, {ratios.handle});
  if (!ok) return ok;
  const PoseRatiosParams params{.before = held ? nullptr : tensor_address(before),
                                .from_a = tensor_address(from_a),
                                .from_b = tensor_address(from_b),
                                .width = width_of(ratios),
                                .height = height_of(ratios),
                                .ratios = tensor_address(ratios)};
  GpuTiming& timing = stage("GMFSS poses: ratios");
  timing.begin(stream_);
  auto launched = cuda_check(launch_pose_ratios(params, stream_), "pose_ratios<<<>>>");
  timing.end(stream_);
  return launched;
}

std::expected<void, Refusal> CudaBackend::gmfss_pose_motions(const Tensor& ratios,
                                                             std::span<const PosedMotion> motions, float t) {
  if (!fp16_planes(ratios, kernels::kGmfssRatioPlanes))
    return refuse(RefusalCode::ShapeInvalid, "gmfss_pose_motions: two FP16 planes of ratios expected");
  if (motions.empty() || motions.size() > kMaxPosedMotions || !(t > 0.0F && t < 1.0F))
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("gmfss_pose_motions: {} motions (1 to {}), instant {} (in ]0, 1[)",
                              motions.size(), kMaxPosedMotions, t));
  std::array<PoseMotionParams, kMaxPosedMotions> launches;
  std::array<std::uintptr_t, kMaxPosedMotions + 1> reads{ratios.handle};
  std::array<std::uintptr_t, kMaxPosedMotions> writes{};
  const auto plane = static_cast<std::ptrdiff_t>(width_of(ratios)) * height_of(ratios);
  for (std::size_t i = 0; i < motions.size(); ++i) {
    const PosedMotion& m = motions[i];
    const int square = fp16_planes(m.motion, kernels::kGmfssMotionChannels) ? covered(ratios, m.motion) : 0;
    if (square == 0 || !fp16_planes(m.out, kernels::kGmfssMotionChannels) ||
        m.out.shape.dims != m.motion.shape.dims || (m.side != 0 && m.side != 1))
      return refuse(RefusalCode::ShapeInvalid,
                    "gmfss_pose_motions: FP16 motions of a level of the pair and outputs like them expected");
    launches[i] = {.ratios = static_cast<const std::uint16_t*>(tensor_address(ratios)) + m.side * plane,
                   .motion = tensor_address(m.motion),
                   .width = width_of(m.motion),
                   .height = height_of(m.motion),
                   .square = square,
                   .scale = kernels::gmfss_pose_scale(m.side, t),
                   .out = tensor_address(m.out)};
    reads[i + 1] = m.motion.handle;
    writes[i] = m.out.handle;
  }
  if (auto ok = bind(); !ok) return ok;
  if (auto ok = order(std::span(reads).first(motions.size() + 1), std::span(writes).first(motions.size()));
      !ok)
    return ok;
  GpuTiming& timing = stage("GMFSS poses: motions");
  timing.begin(stream_);
  std::expected<void, Refusal> launched;
  for (const PoseMotionParams& params : std::span(launches).first(motions.size())) {
    launched = cuda_check(launch_pose_motion(params, stream_), "pose_motion<<<>>>");
    if (!launched) break;
  }
  timing.end(stream_);
  return launched;
}

}  // namespace kirari::gpu::cuda
