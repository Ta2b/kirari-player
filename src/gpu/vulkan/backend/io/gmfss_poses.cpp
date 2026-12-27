// Keep poses on GMFSS (gpu/kernel_ops.h, kernels/spec/gmfss_poses.h), between its pair and the splats of its
// fusion, like the CUDA backend.
#include "kernels/spec/gmfss_poses.h"

#include <bit>
#include <cstdint>
#include <format>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "gpu/vulkan/backend/io/kernel_ops.h"
#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "kernels/spec/gmfss.h"

namespace kirari::gpu::vk {

using detail::add_view;
using detail::tensor_view;

std::expected<void, Refusal> VulkanKernelOps::gmfss_pose_ratios(const Tensor& before, const Tensor& from_a,
                                                                const Tensor& from_b, const Tensor& ratios) {
  auto va = tensor_view(from_a, kernels::kGmfssMotionChannels, "gmfss_pose_ratios: motion from a");
  if (!va) return std::unexpected(va.error());
  auto vb = tensor_view(from_b, kernels::kGmfssMotionChannels, "gmfss_pose_ratios: motion from b");
  if (!vb) return std::unexpected(vb.error());
  auto vr = tensor_view(ratios, kernels::kGmfssRatioPlanes, "gmfss_pose_ratios: ratios");
  if (!vr) return std::unexpected(vr.error());
  std::optional<TensorView> was;
  if (before.handle != 0) {
    auto view = tensor_view(before, kernels::kGmfssMotionChannels, "gmfss_pose_ratios: motion before");
    if (!view) return std::unexpected(view.error());
    was = *view;
  }
  OpKey key;
  key.add(OpCode::GmfssRatios).add(was ? 1U : 0U);
  if (was) add_view(key, *was);
  for (const TensorView* view : {&*va, &*vb, &*vr}) add_view(key, *view);
  auto rec = recording(
      key, [&](Recorder& r) { return runner_.gmfss_pose_ratios(r, was ? &*was : nullptr, *va, *vb, *vr); });
  if (!rec) return std::unexpected(rec.error());
  return submit("GMFSS poses", **rec);
}

std::expected<void, Refusal> VulkanKernelOps::gmfss_pose_motions(const Tensor& ratios,
                                                                 std::span<const PosedMotion> motions,
                                                                 float t) {
  // Here too, not only in the runner: a recording kept from another instant does not go through it again.
  if (motions.empty() || motions.size() > kMaxPosedMotions || !(t > 0.0F && t < 1.0F))
    return std::unexpected(
        Refusal{.code = RefusalCode::FieldOutOfRange,
                .detail = std::format("gmfss_pose_motions: {} motions (1 to {}), instant {} (in ]0, 1[)",
                                      motions.size(), kMaxPosedMotions, t)});
  auto vr = tensor_view(ratios, kernels::kGmfssRatioPlanes, "gmfss_pose_motions: ratios");
  if (!vr) return std::unexpected(vr.error());
  struct Views {
    TensorView motion;
    TensorView out;
    int side = 0;
  };
  std::vector<Views> views;
  views.reserve(motions.size());
  OpKey key;
  key.add(OpCode::GmfssPoses);
  add_view(key, *vr);
  // The scales are parameter words, in the order of the body.
  std::vector<std::uint32_t> parameters;
  for (const PosedMotion& m : motions) {
    auto motion = tensor_view(m.motion, kernels::kGmfssMotionChannels, "gmfss_pose_motions: motion");
    if (!motion) return std::unexpected(motion.error());
    auto out = tensor_view(m.out, kernels::kGmfssMotionChannels, "gmfss_pose_motions: output");
    if (!out) return std::unexpected(out.error());
    views.push_back({.motion = *motion, .out = *out, .side = m.side});
    key.add(static_cast<std::uint64_t>(m.side));
    add_view(key, *motion);
    add_view(key, *out);
    const kernels::GmfssPoseScale scale = kernels::gmfss_pose_scale(m.side, t);
    parameters.push_back(std::bit_cast<std::uint32_t>(scale.offset));
    parameters.push_back(std::bit_cast<std::uint32_t>(scale.gain));
  }
  auto rec = recording_with(key, parameters, [&](Recorder& r) -> Done {
    for (const Views& v : views) {
      if (auto ok = runner_.gmfss_pose_motion(r, *vr, v.motion, v.side, t, v.out); !ok) return ok;
    }
    return {};
  });
  if (!rec) return std::unexpected(rec.error());
  return submit("GMFSS poses", **rec);
}

}  // namespace kirari::gpu::vk
