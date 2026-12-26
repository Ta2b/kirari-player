// Keep poses on GMFSS (kernels/spec/gmfss_poses.h): the ratios of a pair, and its motions scaled for an
// instant. Same computations as the CUDA backend's kernels (gpu/nvidia/nets/gmfss/poses.cu), reference
// kernels/ref/gmfss_poses.cpp.
#include <array>
#include <bit>
#include <cstdint>
#include <format>

#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/kernel_runner.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/gmfss_poses.h"

namespace kirari::gpu::vk {

using detail::bytes_of;
using detail::groups_for;

Done KernelRunner::gmfss_pose_ratios(Recorder& recorder, const TensorView* before, const TensorView& from_a,
                                     const TensorView& from_b, const TensorView& ratios) {
  const Features& enabled = context_->caps().enabled;
  if (auto ok = check_tensor(ratios, kernels::kGmfssRatioPlanes, enabled, "GMFSS poses: ratios"); !ok)
    return ok;
  // A held previous pair: its binding still takes a buffer, which the shader does not read.
  const TensorView& was = before != nullptr ? *before : from_a;
  for (const TensorView* motion : {&was, &from_a, &from_b}) {
    if (auto ok = check_tensor(*motion, kernels::kGmfssMotionChannels, enabled, "GMFSS poses: motion"); !ok)
      return ok;
    if (auto ok = check_same_size(ratios.width, ratios.height, motion->width, motion->height,
                                  "GMFSS poses: ratios and motion");
        !ok)
      return ok;
    if (motion->precision != ratios.precision)
      return refuse(RefusalCode::InputMismatch, "GMFSS poses: tensors of different precisions");
  }
  const detail::GmfssRatiosPush push{ratios.width, ratios.height, before != nullptr ? 1U : 0U};
  const std::array buffers{was.buffer, from_a.buffer, from_b.buffer, ratios.buffer};
  return detail::run(*pipelines_, recorder, "gmfss_pose_ratios", ratios.precision, {}, buffers, {},
                     bytes_of(push), {groups_for(ratios.width), groups_for(ratios.height), 1});
}

Done KernelRunner::gmfss_pose_motion(Recorder& recorder, const TensorView& ratios, const TensorView& motion,
                                     int side, float t, const TensorView& out) {
  const Features& enabled = context_->caps().enabled;
  if (auto ok = check_tensor(ratios, kernels::kGmfssRatioPlanes, enabled, "GMFSS poses: ratios"); !ok)
    return ok;
  for (const TensorView* view : {&motion, &out}) {
    if (auto ok = check_tensor(*view, kernels::kGmfssMotionChannels, enabled, "GMFSS poses: motion"); !ok)
      return ok;
    if (view->precision != ratios.precision)
      return refuse(RefusalCode::InputMismatch, "GMFSS poses: tensors of different precisions");
  }
  if (auto ok = check_same_size(motion.width, motion.height, out.width, out.height,
                                "GMFSS poses: motion and output");
      !ok)
    return ok;
  const std::uint32_t square = ratios.width / motion.width;
  if ((square != 1 && square != 2 && square != 4) || ratios.width != square * motion.width ||
      ratios.height != square * motion.height)
    return refuse(RefusalCode::InputMismatch, "GMFSS poses: a motion of another level");
  if ((side != 0 && side != 1) || !(t > 0.0F && t < 1.0F))
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("GMFSS poses: side {}, instant {} outside ]0, 1[", side, t));
  const kernels::GmfssPoseScale scale = kernels::gmfss_pose_scale(side, t);
  auto offset = recorder.parameter(std::bit_cast<std::uint32_t>(scale.offset));
  if (!offset) return std::unexpected(offset.error());
  auto gain = recorder.parameter(std::bit_cast<std::uint32_t>(scale.gain));
  if (!gain) return std::unexpected(gain.error());
  const detail::GmfssPosePush push{motion.width, motion.height, square, static_cast<std::uint32_t>(side)};
  const std::array buffers{ratios.buffer, motion.buffer, out.buffer, *offset, *gain};
  return detail::run(*pipelines_, recorder, "gmfss_pose_motion", out.precision, {}, buffers, {},
                     bytes_of(push), {groups_for(motion.width), groups_for(motion.height), 1});
}

}  // namespace kirari::gpu::vk
