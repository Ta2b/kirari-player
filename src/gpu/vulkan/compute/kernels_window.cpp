// The crop of RIFE's window out of its padded RGB output, and the block count of the pair measurement.
// Contracts: kernels/spec/rife.h and kernels/spec/detect.h.
#include <array>
#include <format>

#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/kernel_runner.h"
#include "kernels/spec/detect.h"

namespace kirari::gpu::vk {
namespace {

using detail::bytes_of;
using detail::groups_for;

constexpr auto kHeldBlock = static_cast<std::uint32_t>(kernels::kHeldBlock);

// The frame's window within the padded frame, read from their sizes (spec/rife.h).
kernels::RifeGeometry window_of(std::uint32_t width, std::uint32_t height, std::uint32_t padded_width,
                                std::uint32_t padded_height) {
  return kernels::rife_window(static_cast<int>(width), static_cast<int>(height),
                              static_cast<int>(padded_width), static_cast<int>(padded_height));
}

}  // namespace

std::uint32_t KernelRunner::block_count(std::uint32_t width, std::uint32_t height) {
  return groups_for(width, kHeldBlock) * groups_for(height, kHeldBlock);
}

Done KernelRunner::rife_crop(Recorder& recorder, const TensorView& padded, const TensorView& dst) {
  const Features& enabled = context_->caps().enabled;
  if (auto ok = check_tensor(dst, dst.planes == 0 ? 1 : dst.planes, enabled, "RIFE crop: window"); !ok) {
    return ok;
  }
  if (auto ok = check_tensor(padded, dst.planes, enabled, "RIFE crop: padded output"); !ok) return ok;
  if (padded.precision != dst.precision) {
    return refuse(RefusalCode::InputMismatch, "RIFE crop: different precisions");
  }
  if (!kernels::rife_fits(static_cast<int>(dst.width), static_cast<int>(dst.height),
                          static_cast<int>(padded.width), static_cast<int>(padded.height))) {
    return refuse(RefusalCode::InputMismatch,
                  std::format("RIFE crop: {}x{} padded, multiples of {} at least {}x{} expected",
                              padded.width, padded.height, kernels::kRifeAlign, dst.width, dst.height));
  }
  const kernels::RifeGeometry g = window_of(dst.width, dst.height, padded.width, padded.height);
  const detail::RgbWindowPush push{padded.width, padded.height, dst.width, dst.height, -g.left, -g.top, 0.0F};
  const std::array buffers{padded.buffer, dst.buffer};
  return detail::run(*pipelines_, recorder, "rgb_window", dst.precision, {}, buffers, {}, bytes_of(push),
                     {groups_for(dst.width), groups_for(dst.height), dst.planes});
}

}  // namespace kirari::gpu::vk
