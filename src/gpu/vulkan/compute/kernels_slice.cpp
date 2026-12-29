// Kernels of the vertical slice extensions (gpu/kernel_ops.h): RIFE input from RGB, measurements of an RGB
// pair, largest displacement of a motion. Same computations as the CUDA backend's kernels (gpu/nvidia:
// nets/rife/v1_kernels.cu, kernels/warp/warp.cu).
#include <array>
#include <bit>
#include <cstdint>
#include <format>
#include <span>
#include <utility>
#include <vector>

#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/kernel_runner.h"
#include "kernels/spec/detect.h"
#include "kernels/spec/warp.h"

namespace kirari::gpu::vk {
namespace {

using detail::bytes_of;
using detail::groups_for;

constexpr auto kHeldBlock = static_cast<std::uint32_t>(kernels::kHeldBlock);

}  // namespace

Done KernelRunner::rife_frames(Recorder& recorder, const TensorView& a, const TensorView& b,
                               const TensorView& input, float black, std::uint32_t planes, bool replicate) {
  const Features& enabled = context_->caps().enabled;
  if (auto ok = check_tensor(a, 3, enabled, "RIFE input: frame a"); !ok) return ok;
  if (auto ok = check_tensor(b, 3, enabled, "RIFE input: frame b"); !ok) return ok;
  if (planes < 6) return refuse(RefusalCode::InputMismatch, std::format("RIFE input: {} planes", planes));
  if (auto ok = check_tensor(input, planes, enabled, "RIFE input"); !ok) return ok;
  if (auto ok = check_same_size(a.width, a.height, b.width, b.height, "RIFE input: frames a and b"); !ok)
    return ok;
  if (a.precision != b.precision || a.precision != input.precision) {
    return refuse(RefusalCode::InputMismatch, "RIFE input: tensors of different precisions");
  }
  if (!kernels::rife_fits(static_cast<int>(a.width), static_cast<int>(a.height),
                          static_cast<int>(input.width), static_cast<int>(input.height))) {
    return refuse(RefusalCode::InputMismatch,
                  std::format("RIFE input {}x{}: multiples of {} at least {}x{} expected", input.width,
                              input.height, kernels::kRifeAlign, a.width, a.height));
  }
  return rife_images(recorder, a, &b, input, black, replicate);
}

Done KernelRunner::rife_frame(Recorder& recorder, const TensorView& frame, const TensorView& planes,
                              float black) {
  const Features& enabled = context_->caps().enabled;
  if (auto ok = check_tensor(frame, 3, enabled, "RIFE input: frame"); !ok) return ok;
  if (auto ok = check_tensor(planes, 3, enabled, "RIFE input: image"); !ok) return ok;
  if (frame.precision != planes.precision || planes.width < frame.width || planes.height < frame.height)
    return refuse(RefusalCode::InputMismatch, "RIFE input: a frame that its image does not hold");
  return rife_images(recorder, frame, nullptr, planes, black, false);
}

Done KernelRunner::rife_images(Recorder& recorder, const TensorView& a, const TensorView* b,
                               const TensorView& input, float black, bool replicate) {
  // The window is read on the tensor: the padding multiple depends on the model (spec/rife.h).
  const kernels::RifeGeometry g =
      kernels::rife_window(static_cast<int>(a.width), static_cast<int>(a.height),
                           static_cast<int>(input.width), static_cast<int>(input.height));
  const detail::RifeFramesPush push{a.width,
                                    a.height,
                                    input.width,
                                    input.height,
                                    static_cast<std::uint32_t>(g.left),
                                    static_cast<std::uint32_t>(g.top),
                                    black,
                                    replicate ? 1U : 0U};
  const std::array buffers{a.buffer, b != nullptr ? b->buffer : a.buffer, input.buffer};
  const bool fours = detail::by_fours(a) && (b == nullptr || detail::by_fours(*b)) &&
                     detail::by_fours(input) && g.left % 4 == 0;
  const std::array constants{fours ? 1U : 0U, b != nullptr ? 2U : 1U};
  return detail::run(*pipelines_, recorder, "rife_frames", input.precision, constants, buffers, {},
                     bytes_of(push), {groups_for(input.width, 32), groups_for(input.height), 1});
}

Done KernelRunner::rgb_pair_diff(Recorder& recorder, const TensorView& a, const TensorView& b,
                                 const BufferView& sums, const BufferView& worst, float levels,
                                 kernels::Coefficients k) {
  const Features& enabled = context_->caps().enabled;
  if (auto ok = check_tensor(a, 3, enabled, "measurements: frame a"); !ok) return ok;
  if (auto ok = check_tensor(b, 3, enabled, "measurements: frame b"); !ok) return ok;
  if (auto ok = check_same_size(a.width, a.height, b.width, b.height, "measurements: frames a and b"); !ok)
    return ok;
  if (a.precision != b.precision)
    return refuse(RefusalCode::InputMismatch, "measurements: different precisions");
  const std::uint32_t count = block_count(a.width, a.height);
  if (sums.size < VkDeviceSize{count} * sizeof(float) || worst.size < sizeof(std::uint32_t)) {
    return refuse(RefusalCode::InputMismatch,
                  std::format("measurements: {} B for {} block sums, {} B for the worst", sums.size, count,
                              worst.size));
  }
  if (auto ok =
          recorder.fill({.buffer = worst.buffer, .offset = worst.offset, .size = sizeof(std::uint32_t)}, 0);
      !ok) {
    return ok;
  }
  const detail::RgbPairPush push{a.width, a.height, levels, k.kr, k.kb};
  const std::array buffers{a.buffer, b.buffer, sums, worst};
  const std::array constants{detail::by_fours(a) && detail::by_fours(b) ? 1U : 0U};
  return detail::run(*pipelines_, recorder, "rgb_pair_diff", a.precision, constants, buffers, {},
                     bytes_of(push),
                     {groups_for(a.width, 4 * kHeldBlock), groups_for(a.height, kHeldBlock), 1});
}

Done KernelRunner::flow_max(Recorder& recorder, const MotionView& motion, const BufferView& result) {
  if (auto ok = check_tensor(motion.flow, 4, context_->caps().enabled, "largest motion: flow"); !ok)
    return ok;
  const kernels::Window& area = motion.area;
  const std::int64_t right = std::int64_t{area.x} + area.width;
  const std::int64_t bottom = std::int64_t{area.y} + area.height;
  if (area.x < 0 || area.y < 0 || area.width < 1 || area.height < 1 || right > motion.flow.width ||
      bottom > motion.flow.height) {
    return refuse(RefusalCode::InputMismatch,
                  std::format("largest motion: window {}x{} at ({}, {}) outside the motion {}x{}", area.width,
                              area.height, area.x, area.y, motion.flow.width, motion.flow.height));
  }
  constexpr VkDeviceSize kHistogramBytes = kernels::kFlowBins * sizeof(std::uint32_t);
  if (result.size < kHistogramBytes) return refuse(RefusalCode::InputMismatch, "largest motion: result");
  if (auto ok = recorder.fill({.buffer = result.buffer, .offset = result.offset, .size = kHistogramBytes}, 0);
      !ok) {
    return ok;
  }
  const detail::FlowMaxPush push{motion.flow.width,
                                 motion.flow.height,
                                 static_cast<std::uint32_t>(area.x),
                                 static_cast<std::uint32_t>(area.y),
                                 static_cast<std::uint32_t>(area.width),
                                 static_cast<std::uint32_t>(area.height)};
  const std::array buffers{motion.flow.buffer, result};
  return detail::run(*pipelines_, recorder, "flow_max", motion.flow.precision, {}, buffers, {},
                     bytes_of(push),
                     {groups_for(static_cast<std::uint32_t>(area.width)),
                      groups_for(static_cast<std::uint32_t>(area.height)), 1});
}

Done KernelRunner::frame_stats(Recorder& recorder, const TensorView& rgb, kernels::FrameTransfer transfer,
                               const BufferView& counts) {
  if (auto ok = check_tensor(rgb, 3, context_->caps().enabled, "analysis: frame"); !ok) return ok;
  if (rgb.width < 2 || rgb.height < 2) return refuse(RefusalCode::ShapeInvalid, "analysis: frame too small");
  if (counts.size < sizeof(kernels::FrameCounts))
    return refuse(RefusalCode::InputMismatch, std::format("analysis: {} B for the counts", counts.size));
  const detail::FrameStatsPush push{rgb.width, rgb.height, static_cast<std::uint32_t>(transfer)};
  const std::array buffers{rgb.buffer, counts};
  return detail::run(*pipelines_, recorder, "frame_stats", rgb.precision, {}, buffers, {}, bytes_of(push),
                     {1, 1, 1});
}

Done KernelRunner::deband(Recorder& recorder, const TensorView& rgb) {
  if (auto ok = check_tensor(rgb, 3, context_->caps().enabled, "deband: frame"); !ok) return ok;
  // The recording's work buffer receives the debanded frame, then gives it back: each pixel reads points up
  // to kDebandRadius around it, the frame cannot change during the pass.
  auto work = recorder.scratch(tensor_bytes(rgb.width, rgb.height, 3, rgb.precision));
  if (!work) return std::unexpected(work.error());
  TensorView debanded = rgb;
  debanded.buffer = *work;
  if (auto ok = deband_into(recorder, rgb, debanded); !ok) return ok;
  return recorder.copy(*work, rgb.buffer);
}

Done KernelRunner::deband_into(Recorder& recorder, const TensorView& in, const TensorView& out) {
  if (auto ok = check_tensor(in, 3, context_->caps().enabled, "deband: input"); !ok) return ok;
  if (auto ok = check_tensor(out, 3, context_->caps().enabled, "deband: output"); !ok) return ok;
  if (in.width != out.width || in.height != out.height || in.precision != out.precision) {
    return refuse(
        RefusalCode::InputMismatch,
        std::format("deband: input {}x{}, output {}x{}, precisions {} and {}", in.width, in.height, out.width,
                    out.height, static_cast<int>(in.precision), static_cast<int>(out.precision)));
  }
  const std::array<std::uint32_t, 2> push{in.width, in.height};
  const std::array buffers{in.buffer, out.buffer};
  return detail::run(*pipelines_, recorder, "deband", in.precision, {}, buffers, {},
                     std::as_bytes(std::span(push)), {groups_for(in.width), groups_for(in.height), 1});
}

}  // namespace kirari::gpu::vk
