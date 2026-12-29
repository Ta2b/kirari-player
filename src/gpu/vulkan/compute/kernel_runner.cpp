// Constant RIFE input, warp and blend. The other kernels are in kernels_color.cpp
// (colour, resampling) and kernels_window.cpp (windows, detections).
#include "gpu/vulkan/compute/kernel_runner.h"

#include <array>
#include <bit>
#include <cstdint>
#include <format>

#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/weights.h"

namespace kirari::gpu::vk {
namespace {

using detail::bytes_of;
using detail::groups_for;

// The motion window fits in its plane; on 64 bits, x + width does not overflow.
Done check_window(const kernels::Window& area, const TensorView& flow) {
  const std::int64_t right = std::int64_t{area.x} + area.width;
  const std::int64_t bottom = std::int64_t{area.y} + area.height;
  if (area.x >= 0 && area.y >= 0 && area.width >= 1 && area.height >= 1 && right <= flow.width &&
      bottom <= flow.height)
    return {};
  return refuse(RefusalCode::InputMismatch,
                std::format("warp: window {}x{} at ({}, {}) outside the motion {}x{}", area.width,
                            area.height, area.x, area.y, flow.width, flow.height));
}

// The warp's inputs: frames a and b, motion and mask, previous motion of the poses, of the same precision.
Done check_warp_inputs(const TensorView& a, const TensorView& b, const MotionView& motion,
                       const PoseView& poses, const Features& enabled) {
  if (auto ok = check_tensor(a, 3, enabled, "warp: frame a"); !ok) return ok;
  if (auto ok = check_tensor(b, 3, enabled, "warp: frame b"); !ok) return ok;
  if (auto ok = check_tensor(motion.flow, 4, enabled, "warp: motion"); !ok) return ok;
  if (auto ok = check_tensor(motion.mask, 1, enabled, "warp: mask"); !ok) return ok;
  if (auto ok = check_same_size(a.width, a.height, b.width, b.height, "warp: frames a and b"); !ok) return ok;
  if (auto ok = check_same_size(motion.flow.width, motion.flow.height, motion.mask.width, motion.mask.height,
                                "warp: motion and mask");
      !ok) {
    return ok;
  }
  for (const Precision p : {b.precision, motion.flow.precision, motion.mask.precision}) {
    if (p != a.precision) return refuse(RefusalCode::InputMismatch, "warp: tensors of different precisions");
  }
  if (poses.previous != nullptr) {
    const TensorView& p = *poses.previous;
    if (auto ok = check_tensor(p, 4, enabled, "warp: previous motion"); !ok) return ok;
    if (p.width != motion.flow.width || p.height != motion.flow.height || p.precision != a.precision) {
      return refuse(RefusalCode::InputMismatch, "warp: previous motion of other dimensions or precision");
    }
  }
  return check_window(motion.area, motion.flow);
}

// Global motion (spec/warp_pan.h): estimated by pan_global.comp into a buffer of the recording, read back by
// the warp; off (on false), the instant is bound in its place (never read).
std::expected<BufferView, Refusal> pan_buffer(PipelineCache& pipelines, Recorder& recorder,
                                              const TensorView& a, const TensorView& b,
                                              const BufferView& time, bool on) {
  if (!on) return time;
  auto scratch = recorder.scratch(4 * sizeof(float));
  if (!scratch) return std::unexpected(scratch.error());
  const BufferView pan = *scratch;
  if (a.width < 16 || a.height < 16) {
    if (auto ok = recorder.fill(pan, 0); !ok) return std::unexpected(ok.error());
    return pan;
  }
  const detail::PanPush pan_push{a.width, a.height};
  const std::array pan_buffers{a.buffer, b.buffer, pan};
  if (auto ok = detail::run(pipelines, recorder, "pan_global", a.precision, {}, pan_buffers, {},
                            bytes_of(pan_push), {1, 1, 1});
      !ok) {
    return std::unexpected(ok.error());
  }
  return pan;
}

// Whether the rows of an image are halves that start on eight bytes.
bool in_words(const TensorView& image) {
  return image.precision == Precision::F16 && image.width % 4 == 0 && image.buffer.offset % 8 == 0;
}

// Whether a group of the warp reads the points of the motion under it once: they are no more than its pixels.
// The poses go back and forth along the motion, which amplifies the last bit of what they start from: they
// read it as they read the rest.
bool shares_motion(const TensorView& image, const kernels::Window& area, const PoseView& poses) {
  return !poses.keep && area.width <= static_cast<int>(image.width) &&
         area.height <= static_cast<int>(image.height);
}

}  // namespace

Done KernelRunner::rife_constants(Recorder& recorder, const TensorView& input, float t) {
  if (!kernels::is_rife_input_planes(input.planes)) {
    return refuse(RefusalCode::InputMismatch,
                  std::format("RIFE input: {} planes, 11 or 7 expected", input.planes));
  }
  if (auto ok = check_tensor(input, input.planes, context_->caps().enabled, "RIFE input"); !ok) return ok;
  if (input.width % kernels::kRifeAlign != 0 || input.height % kernels::kRifeAlign != 0) {
    return refuse(RefusalCode::InputMismatch, std::format("RIFE input {}x{}: multiples of {} expected",
                                                          input.width, input.height, kernels::kRifeAlign));
  }
  if (!(t >= 0.0F && t <= 1.0F)) {
    return refuse(RefusalCode::FieldOutOfRange, std::format("RIFE instant {} outside [0, 1]", t));
  }
  return rife_constant_planes(recorder, input, t, input.planes);
}

Done KernelRunner::rife_constant_planes(Recorder& recorder, const TensorView& input, float t,
                                        std::uint32_t planes, bool whole) {
  auto time = recorder.parameter(std::bit_cast<std::uint32_t>(t));
  if (!time) return std::unexpected(time.error());
  const detail::RifeConstantsPush push{input.width, input.height, planes};
  const std::array buffers{input.buffer, *time};
  const std::array constants{detail::by_fours(input) ? 1U : 0U};
  return detail::run(*pipelines_, recorder, "rife_constants", input.precision, constants, buffers, {},
                     bytes_of(push),
                     {whole ? groups_for(input.width, 32) : 1, whole ? groups_for(input.height) : 1, 1});
}

Done KernelRunner::rife_time(Recorder& recorder, const TensorView& input, float t, bool whole) {
  if (!kernels::is_rife_input_planes(input.planes)) {
    return refuse(RefusalCode::InputMismatch,
                  std::format("RIFE instant: {} planes, 11 or 7 expected", input.planes));
  }
  if (auto ok = check_tensor(input, input.planes, context_->caps().enabled, "RIFE instant"); !ok) return ok;
  if (input.width % kernels::kRifeAlign != 0 || input.height % kernels::kRifeAlign != 0) {
    return refuse(RefusalCode::InputMismatch, std::format("RIFE instant {}x{}: multiples of {} expected",
                                                          input.width, input.height, kernels::kRifeAlign));
  }
  if (!(t > 0.0F && t < 1.0F)) {
    return refuse(RefusalCode::FieldOutOfRange, std::format("RIFE instant {} outside ]0, 1[", t));
  }
  // The instant plane alone; a buffer fill would keep t in the recording.
  return rife_constant_planes(recorder, input, t, static_cast<std::uint32_t>(kernels::kRifeV2InputChannels),
                              whole);
}

Done KernelRunner::warp_blend(Recorder& recorder, const TensorView& a, const TensorView& b,
                              const MotionView& motion, float t, const TensorView& dst,
                              const PoseView& poses) {
  if (auto ok = check_tensor(dst, 3, context_->caps().enabled, "warp: output"); !ok) return ok;
  if (auto ok = check_same_size(a.width, a.height, dst.width, dst.height, "warp: output"); !ok) return ok;
  if (dst.precision != a.precision)
    return refuse(RefusalCode::InputMismatch, "warp: tensors of different precisions");
  return warp(recorder, a, b, motion, t, &dst, VK_NULL_HANDLE, poses);
}

Done KernelRunner::warp_blend_ring(Recorder& recorder, const TensorView& a, const TensorView& b,
                                   const MotionView& motion, float t, VkImageView slot,
                                   const PoseView& poses) {
  if (slot == VK_NULL_HANDLE) return refuse(RefusalCode::InputMismatch, "warp: ring slot without a view");
  return warp(recorder, a, b, motion, t, nullptr, slot, poses);
}

Done KernelRunner::warp(Recorder& recorder, const TensorView& a, const TensorView& b,
                        const MotionView& motion, float t, const TensorView* dst, VkImageView slot,
                        const PoseView& poses) {
  if (!(t > 0.0F && t < 1.0F))
    return refuse(RefusalCode::FieldOutOfRange, std::format("instant {} outside ]0, 1[", t));
  if (auto ok = check_warp_inputs(a, b, motion, poses, context_->caps().enabled); !ok) return ok;
  const kernels::Window& area = motion.area;
  const detail::WarpPush push{a.width,
                              a.height,
                              motion.flow.width,
                              motion.flow.height,
                              static_cast<std::uint32_t>(area.x),
                              static_cast<std::uint32_t>(area.y),
                              static_cast<std::uint32_t>(area.width),
                              static_cast<std::uint32_t>(area.height),
                              poses.keep ? 1U : 0U,
                              poses.previous != nullptr ? 1U : 0U,
                              motion.pan_lock && !poses.keep ? 1U : 0U,
                              motion.at_instant && !poses.keep ? 1U : 0U};
  const BufferView previous = poses.previous != nullptr ? poses.previous->buffer : motion.flow.buffer;
  auto time = recorder.parameter(std::bit_cast<std::uint32_t>(t));
  if (!time) return std::unexpected(time.error());
  auto pan_view = pan_buffer(*pipelines_, recorder, a, b, *time, push.pan_lock != 0U);
  if (!pan_view) return std::unexpected(pan_view.error());
  const BufferView pan = *pan_view;
  const bool cubic = motion.warp == kernels::RifeWarp::CatmullRom;
  // Catmull-Rom in halves, where the card computes them at full speed.
  const bool halves =
      cubic && f16_math_ && context_->caps().enabled.shader_float16 && in_words(a) && in_words(b);
  const bool shared = shares_motion(a, area, poses);
  const std::array constants{cubic ? 1U : 0U, halves ? 1U : 0U, shared ? 1U : 0U};
  const Precision variant = halves ? Precision::F32 : a.precision;  // whose name is whole
  const std::array<std::uint32_t, 3> groups{groups_for(a.width, 32), groups_for(a.height, 8), 1};
  if (dst == nullptr) {  // warp_blend_ring.comp: the slot bound after the buffers
    const std::array buffers{a.buffer, b.buffer, motion.flow.buffer, motion.mask.buffer, previous,
                             *time,    pan};
    const std::array images{slot};
    return detail::run(*pipelines_, recorder, halves ? "warp_blend_ring_halves" : "warp_blend_ring", variant,
                       constants, buffers, images, bytes_of(push), groups);
  }
  const std::array buffers{a.buffer, b.buffer, motion.flow.buffer, motion.mask.buffer, dst->buffer, previous,
                           *time,    pan};
  return detail::run(*pipelines_, recorder, halves ? "warp_blend_halves" : "warp_blend", variant, constants,
                     buffers, {}, bytes_of(push), groups);
}

}  // namespace kirari::gpu::vk
