// The input of RIFE and of DistilDRBA from two frames already ingested (gpu/kernel_ops.h): written whole
// (rife_input, rife_pair), or its images left where they are (rife_frames), for the fused engines, which
// encode each frame once: DistilDRBA's reads it there, RIFE's asks for it in the planes, the new one alone.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <expected>
#include <format>
#include <string>
#include <string_view>
#include <utility>

#include "gpu/vulkan/backend/io/kernel_ops.h"
#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "gpu/vulkan/backend/io/placed_input.h"
#include "kernels/spec/rife.h"

namespace kirari::gpu::vk {
namespace {

using detail::add_view;
using detail::tensor_view;

// The border of the filled image is the black of the ingested RGB, 0.
constexpr float kStudioBlack = 0.0F;

std::unexpected<Refusal> refuse_input(RefusalCode code, std::string text) {
  return std::unexpected(Refusal{.code = code, .detail = std::move(text)});
}

// The views of rife_input and rife_pair, checked: a, b and the input.
struct RifeViews {
  TensorView a;
  TensorView b;
  TensorView input;
};

std::expected<RifeViews, Refusal> rife_views(const Tensor& a, const Tensor& b, float t, const Tensor& input,
                                             std::string_view op) {
  if (!(t > 0.0F && t < 1.0F)) {
    return refuse_input(RefusalCode::FieldOutOfRange, std::format("{}: instant {} outside ]0, 1[", op, t));
  }
  auto va = tensor_view(a, 3, std::format("{}: frame a", op));
  if (!va) return std::unexpected(va.error());
  auto vb = tensor_view(b, 3, std::format("{}: frame b", op));
  if (!vb) return std::unexpected(vb.error());
  auto vi = tensor_view(input, 0, std::format("{}: input", op));
  if (!vi) return std::unexpected(vi.error());
  if (!kernels::is_rife_input_planes(vi->planes)) {
    return refuse_input(RefusalCode::ShapeInvalid,
                        std::format("{}: {} planes, 11 (v1) or 7 (v2) expected", op, vi->planes));
  }
  if (va->width != vb->width || va->height != vb->height) {
    return refuse_input(RefusalCode::ShapeInvalid,
                        std::format("{}: two RGB frames of the same size expected", op));
  }
  if (!kernels::rife_fits(static_cast<int>(va->width), static_cast<int>(va->height),
                          static_cast<int>(vi->width), static_cast<int>(vi->height))) {
    return refuse_input(RefusalCode::ShapeInvalid,
                        std::format("{}: 1×{}×H×W tensor expected, multiples of {} at least {}x{}", op,
                                    vi->planes, kernels::kRifeAlign, va->width, va->height));
  }
  return RifeViews{.a = *va, .b = *vb, .input = *vi};
}

}  // namespace

std::expected<void, Refusal> VulkanKernelOps::rife_input(const Tensor& a, const Tensor& b, float t,
                                                         const Tensor& input) {
  auto v = rife_views(a, b, t, input, "rife_input");
  if (!v) return std::unexpected(v.error());
  forget_placed(input);
  OpKey key;
  key.add(OpCode::RifeInput);
  for (const TensorView* view : {&v->a, &v->b, &v->input}) add_view(key, *view);
  const std::array time{std::bit_cast<std::uint32_t>(t)};
  auto rec = recording_with(key, time, [&](Recorder& r) -> Done {
    if (auto ok = runner_.rife_frames(r, v->a, v->b, v->input, kStudioBlack, v->input.planes); !ok) return ok;
    return runner_.rife_constants(r, v->input, t);
  });
  if (!rec) return std::unexpected(rec.error());
  return submit("RIFE input", **rec);
}

std::expected<void, Refusal> VulkanKernelOps::rife_pair(const Tensor& a, const Tensor& b, float t,
                                                        const Tensor& input) {
  auto v = rife_views(a, b, t, input, "rife_pair");
  if (!v) return std::unexpected(v.error());
  forget_placed(input);
  OpKey key;
  key.add(OpCode::RifePair);
  for (const TensorView* view : {&v->a, &v->b, &v->input}) add_view(key, *view);
  const std::array time{std::bit_cast<std::uint32_t>(t)};
  // The images, then the plane of the instant; the mesh written by rife_input stays.
  auto rec = recording_with(key, time, [&](Recorder& r) -> Done {
    if (auto ok = runner_.rife_frames(r, v->a, v->b, v->input, kStudioBlack, v->input.planes); !ok) return ok;
    return runner_.rife_time(r, v->input, t);
  });
  if (!rec) return std::unexpected(rec.error());
  return submit("RIFE input", **rec);
}

std::expected<void, Refusal> VulkanKernelOps::rife_time(const Tensor& input, float t) {
  if (!(t > 0.0F && t < 1.0F)) {
    return refuse_input(RefusalCode::FieldOutOfRange, std::format("rife_time: instant {} outside ]0, 1[", t));
  }
  auto vi = tensor_view(input, 0, "rife_time: input");
  if (!vi) return std::unexpected(vi.error());
  if (!kernels::is_rife_input_planes(vi->planes)) {
    return refuse_input(RefusalCode::ShapeInvalid,
                        std::format("rife_time: {} planes, 11 (v1) or 7 (v2) expected", vi->planes));
  }
  // Of an input whose images stay where they are, the engines read the first instant.
  PlacedInput* kept = find_placed(input);
  const bool whole = kept == nullptr || kept->whole;
  if (kept != nullptr) kept->t = t;
  OpKey key;
  key.add(OpCode::RifeTime).add(whole ? 1 : 0);
  add_view(key, *vi);
  const std::array time{std::bit_cast<std::uint32_t>(t)};
  auto rec = recording_with(key, time, [&](Recorder& r) { return runner_.rife_time(r, *vi, t, whole); });
  if (!rec) return std::unexpected(rec.error());
  return submit("RIFE input", **rec);
}

// --- Images left where they are ---

PlacedInput* VulkanKernelOps::find_placed(const Tensor& input) {
  if (placed_gone_.advance()) {
    std::erase_if(placed_, [&](const PlacedInput& known) {
      return placed_gone_.gone(known.input.buffer.buffer) ||
             placed_gone_.gone(known.frames[0].buffer.buffer) ||
             placed_gone_.gone(known.frames[1].buffer.buffer);
    });
  }
  const auto found = std::ranges::find_if(placed_, [&](const PlacedInput& known) {
    return known.input.buffer.buffer == detail::to_buffer(input.handle) &&
           known.input.buffer.offset == input.offset;
  });
  return found == placed_.end() ? nullptr : &*found;
}

void VulkanKernelOps::forget_placed(const Tensor& input) {
  if (const PlacedInput* known = find_placed(input))
    placed_.erase(placed_.begin() + (known - placed_.data()));
}

const PlacedInput* VulkanKernelOps::placed(const Tensor& input) {
  const PlacedInput* known = find_placed(input);
  return known == nullptr || known->whole ? nullptr : known;
}

std::expected<void, Refusal> VulkanKernelOps::rife_frames(const Tensor& a, const Tensor& b, float t,
                                                          const Tensor& input) {
  auto v = rife_views(a, b, t, input, "rife_frames");
  if (!v) return std::unexpected(v.error());
  const kernels::RifeGeometry g =
      kernels::rife_window(static_cast<int>(v->a.width), static_cast<int>(v->a.height),
                           static_cast<int>(v->input.width), static_cast<int>(v->input.height));
  constexpr std::uint32_t kColumns = PlacedInput::kColumns;
  for (const TensorView* view : {&v->a, &v->b, &v->input})
    if (view->precision != Precision::F16 || view->buffer.offset % (2 * VkDeviceSize{kColumns}) != 0)
      return refuse_input(RefusalCode::FormatUnsupported, "rife_frames: aligned FP16 tensors expected");
  if (v->a.width % kColumns != 0 || g.left % static_cast<int>(kColumns) != 0)
    return refuse_input(RefusalCode::FormatUnsupported,
                        std::format("rife_frames: {} columns from the {}th", v->a.width, g.left));
  forget_placed(input);
  if (placed_.size() >= kMaxPlaced) placed_.erase(placed_.begin());
  placed_.push_back({.frames = {v->a, v->b},
                     .input = v->input,
                     .window = {.x = g.left, .y = g.top, .width = g.width, .height = g.height}});
  return rife_time(input, t);
}

std::expected<void, Refusal> VulkanKernelOps::write_image(const Tensor& input, unsigned image) {
  PlacedInput* known = find_placed(input);
  if (known == nullptr || known->written[image]) return {};
  const TensorView& frame = known->frames[image];
  TensorView planes = known->input;
  planes.planes = 3;
  planes.buffer.size = tensor_bytes(planes.width, planes.height, 3, planes.precision);
  planes.buffer.offset += image * planes.buffer.size;
  OpKey key;
  key.add(OpCode::RifeImage);
  for (const TensorView& view : {frame, planes}) add_view(key, view);
  auto rec = recording(key, [&](Recorder& r) { return runner_.rife_frame(r, frame, planes, kStudioBlack); });
  if (!rec) return std::unexpected(rec.error());
  if (auto ok = submit("RIFE input", **rec); !ok) return ok;
  known->written[image] = true;
  return {};
}

std::expected<void, Refusal> VulkanKernelOps::write_whole(const Tensor& input) {
  if (placed(input) == nullptr) return {};
  for (unsigned image = 0; image < 2; ++image)
    if (auto ok = write_image(input, image); !ok) return ok;
  PlacedInput& known = *find_placed(input);
  OpKey key;
  key.add(OpCode::RifeImage);
  add_view(key, known.input);
  const std::array time{std::bit_cast<std::uint32_t>(known.t)};
  auto rec =
      recording_with(key, time, [&](Recorder& r) { return runner_.rife_constants(r, known.input, known.t); });
  if (!rec) return std::unexpected(rec.error());
  if (auto ok = submit("RIFE input", **rec); !ok) return ok;
  known.whole = true;
  return {};
}

}  // namespace kirari::gpu::vk
