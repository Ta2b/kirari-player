// Extensions of the vertical slice (gpu/kernel_ops.h) on RGB tensors already ingested: RIFE's input from two
// images, then the two measurements read back by the host (pair measurements, largest displacement), queued
// without waiting then waited for alone, like the CUDA backend.
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <format>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "core/moving_area.h"
#include "gpu/vulkan/backend/io/kernel_ops.h"
#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "kernels/spec/detect.h"
#include "kernels/spec/rife.h"
#include "kernels/spec/warp.h"

namespace kirari::gpu::vk {
namespace {

using detail::add_view;
using detail::tensor_view;

// The border of the filled image is the black of the ingested RGB, 0. The 8-bit luma steps between black and
// white come from the source's range (kernels::pair_levels), kept at ingestion.
constexpr float kStudioBlack = 0.0F;

std::unexpected<Refusal> refuse_slice(RefusalCode code, std::string text) {
  return std::unexpected(Refusal{.code = code, .detail = std::move(text)});
}

// The difference of each block as rgb_pair_diff.comp takes it for the worst case (mean × step × 256), then
// the moving area at the threshold of held drawings.
core::MovingArea moving_of(std::span<const float> sums, std::uint32_t width, std::uint32_t height,
                           float levels) {
  constexpr auto kBlock = static_cast<std::uint32_t>(kernels::kHeldBlock);
  const std::uint32_t bx = (width + kBlock - 1) / kBlock;
  if (bx == 0) return {};
  std::vector<std::uint32_t> deviation(sums.size());
  for (std::size_t i = 0; i < sums.size(); ++i) {
    const auto x = static_cast<std::uint32_t>(i % bx) * kBlock;
    const auto y = static_cast<std::uint32_t>(i / bx) * kBlock;
    const float pixels =
        static_cast<float>((std::min(x + kBlock, width) - x) * (std::min(y + kBlock, height) - y));
    // Clamped before the conversion: a NaN, a negative or an overflow has no integer.
    const float value = sums[i] / pixels * levels * 256.0F;
    deviation[i] = value > 0.0F ? static_cast<std::uint32_t>(std::min(value, 4.0e9F)) : 0U;
  }
  return core::moving_area(deviation, bx, core::moving_limit(kernels::kHeldThreshold));
}

}  // namespace

// --- Readbacks ---

std::expected<Buffer*, Refusal> VulkanKernelOps::readback(std::optional<Buffer>& buffer, VkDeviceSize bytes,
                                                          std::uint64_t busy_until) {
  if (buffer && buffer->size() >= bytes) return &*buffer;
  if (buffer && busy_until != 0) {  // a queued measurement may still be writing it
    if (auto ok = context_.wait_on_host(queue_.at(busy_until)); !ok) return std::unexpected(ok.error());
  }
  buffer.reset();
  auto made = Buffer::create(context_, memory_, bytes, MemoryUse::Readback);
  if (!made) return std::unexpected(made.error());
  return &buffer.emplace(std::move(*made));
}

// --- RIFE input ---

namespace {

// The views of rife_input and rife_pair, checked: a, b and the input.
struct RifeViews {
  TensorView a;
  TensorView b;
  TensorView input;
};

std::expected<RifeViews, Refusal> rife_views(const Tensor& a, const Tensor& b, float t, const Tensor& input,
                                             std::string_view op) {
  if (!(t > 0.0F && t < 1.0F)) {
    return refuse_slice(RefusalCode::FieldOutOfRange, std::format("{}: instant {} outside ]0, 1[", op, t));
  }
  auto va = tensor_view(a, 3, std::format("{}: frame a", op));
  if (!va) return std::unexpected(va.error());
  auto vb = tensor_view(b, 3, std::format("{}: frame b", op));
  if (!vb) return std::unexpected(vb.error());
  auto vi = tensor_view(input, 0, std::format("{}: input", op));
  if (!vi) return std::unexpected(vi.error());
  if (!kernels::is_rife_input_planes(vi->planes)) {
    return refuse_slice(RefusalCode::ShapeInvalid,
                        std::format("{}: {} planes, 11 (v1) or 7 (v2) expected", op, vi->planes));
  }
  if (va->width != vb->width || va->height != vb->height) {
    return refuse_slice(RefusalCode::ShapeInvalid,
                        std::format("{}: two RGB frames of the same size expected", op));
  }
  if (!kernels::rife_fits(static_cast<int>(va->width), static_cast<int>(va->height),
                          static_cast<int>(vi->width), static_cast<int>(vi->height))) {
    return refuse_slice(RefusalCode::ShapeInvalid,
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
    return refuse_slice(RefusalCode::FieldOutOfRange, std::format("rife_time: instant {} outside ]0, 1[", t));
  }
  auto vi = tensor_view(input, 0, "rife_time: input");
  if (!vi) return std::unexpected(vi.error());
  if (!kernels::is_rife_input_planes(vi->planes)) {
    return refuse_slice(RefusalCode::ShapeInvalid,
                        std::format("rife_time: {} planes, 11 (v1) or 7 (v2) expected", vi->planes));
  }
  OpKey key;
  key.add(OpCode::RifeTime);
  add_view(key, *vi);
  const std::array time{std::bit_cast<std::uint32_t>(t)};
  auto rec = recording_with(key, time, [&](Recorder& r) { return runner_.rife_time(r, *vi, t); });
  if (!rec) return std::unexpected(rec.error());
  return submit("RIFE input", **rec);
}

// --- Pair scores ---

std::expected<PairScores, Refusal> VulkanKernelOps::scores_now(const Tensor& a, const Tensor& b) {
  // Its own slot, outside the ring of tickets: an immediate measurement makes no measurement in flight stale
  // (DistilDRBA's two tickets after a skipped frame, then SPAN's tile check).
  PairRead& slot = pair_reads_[kPendingReadbacks];
  if (auto ok = pair_launch(slot, a, b); !ok) return std::unexpected(std::move(ok.error()));
  return pair_read(slot);
}

std::expected<std::uint64_t, Refusal> VulkanKernelOps::scores_start(const Tensor& a, const Tensor& b) {
  const std::uint64_t ticket = pair_tickets_ + 1;
  PairRead& slot = pair_reads_[ticket % kPendingReadbacks];
  if (auto ok = pair_launch(slot, a, b); !ok) return std::unexpected(std::move(ok.error()));
  pair_tickets_ = ticket;
  slot.ticket = ticket;
  return ticket;
}

std::expected<PairScores, Refusal> VulkanKernelOps::scores_take(std::uint64_t ticket) {
  PairRead& slot = pair_reads_[ticket % kPendingReadbacks];
  if (ticket == 0 || slot.ticket != ticket || !slot.sums || !slot.worst) {
    return refuse_slice(RefusalCode::SequenceOrder, std::format("scores_take: ticket {} stale", ticket));
  }
  auto scores = pair_read(slot);
  if (scores) slot.ticket = 0;
  return scores;
}

std::expected<void, Refusal> VulkanKernelOps::pair_launch(PairRead& slot, const Tensor& a, const Tensor& b) {
  auto va = tensor_view(a, 3, "scores_start: frame a");
  if (!va) return std::unexpected(va.error());
  auto vb = tensor_view(b, 3, "scores_start: frame b");
  if (!vb) return std::unexpected(vb.error());
  if (va->width != vb->width || va->height != vb->height) {
    return refuse_slice(RefusalCode::ShapeInvalid, "scores_start: two RGB frames of the same size expected");
  }
  const std::uint32_t blocks = KernelRunner::block_count(va->width, va->height);
  auto sums_buffer = readback(slot.sums, VkDeviceSize{blocks} * sizeof(float), slot.value);
  if (!sums_buffer) return std::unexpected(sums_buffer.error());
  auto worst_buffer = readback(slot.worst, sizeof(std::uint32_t), slot.value);
  if (!worst_buffer) return std::unexpected(worst_buffer.error());
  const BufferView sums = (*sums_buffer)->view();
  const BufferView worst = (*worst_buffer)->view();
  OpKey key;
  key.add(OpCode::ScoresStart);
  for (const TensorView* v : {&*va, &*vb}) add_view(key, *v);
  key.add(detail::handle_bits(sums.buffer)).add(detail::handle_bits(worst.buffer));
  const float levels = pair_levels_;  // the range of the last ingested source, written into the recording
  const kernels::Coefficients k = pair_k_;  // its matrix, likewise
  key.add(std::bit_cast<std::uint32_t>(levels));
  key.add(std::bit_cast<std::uint32_t>(k.kr)).add(std::bit_cast<std::uint32_t>(k.kb));
  auto rec =
      recording(key, [&](Recorder& r) { return runner_.rgb_pair_diff(r, *va, *vb, sums, worst, levels, k); });
  if (!rec) return std::unexpected(rec.error());
  if (auto ok = submit("pair measurements", **rec); !ok) return std::unexpected(ok.error());
  // The batch leaves at once: the measurement runs while the host prepares what follows, instead of waiting
  // for scores_take's wait to be submitted.
  if (auto ok = queue_.flush(); !ok) return std::unexpected(ok.error());
  slot.value = queue_.ticket();
  slot.blocks = blocks;
  slot.levels = levels;
  slot.width = va->width;
  slot.height = va->height;
  slot.area = static_cast<double>(va->width) * static_cast<double>(va->height);
  return {};
}

std::expected<PairScores, Refusal> VulkanKernelOps::pair_read(const PairRead& slot) {
  if (!slot.sums || !slot.worst)
    return refuse_slice(RefusalCode::SequenceOrder, "pair_read: measurement never started");
  // Intended host wait: the decision to run RIFE depends on this pair (kernels/spec/detect.h). It only covers
  // the measurement, not what the queue has received since.
  if (!slot.sums || !slot.worst)
    return refuse_slice(RefusalCode::SequenceOrder, "scores_take: pair measurement without buffers");
  if (auto ok = context_.wait_on_host(queue_.at(slot.value), std::chrono::seconds(10), kQueryBeforeWait); !ok)
    return std::unexpected(ok.error());
  std::vector<float> partials(slot.blocks);
  std::memcpy(partials.data(), slot.sums->mapped(), partials.size() * sizeof(float));
  double total = 0.0;
  for (const float s : partials) total += s;
  std::uint32_t worst_block = 0;
  std::memcpy(&worst_block, slot.worst->mapped(), sizeof(worst_block));
  // Σ |ΔY| × (8-bit step / 255) over the source's area (kernels::pair_scene_score).
  const double scene = kernels::pair_scene_score(total, slot.levels, slot.area);
  return PairScores{.scene_score = scene,
                    .worst_block = worst_block,
                    .identical = total == 0.0,
                    .moving = moving_of(partials, slot.width, slot.height, slot.levels)};
}

// --- Maximum motion ---

std::expected<float, Refusal> VulkanKernelOps::flow_max_now(const Motion& motion) {
  return flow_max_start(motion).and_then([&](std::uint64_t ticket) { return flow_max_take(ticket); });
}

std::expected<std::uint64_t, Refusal> VulkanKernelOps::flow_max_start(const Motion& motion) {
  auto flow = tensor_view(motion.flow, 4, "flow_max_start: flow");
  if (!flow) return std::unexpected(flow.error());
  const std::uint64_t ticket = flow_tickets_ + 1;
  FlowRead& slot = flow_reads_[ticket % flow_reads_.size()];
  auto result_buffer = readback(slot.result, kernels::kFlowBins * sizeof(std::uint32_t), slot.value);
  if (!result_buffer) return std::unexpected(result_buffer.error());
  const BufferView result = (*result_buffer)->view();
  const MotionView mv{.flow = *flow, .mask = *flow, .area = motion.area};
  OpKey key;
  key.add(OpCode::FlowMaxStart);
  add_view(key, *flow);
  key.add(static_cast<std::uint64_t>(motion.area.x)).add(static_cast<std::uint64_t>(motion.area.y));
  key.add(static_cast<std::uint64_t>(motion.area.width)).add(static_cast<std::uint64_t>(motion.area.height));
  key.add(detail::handle_bits(result.buffer));
  auto rec = recording(key, [&](Recorder& r) { return runner_.flow_max(r, mv, result); });
  if (!rec) return std::unexpected(rec.error());
  if (auto ok = submit("largest motion of the pair", **rec); !ok) return std::unexpected(ok.error());
  if (auto ok = queue_.flush(); !ok) return std::unexpected(ok.error());  // like scores_start
  flow_tickets_ = ticket;
  slot.ticket = ticket;
  slot.value = queue_.ticket();
  slot.points =
      static_cast<std::uint64_t>(motion.area.width) * static_cast<std::uint64_t>(motion.area.height);
  return ticket;
}

std::expected<float, Refusal> VulkanKernelOps::flow_max_take(std::uint64_t ticket) {
  FlowRead& slot = flow_reads_[ticket % flow_reads_.size()];
  if (ticket == 0 || slot.ticket != ticket || !slot.result) {
    return refuse_slice(RefusalCode::SequenceOrder, std::format("flow_max_take: ticket {} stale", ticket));
  }
  // Intended host wait: running RIFE again at the other instants depends on this maximum.
  if (auto ok = context_.wait_on_host(queue_.at(slot.value), std::chrono::seconds(10), kQueryBeforeWait); !ok)
    return std::unexpected(ok.error());
  slot.ticket = 0;
  std::array<std::uint32_t, kernels::kFlowBins> bins{};
  std::memcpy(bins.data(), slot.result->mapped(), sizeof(bins));
  return kernels::flow_percentile(bins.data(), slot.points);
}

}  // namespace kirari::gpu::vk
