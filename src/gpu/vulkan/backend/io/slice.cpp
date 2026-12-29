// Extensions of the vertical slice (gpu/kernel_ops.h) on RGB tensors already ingested: the two measurements
// read back by the host (pair measurements, largest displacement), queued without waiting then waited for
// alone, like the CUDA backend.
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <format>
#include <string>
#include <utility>
#include <vector>

#include "gpu/vulkan/backend/io/kernel_ops.h"
#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "kernels/spec/detect.h"
#include "kernels/spec/rife.h"
#include "kernels/spec/warp.h"

namespace kirari::gpu::vk {
namespace {

using detail::add_view;
using detail::tensor_view;

std::unexpected<Refusal> refuse_slice(RefusalCode code, std::string text) {
  return std::unexpected(Refusal{.code = code, .detail = std::move(text)});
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
  return PairScores{.scene_score = scene, .worst_block = worst_block, .identical = total == 0.0};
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
