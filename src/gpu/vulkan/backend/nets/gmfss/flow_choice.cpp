#include "gpu/vulkan/backend/nets/gmfss/flow_choice.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "gpu/vulkan/backend/nets/gmfss/flow_weights.h"
#include "gpu/vulkan/backend/nets/gmfss/matching.h"
#include "gpu/vulkan/backend/nets/gmfss/transformer.h"
#include "gpu/vulkan/backend/nets/gmfss/transformer_matrix.h"
#include "gpu/vulkan/backend/tune/agreement.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/spec/rife_fused.h"
#include "lower/ir.h"
#include "onnx/gmflow_attention.h"

namespace kirari::gpu::vk {
namespace {

// The fusion whose tokens are compared: at both scales the windows leave padding in their tiles, and at a
// quarter there are more tiles than the groups that run side by side take at once.
constexpr int kHeight = 256;
constexpr int kWidth = 320;
// The gap allowed. The matrix kernels of the transformer compare queries and keys in 8 bits, which leaves 44
// to 45 dB on an L4 and a T4; a few wrong tokens among the twenty thousand leave less than 40.
constexpr double kAgreementDb = 40.0;
// The tokens that are matched: large enough for each to resemble a few others only, whose places a kernel
// that mixes the scores does not find.
constexpr float kMatched = 4.0F;

// Halves without a pattern in [−largest, largest], the same each time.
std::vector<std::uint16_t> drawn(std::size_t count, float largest) {
  std::vector<float> values(count);
  std::uint32_t state = 1;
  for (float& v : values) {
    state = state * 1664525U + 1013904223U;
    v = largest * (static_cast<float>(state >> 8U) / static_cast<float>(1U << 23U) - 1.0F);
  }
  return gmflow::halves_of(values);
}

std::expected<Buffer, Refusal> filled(VkContext& context, MemoryAllocator& memory,
                                      const std::vector<std::uint16_t>& halves) {
  auto buffer = Buffer::create(context, memory, halves.size() * 2, MemoryUse::Device);
  if (!buffer) return buffer;
  if (auto ok = upload(context, memory, *buffer, 0, std::as_bytes(std::span(halves))); !ok)
    return std::unexpected(ok.error());
  return buffer;
}

// A work buffer cut in zones of these sizes.
template <std::size_t N>
struct Work {
  Buffer buffer;
  std::array<BufferView, N> zones;
};
template <std::size_t N>
std::expected<Work<N>, Refusal> work_of(VkContext& context, MemoryAllocator& memory,
                                        const std::array<VkDeviceSize, N>& sizes) {
  VkDeviceSize bytes = 0;
  for (const VkDeviceSize size : sizes) bytes += kernels::fused_align(size);
  auto buffer = Buffer::create(context, memory, bytes, MemoryUse::Device);
  if (!buffer) return std::unexpected(std::move(buffer.error()));
  std::array<BufferView, N> zones;
  VkDeviceSize at = 0;
  for (std::size_t i = 0; i < N; ++i) {
    zones[i] = {.buffer = buffer->handle(), .offset = at, .size = sizes[i]};
    at += kernels::fused_align(sizes[i]);
  }
  return Work<N>{.buffer = std::move(*buffer), .zones = zones};
}

// What a recording leaves in a zone, where the host reads it.
template <class Write>
std::expected<Buffer, Refusal> left_in(VkContext& context, MemoryAllocator& memory, const BufferView& zone,
                                       const Write& write) {
  auto result = Buffer::create(context, memory, zone.size, MemoryUse::Readback);
  if (!result) return result;
  auto recorder = Recorder::begin(context, memory);
  if (!recorder) return std::unexpected(std::move(recorder.error()));
  Done done = write(*recorder);
  if (done)
    done = recorder->commands([&](VkCommandBuffer cb) {
      const VkBufferCopy range{.srcOffset = zone.offset, .dstOffset = 0, .size = zone.size};
      context.fn().vkCmdCopyBuffer(cb, zone.buffer, result->handle(), 1, &range);
    });
  if (!done) return std::unexpected(std::move(done.error()));
  auto recording = recorder->finish();
  if (!recording) return std::unexpected(std::move(recording.error()));
  if (auto ok = context.submit(**recording); !ok) return std::unexpected(ok.error());
  if (auto ok = context.wait_on_host((*recording)->last_run()); !ok) return std::unexpected(ok.error());
  return result;
}

// The tokens that the blocks of a scale leave, from features without a pattern.
std::expected<Buffer, Refusal> tokens_left(VkContext& context, MemoryAllocator& memory,
                                           PipelineCache& pipelines, const GmflowTransformer& transformer,
                                           const GmflowScales& scales, std::size_t s) {
  const GmflowScale& scale = scales[s];
  const auto count = static_cast<std::size_t>(scale.images) * static_cast<std::size_t>(scale.plane());
  auto features = filled(context, memory, drawn(count * onnx::kGmflowModel, 1.0F));
  if (!features) return features;
  auto positions =
      filled(context, memory, gmflow::positions(scale.height / scale.splits, scale.width / scale.splits));
  if (!positions) return positions;
  const GmflowTransformer::Room room = transformer.room(s);
  const auto work = work_of(context, memory, std::array{room.tokens, room.tokens, room.tokens, room.keys});
  if (!work) return std::unexpected(work.error());
  const auto& [tokens, turned, message, keys] = work->zones;
  const BufferView left{
      .buffer = tokens.buffer, .offset = tokens.offset, .size = count * gmflow::kTokenBytes};
  return left_in(context, memory, left, [&](Recorder& recorder) -> Done {
    if (auto ok = record_entry(recorder, pipelines, scale, transformer.entry(s), features->view(),
                               positions->view(), tokens);
        !ok)
      return ok;
    return transformer.record(recorder, pipelines, s,
                              {.tokens = tokens, .turned = turned, .message = message, .keys = keys}, 0,
                              onnx::kGmflowBlocks);
  });
}

// The flow found between tokens without a pattern, averaged.
std::expected<Buffer, Refusal> flow_left(VkContext& context, MemoryAllocator& memory,
                                         PipelineCache& pipelines, const GmflowMatching& matching,
                                         const GmflowScale& scale) {
  const std::size_t count = 2 * static_cast<std::size_t>(scale.plane());
  auto tokens = filled(context, memory, drawn(count * onnx::kGmflowModel, kMatched));
  if (!tokens) return tokens;
  const VkDeviceSize flow = count * 2 * sizeof(float);
  const auto work = work_of(context, memory, std::array{flow, flow});
  if (!work) return std::unexpected(work.error());
  return left_in(context, memory, work->zones[1], [&](Recorder& recorder) {
    return matching.record(recorder, pipelines, tokens->view(), work->zones[0], work->zones[1]);
  });
}

// The flow corrected by the tokens near each one, which have no pattern either.
std::expected<Buffer, Refusal> near_left(VkContext& context, MemoryAllocator& memory,
                                         PipelineCache& pipelines, const GmflowNearMatching& matching,
                                         const GmflowNet& net, const GmflowScale& scale) {
  const auto plane = static_cast<std::size_t>(scale.plane());
  auto tokens = filled(context, memory, drawn(4 * plane * onnx::kGmflowModel, kMatched));
  if (!tokens) return tokens;
  auto flow = filled(context, memory, std::vector<std::uint16_t>(2 * plane * 2 * 2, 0));
  if (!flow) return flow;
  auto weights = filled(context, memory, gmflow::local_weights(net.propagation));
  if (!weights) return weights;
  const auto work =
      work_of(context, memory, std::array{static_cast<VkDeviceSize>(2 * plane * 2 * sizeof(float))});
  if (!work) return std::unexpected(work.error());
  return left_in(context, memory, work->zones[0], [&](Recorder& recorder) {
    return matching.record(recorder, pipelines, tokens->view(), flow->view(), work->zones[0],
                           weights->view());
  });
}

double gap_db(const Buffer& result, const Buffer& reference, lower::DataType type) {
  const auto bytes = [type](const Buffer& buffer) {
    return net::OutputBytes{.bytes = {buffer.mapped(), buffer.size()}, .type = type};
  };
  const net::Gap gap = net::output_gap(bytes(result), bytes(reference));
  if (!gap.out_finite || !gap.reference_finite) return -std::numeric_limits<double>::infinity();
  return 10.0 * std::log10(gap.energy / std::max(gap.squared, std::numeric_limits<double>::min()));
}

}  // namespace

std::expected<Agreement, Refusal> matrix_units_agree(VkContext& context, MemoryAllocator& memory,
                                                     PipelineCache& pipelines, const DeviceProfile& profile,
                                                     const GmflowNet& net) {
  const auto scales = gmflow_scales(net, kHeight, kWidth);
  if (!scales) return std::unexpected(scales.error());
  const auto matrices = matrix_transformer(context, memory, profile, net, *scales);
  if (!matrices) return std::unexpected(matrices.error());
  const auto others = portable_transformer(context, memory, net, *scales);
  if (!others) return std::unexpected(others.error());
  Agreement agreement{};
  for (std::size_t s = 0; s < agreement.tokens.size(); ++s) {
    const auto result = tokens_left(context, memory, pipelines, **matrices, *scales, s);
    if (!result) return std::unexpected(result.error());
    const auto reference = tokens_left(context, memory, pipelines, **others, *scales, s);
    if (!reference) return std::unexpected(reference.error());
    agreement.tokens[s] = gap_db(*result, *reference, lower::DataType::F16);
  }
  const auto flow = [&](const DeviceProfile* card) -> std::expected<Buffer, Refusal> {
    const auto matching = GmflowMatching::create(context, memory, net.propagation, (*scales)[kEighth], card);
    if (!matching) return std::unexpected(matching.error());
    return flow_left(context, memory, pipelines, *matching, (*scales)[kEighth]);
  };
  const auto result = flow(&profile);
  if (!result) return std::unexpected(result.error());
  const auto reference = flow(nullptr);
  if (!reference) return std::unexpected(reference.error());
  agreement.flow = gap_db(*result, *reference, lower::DataType::F32);
  const auto near = [&](const DeviceProfile* card) {
    const GmflowScale& scale = (*scales)[kQuarter];
    return near_left(context, memory, pipelines, GmflowNearMatching(context, scale, card), net, scale);
  };
  const auto corrected = near(&profile);
  if (!corrected) return std::unexpected(corrected.error());
  const auto expected = near(nullptr);
  if (!expected) return std::unexpected(expected.error());
  agreement.near = gap_db(*corrected, *expected, lower::DataType::F32);
  return agreement;
}

std::expected<ChosenFlow, Refusal> choose_flow(VkContext& context, MemoryAllocator& memory,
                                               PipelineCache& pipelines, const DeviceProfile& profile,
                                               const GmflowNet& net, int height, int width,
                                               GmfssFlow::ByPixel by_pixel) {
  std::string why = "this card and this driver do not have them";
  if (profile.matrix_lanes || profile.matrix_columns != MatrixColumns::None) {
    // Those in 8 bits first: refused, they leave the place to those of float16.
    std::vector<DeviceProfile> tries{profile};
    if (profile.matrix_bytes) tries.emplace_back(profile).matrix_bytes = false;
    for (const DeviceProfile& tried : tries) {
      const auto agreement = matrix_units_agree(context, memory, pipelines, tried, net);
      const double least =
          agreement ? std::min({std::ranges::min(agreement->tokens), agreement->flow, agreement->near}) : 0.0;
      if (!agreement) {
        why = agreement.error().detail;
      } else if (least < kAgreementDb) {
        why = std::format("{:.1f} dB from the kernels of every card, {:.0f} expected", least, kAgreementDb);
      } else {
        auto flow = GmfssFlow::create(context, memory, net, height, width, by_pixel, &tried);
        if (flow)
          return ChosenFlow{.flow = std::move(*flow),
                            .kernels = std::format("on matrix units{} ({:.1f} dB from the others)",
                                                   tried.matrix_bytes ? ", keys in 8 bits" : "", least)};
        why = flow.error().detail;
      }
    }
  }
  auto flow = GmfssFlow::create(context, memory, net, height, width, by_pixel, nullptr);
  if (!flow) return std::unexpected(std::move(flow.error()));
  return ChosenFlow{.flow = std::move(*flow), .kernels = std::format("without matrix units ({})", why)};
}

}  // namespace kirari::gpu::vk
