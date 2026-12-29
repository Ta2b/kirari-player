#include "gpu/vulkan/backend/nets/drba/held.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <vector>

#include "gpu/vulkan/backend/net/conv_held_stride.h"
#include "gpu/vulkan/backend/nets/launch.h"
#include "gpu/vulkan/backend/nets/rife/held.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/spec/drba_fused.h"

namespace kirari::gpu::vk {
namespace {

using net::detail::HeldStrideShape;

constexpr std::uint32_t u32(int v) {
  return static_cast<std::uint32_t>(v);
}

// The channels of X_2 that a part takes, in the order in which the kernel makes them: `count` from `from` on.
struct Run {
  int from = 0;
  int count = 0;
};
constexpr std::array kImageRuns{Run{9, 48}, Run{0, 9}};
constexpr std::array kInstantRuns{Run{63, 32}, Run{57, 6}, Run{105, 4}, Run{95, 10}};
constexpr int kImageChannels = 57;
constexpr int kInstantChannels = 52;

HeldStrideShape shape_of(DrbaGluePart part, int outputs, std::uint32_t rounds) {
  return {.cin = u32(part == DrbaGluePart::Images ? kImageChannels : kInstantChannels),
          .cout = u32(outputs),
          .owners = u32(outputs) / 8,
          .rounds = rounds};
}

}  // namespace

std::optional<DrbaHeldGlueCut> drba_held_glue_cut(const net::Target& target, int channels) {
  DrbaHeldGlueCut cut;
  if (!rife_holds_weights(target) || channels <= 0 || channels % 16 != 0) return std::nullopt;
  const HeldStrideShape shape = shape_of(DrbaGluePart::Images, channels, cut.rounds);
  if (shape.shared_bytes() > target.max_shared_memory || shape.lanes() > target.max_workgroup_invocations)
    return std::nullopt;
  // Two groups at once on a unit: 1.05 ms for the two parts at 1080p, 1.57 by one group and 1.15 by three
  // (T4, 900 MHz).
  constexpr std::uint32_t kAtOnce = 2;
  if (target.compute_units != 0) cut.groups = target.compute_units * kAtOnce;
  return cut;
}

std::expected<KernelWeights, Refusal> drba_held_glue_weights(const net::ConvHead& head, DrbaGluePart part,
                                                             const DrbaHeldGlueCut& cut) {
  constexpr std::size_t kTaps = 9;
  const auto ci = static_cast<std::size_t>(head.in_channels);
  const auto co = static_cast<std::size_t>(head.out_channels);
  if (head.in_channels != kernels::kDrbaFusedNextChannels || head.out_channels <= 0 || co % 16 != 0 ||
      head.weights.size() != co * ci * kTaps || head.bias.size() != co)
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("fused DistilDRBA: head {} → {} outside the held glue", ci, co));
  std::vector<float> taken;
  const auto take = [&](std::size_t output, const auto& runs) {
    for (const Run& run : runs) {
      const auto first =
          head.weights.begin() +
          static_cast<std::ptrdiff_t>(((output * ci) + static_cast<std::size_t>(run.from)) * kTaps);
      taken.insert(taken.end(), first,
                   first + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(run.count) * kTaps));
    }
  };
  for (std::size_t o = 0; o < co; ++o) {
    if (part == DrbaGluePart::Images)
      take(o, kImageRuns);
    else
      take(o, kInstantRuns);
  }
  KernelWeights out{
      .weights = net::detail::held_stride_weights(taken, shape_of(part, head.out_channels, cut.rounds)),
      .bias = head.bias};
  out.bias.push_back(head.alpha);
  return out;
}

Done record_drba_fused_glue_held(PipelineCache& pipelines, Recorder& recorder, const DrbaTextures& textures,
                                 DrbaGluePart part, unsigned first, const DrbaGlueBuffers& buffers,
                                 const TakenWeights& weights, const DrbaHeldGlueCut& cut) {
  constexpr int k = kernels::kDrbaFusedBlocks - 1;
  const bool images = part == DrbaGluePart::Images;
  const std::array constants{images ? 1U : 0U, shape_of(part, weights.channels, cut.rounds).lanes(), 0U,
                             cut.rounds};
  const kernels::DrbaFusedDims x = kernels::drba_fused_x(k, textures.height(), textures.width());
  const std::array push{
      u32(x.height), u32(x.width),
      u32(kernels::kDrbaFusedInputPlanes - 1) * u32(textures.height()) * u32(textures.width())};
  const std::array bound{images ? buffers.kept : buffers.pair01, buffers.kept,
                         images ? buffers.kept : buffers.head, weights.weights(), weights.bias()};
  std::array<VkImageView, 19> sampled{};
  const auto at = std::ranges::copy(textures.images(k, first), sampled.begin()).out;
  std::ranges::copy(textures.found(k - 1), at);
  return record_launch(pipelines, recorder,
                       {.shader = "drba_fused_glue_held",
                        .constants = constants,
                        .buffers = bound,
                        .images = {.key = textures.key(), .stored = {}, .sampled = sampled},
                        .push = detail::bytes_of(push),
                        .groups = {cut.groups, 1, 1}});
}

}  // namespace kirari::gpu::vk
