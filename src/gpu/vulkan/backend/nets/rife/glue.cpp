#include "gpu/vulkan/backend/nets/rife/glue.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <numeric>
#include <string_view>
#include <vector>

#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kirari_vk_backend_spirv.h"

namespace kirari::gpu::vk {
namespace {

constexpr std::uint32_t u32(int v) {
  return static_cast<std::uint32_t>(v);
}

// The tables that hold the flow before block k.
constexpr std::uint32_t tables_before(const kernels::RifeFusedPlan& plan, int k) {
  return k == 0 ? 0 : u32(rife_tables_before(plan, k));
}

}  // namespace

EntryCut rife_glue_cut(const net::Target& target, int k, int channels) {
  return entry_cut(target, k == 0 ? kernels::kFusedFirstChannels : kernels::kFusedNextChannels, channels);
}

std::expected<KernelWeights, Refusal> rife_glue_weights(const net::ConvHead& head, bool columns) {
  if (head.in_channels != kernels::kFusedFirstChannels && head.in_channels != kernels::kFusedNextChannels)
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("fused RIFE: first Conv of {} channels", head.in_channels));
  // The mask gives way to the attributes and to the flow.
  constexpr std::size_t kMask = 15;
  std::vector<std::size_t> places(static_cast<std::size_t>(head.in_channels));
  std::iota(places.begin(), places.end(), std::size_t{0});
  if (places.size() > kMask) places[kMask] = places.size();
  return entry_weights(head, places, columns);
}

Done record_rife_fused_glue_matrix(PipelineCache& pipelines, Recorder& recorder,
                                   const kernels::RifeFusedPlan& plan, int k, const BufferView& input,
                                   const RifeTextures& textures, unsigned first, const TakenWeights& weights,
                                   const BufferView& head, const EntryCut& cut) {
  if (k < 0 || k >= plan.blocks || cut.shares == 0 || u32(weights.channels) % (cut.shares * 16) != 0)
    return refuse(RefusalCode::InputMismatch, std::format("fused RIFE: fused glue of block {} refused", k));
  const std::string shader = net::matrix_shader("rife_fused_glue_matrix", cut.form);
  const std::uint32_t tables = tables_before(plan, k);
  const std::array constants{cut.lanes(), u32(plan.reduce[static_cast<std::size_t>(k)]),
                             tables,      u32(weights.channels),
                             cut.shares,  cut.weights_columns ? 1U : 0U};
  const kernels::FusedDims x = kernels::rife_fused_x(plan, k, textures.height(), textures.width());
  const std::array push{u32(textures.height()), u32(textures.width()), u32(x.height), u32(x.width)};
  const std::array buffers{input, head, weights.weights(), weights.bias()};
  // Block 0 reads no table: any view holds their place.
  std::array<VkImageView, 10> sampled{};
  auto at = std::ranges::copy(textures.images(first), sampled.begin()).out;
  at = std::ranges::copy(textures.flows(), at).out;
  std::ranges::copy(textures.found(static_cast<int>(std::max(tables, 1U)) - 1), at);
  const PipelineDesc desc{.shader = shader,
                          .constants = constants,
                          .buffers = static_cast<std::uint32_t>(buffers.size()),
                          .sampled = static_cast<std::uint32_t>(sampled.size()),
                          .linear = true,
                          .push_bytes = sizeof(push),
                          .spirv = net::spirv::words(shader),
                          .subgroup_size = net::matrix_form_subgroup(cut.form)};
  if (pipelines.rehearses(desc)) return {};
  auto pipeline = pipelines.get(desc);
  if (!pipeline) return std::unexpected(pipeline.error());
  return recorder.dispatch(**pipeline, buffers, sampled, detail::bytes_of(push), {cut.groups, 1, 1},
                           DispatchOrder::AfterPrevious, textures.key());
}

}  // namespace kirari::gpu::vk
