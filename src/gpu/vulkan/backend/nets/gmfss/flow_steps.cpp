#include "gpu/vulkan/backend/nets/gmfss/flow_steps.h"

#include <algorithm>
#include <cstdint>
#include <utility>

#include "gpu/vulkan/backend/nets/gmfss/chain.h"
#include "gpu/vulkan/backend/nets/gmfss/flow_weights.h"
#include "gpu/vulkan/backend/nets/gmfss/pieces.h"
#include "gpu/vulkan/backend/nets/gmfss/transformer_matrix.h"
#include "gpu/vulkan/backend/nets/gmfss/zones.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "kernels/spec/gmfss.h"
#include "onnx/gmflow_attention.h"

namespace kirari::gpu::vk {
namespace {

using gmflow::Chain;
using gmflow::flag;
using gmflow::kTokenBytes;

constexpr VkDeviceSize kVectorBytes = 2 * sizeof(float);  // of a flow
constexpr std::array<std::uint32_t, 1> kConvexFactor{4};  // from a quarter to the fusion's size

struct SizePush {
  std::uint32_t width;
  std::uint32_t height;
};

}  // namespace

// --- Creation ---

std::expected<std::unique_ptr<GmfssFlow>, Refusal> GmfssFlow::create(VkContext& context,
                                                                     MemoryAllocator& memory,
                                                                     const GmflowNet& net, int height,
                                                                     int width, ByPixel by_pixel,
                                                                     const DeviceProfile* matrices) {
  if (!context.caps().enabled.shader_float16 || !context.caps().enabled.storage_buffer_16bit)
    return refuse(RefusalCode::FeatureUnavailable, "GMFlow's kernels: float16 compute missing");
  const auto scales = gmflow_scales(net, height, width);
  if (!scales) return std::unexpected(scales.error());
  auto transformer = matrices != nullptr ? matrix_transformer(context, memory, *matrices, net, *scales)
                                         : portable_transformer(context, memory, net, *scales);
  if (!transformer) return std::unexpected(std::move(transformer.error()));
  auto matching = GmflowMatching::create(context, memory, net.propagation, (*scales)[kEighth], matrices);
  if (!matching) return std::unexpected(std::move(matching.error()));
  std::unique_ptr<GmfssFlow> flow(new GmfssFlow(height, width, *scales, by_pixel, std::move(*transformer),
                                                std::move(*matching),
                                                GmflowNearMatching(context, (*scales)[kQuarter], matrices)));
  if (auto ok = flow->take_weights(context, memory, net); !ok) return std::unexpected(ok.error());
  auto work = Buffer::create(context, memory, flow->lay_out(VK_NULL_HANDLE), MemoryUse::Device);
  if (!work) return std::unexpected(std::move(work.error()));
  flow->lay_out(work->handle());
  flow->work_.emplace(std::move(*work));
  return flow;
}

VkDeviceSize GmfssFlow::lay_out(VkBuffer buffer) {
  const auto eighth = static_cast<VkDeviceSize>(scales_[kEighth].plane());
  const auto quarter = static_cast<VkDeviceSize>(scales_[kQuarter].plane());
  const VkDeviceSize fusion = 16 * quarter;
  const std::array rooms{transformer_->room(kEighth), transformer_->room(kQuarter)};
  auto& [tokens_eighth, tokens_quarter] = zones_.tokens;
  ZoneLayout zones(buffer);
  zones.region([&](ZoneLayout::Next& zone) {  // from one pair to the next
    zones_.features_quarter = zone(2 * quarter * kTokenBytes);
    zones_.features_eighth = zone(2 * eighth * kTokenBytes);
  });
  zones.region(
      [&](ZoneLayout::Next& zone) { zones_.normalized = zone(fusion * kernels::kGmfssImagePlanes * 2); },
      [&](ZoneLayout::Next& zone) {  // until the tokens at a quarter are there
        tokens_eighth = {.tokens = zone(rooms[kEighth].tokens),
                         .turned = zone(rooms[kEighth].tokens),
                         .message = zone(rooms[kEighth].tokens),
                         .keys = zone(rooms[kEighth].keys)};
      },
      [&](ZoneLayout::Next& zone) {
        tokens_quarter.tokens = zone(rooms[kQuarter].tokens);
      },  // until the mask
      [&](ZoneLayout::Next& zone) { zones_.fine = zone(2 * fusion * kVectorBytes); });
  zones.region([&](ZoneLayout::Next& zone) { tokens_quarter.turned = zone(rooms[kQuarter].tokens); },
               [&](ZoneLayout::Next& zone) {
                 zones_.mask_input = zone(2 * quarter * (by_pixel_.mask ? 144U : 130U) * 2);
               },
               [&](ZoneLayout::Next& zone) {
                 zones_.metric_input = zone(fusion * (by_pixel_.metric ? 16U : 14U) * 2);
               });
  zones.region(
      [&](ZoneLayout::Next& zone) {
        tokens_quarter.message = zone(rooms[kQuarter].tokens);
        tokens_quarter.keys = zone(rooms[kQuarter].keys);
      },
      [&](ZoneLayout::Next& zone) { zones_.mask = zone(2 * quarter * 144 * 2); },
      [&](ZoneLayout::Next& zone) { zones_.metric = zone(2 * fusion * 2); });
  zones.region([&](ZoneLayout::Next& zone) {
    for (BufferView& flow : zones_.flow_eighth) flow = zone(2 * eighth * kVectorBytes);
    for (BufferView& flow : zones_.flow_quarter) flow = zone(2 * quarter * kVectorBytes);
  });
  return zones.bytes();
}

Done GmfssFlow::take_weights(VkContext& context, MemoryAllocator& memory, const GmflowNet& net) {
  gmflow::Gathered all;
  all.add(local_, gmflow::local_weights(net.propagation));
  for (std::size_t s = 0; s < scales_.size(); ++s)
    all.add(positions_[s],
            gmflow::positions(scales_[s].height / scales_[s].splits, scales_[s].width / scales_[s].splits));
  auto buffer = all.place(context, memory);
  if (!buffer) return std::unexpected(std::move(buffer.error()));
  constants_.emplace(std::move(*buffer));
  return {};
}

// --- Recordings ---

namespace {

std::uint32_t plane_of(const GmflowScale& scale) {
  return static_cast<std::uint32_t>(scale.plane());
}
SizePush size_of(const GmflowScale& scale) {
  return {.width = static_cast<std::uint32_t>(scale.width),
          .height = static_cast<std::uint32_t>(scale.height)};
}
// Lines of a token by tokens (gmflow_tokens.comp, gmflow_quarter.comp).
Chain::Groups by_tokens(const GmflowScale& scale, std::uint32_t images) {
  return {1, detail::groups_for(plane_of(scale)), images};
}

// Tiles of 8 × 8 pixels, for each side.
Chain::Groups by_pixels(const SizePush& size) {
  return {detail::groups_for(size.width, 8), detail::groups_for(size.height, 8), 2};
}

}  // namespace

Done GmfssFlow::record_handover(Recorder& recorder) const {
  for (const BufferView& features : {zones_.features_quarter, zones_.features_eighth})
    if (auto ok = recorder.copy(gmfss_image_of(features, 1), gmfss_image_of(features, 0)); !ok) return ok;
  return {};
}

Done GmfssFlow::record_eighth(Recorder& recorder, PipelineCache& pipelines) const {
  const GmflowTransformer::Zones& tokens = zones_.tokens[kEighth];
  if (auto ok = record_entry(recorder, pipelines, scales_[kEighth], transformer_->entry(kEighth),
                             zones_.features_eighth, positions_[kEighth], tokens.tokens);
      !ok)
    return ok;
  return transformer_->record(recorder, pipelines, kEighth, tokens, 0, onnx::kGmflowBlocks);
}

Done GmfssFlow::record_matching(Recorder& recorder, PipelineCache& pipelines) const {
  const Zones& z = zones_;
  if (auto ok =
          matching_.record(recorder, pipelines, z.tokens[kEighth].tokens, z.flow_eighth[0], z.flow_eighth[1]);
      !ok)
    return ok;
  const GmflowTransformer::Entry entry = transformer_->entry(kQuarter);
  Chain chain(recorder, pipelines);
  chain.run("gmflow_quarter",
            std::array{z.features_quarter, positions_[kQuarter], z.flow_eighth[1], z.tokens[kQuarter].tokens,
                       z.flow_quarter[0], entry.places},
            entry_push(scales_[kQuarter], entry), by_tokens(scales_[kQuarter], 4));
  return chain.done();
}

Done GmfssFlow::record_refinement(Recorder& recorder, PipelineCache& pipelines) const {
  const Zones& z = zones_;
  const BufferView& tokens = z.tokens[kQuarter].tokens;
  const SizePush size = size_of(scales_[kQuarter]);
  const std::uint32_t plane = plane_of(scales_[kQuarter]);
  if (auto ok =
          near_matching_.record(recorder, pipelines, tokens, z.flow_quarter[0], z.flow_quarter[1], local_);
      !ok)
    return ok;
  Chain chain(recorder, pipelines);
  chain
      .run("gmflow_local", flag(true), std::array{tokens, z.flow_quarter[0], z.flow_quarter[1], local_}, size,
           by_pixels(size))
      .run("gmflow_mask_input", flag(by_pixel_.mask), std::array{tokens, z.flow_quarter[0], z.mask_input},
           plane, {detail::groups_for(plane, 64), 2, 1});
  return chain.done();
}

// The eighth, then the quarter two blocks at a time: the matching goes with the first ones, the refinement
// with the last ones.
Done GmfssFlow::record_flow(Recorder& recorder, PipelineCache& pipelines, std::size_t part) const {
  if (part == 0) return record_eighth(recorder, pipelines);
  if (part == 1) {
    if (auto ok = record_matching(recorder, pipelines); !ok) return ok;
  }
  constexpr std::size_t kBlocks = onnx::kGmflowBlocks / (kFlowParts - 1);
  static_assert(kBlocks * (kFlowParts - 1) == onnx::kGmflowBlocks);
  if (auto ok = transformer_->record(recorder, pipelines, kQuarter, zones_.tokens[kQuarter],
                                     (part - 1) * kBlocks, part * kBlocks);
      !ok)
    return ok;
  return part + 1 == kFlowParts ? record_refinement(recorder, pipelines) : Done{};
}

GmfssPairSteps GmfssFlow::pair_steps() const {
  return {.height = height_,
          .width = width_,
          .fine = zones_.fine,
          .metric_input = zones_.metric_input,
          .metric_by_pixel = by_pixel_.metric,
          .metric = zones_.metric};
}

Done GmfssFlow::record_motion(Recorder& recorder, PipelineCache& pipelines, const Tensors& tensors) const {
  Chain chain(recorder, pipelines);
  const SizePush quarter = size_of(scales_[kQuarter]);
  chain.run("gmflow_convex", kConvexFactor, std::array{zones_.mask, zones_.flow_quarter[0], zones_.fine},
            quarter, by_pixels(quarter));
  if (!chain.done()) return chain.done();
  return pair_steps().record_motions(recorder, pipelines, tensors);
}

Done GmfssFlow::record_metric(Recorder& recorder, PipelineCache& pipelines, const Tensors& tensors) const {
  return pair_steps().record_metric(recorder, pipelines, tensors);
}

}  // namespace kirari::gpu::vk
