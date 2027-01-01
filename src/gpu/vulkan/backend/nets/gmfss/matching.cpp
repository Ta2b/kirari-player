#include "gpu/vulkan/backend/nets/gmfss/matching.h"

#include <array>
#include <span>

#include "gpu/vulkan/backend/device/family.h"
#include "gpu/vulkan/backend/nets/gmfss/chain.h"
#include "gpu/vulkan/backend/nets/gmfss/flow_tiles.h"
#include "gpu/vulkan/backend/nets/gmfss/flow_weights.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"

namespace kirari::gpu::vk {
namespace {

using gmflow::Chain;
using gmflow::flag;

struct GlobalPush {
  std::uint32_t width;
  std::uint32_t plane;
};
struct GlobalMatrixPush {
  VkDeviceAddress tokens;
  VkDeviceAddress flow;
  VkDeviceAddress result;
  VkDeviceAddress weights;
  std::uint32_t width;
  std::uint32_t plane;
};
struct NearPush {
  std::uint32_t width;
  std::uint32_t height;
};
struct NearColumnsPush {
  VkDeviceAddress tokens;
  VkDeviceAddress flow;
  VkDeviceAddress result;
  std::uint32_t width;
  std::uint32_t height;
};

}  // namespace

std::expected<GmflowMatching, Refusal> GmflowMatching::create(VkContext& context, MemoryAllocator& memory,
                                                              const onnx::GmflowPropagation& propagation,
                                                              const GmflowScale& scale,
                                                              const DeviceProfile* matrices) {
  std::optional<Units> units;
  if (matrices != nullptr) {
    const MatrixColumns columns = matrices->matrix_columns;
    if (!matrices->matrix_lanes && columns == MatrixColumns::None)
      return refuse(RefusalCode::FeatureUnavailable, "GMFlow on matrix units: not on this card or driver");
    // The subgroups of a group share the keys that it brings.
    if (!matrices->matrix_lanes)
      units = Units{.shader = matrices->matrix_bytes ? "gmflow_global_columns_bytes" : "gmflow_global_columns",
                    .queries = 4 * kernels::gmflow::kTile,
                    .columns = columns == MatrixColumns::Held ? 1U : 0U};
    else
      units = matrices->family == GpuFamily::NvidiaTuring
                  ? Units{.shader = "gmflow_global_matrix_by8", .queries = 8 * kernels::gmflow::kTile}
                  : Units{.shader = "gmflow_global_matrix", .queries = 4 * kernels::gmflow::kTile};
  }
  const gmflow::Halves halves = !units           ? gmflow::global_weights(propagation)
                                : units->columns ? gmflow::global_blocks(propagation)
                                                 : gmflow::global_tiles(propagation);
  auto weights = Buffer::create(context, memory, halves.size() * sizeof(halves[0]), MemoryUse::Device);
  if (!weights) return std::unexpected(std::move(weights.error()));
  if (auto ok = upload(context, memory, *weights, 0, std::as_bytes(std::span(halves))); !ok)
    return std::unexpected(std::move(ok.error()));
  return GmflowMatching(context, scale, units, std::move(*weights));
}

Done GmflowMatching::record(Recorder& recorder, PipelineCache& pipelines, const BufferView& tokens,
                            const BufferView& matched, const BufferView& averaged) const {
  const auto width = static_cast<std::uint32_t>(scale_.width);
  const auto plane = static_cast<std::uint32_t>(scale_.plane());
  const BufferView weights = weights_.view();
  Chain chain(recorder, pipelines);
  for (const bool propagation : {false, true}) {
    // The matching averages places: it does not read the flow that it is given.
    const BufferView& flow = propagation ? matched : averaged;
    const BufferView& result = propagation ? averaged : matched;
    if (!units_) {
      chain.run("gmflow_global", flag(propagation), std::array{tokens, result, flow, weights},
                GlobalPush{.width = width, .plane = plane}, {detail::groups_for(plane, 64), 2, 1});
      continue;
    }
    const std::array<std::uint32_t, 2> constants{units_->columns.value_or(0), propagation ? 1U : 0U};
    chain.reach(units_->shader,
                units_->columns ? std::span<const std::uint32_t>(constants) : flag(propagation),
                Reached{.reads = std::array{tokens, matched, weights}, .writes = std::array{result}},
                GlobalMatrixPush{.tokens = address_of(*context_, tokens),
                                 .flow = address_of(*context_, flow),
                                 .result = address_of(*context_, result),
                                 .weights = address_of(*context_, weights),
                                 .width = width,
                                 .plane = plane},
                {detail::groups_for(plane, units_->queries), 2, 1});
  }
  return chain.done();
}

// --- Near each token ---

GmflowNearMatching::GmflowNearMatching(const VkContext& context, const GmflowScale& scale,
                                       const DeviceProfile* matrices)
    : context_(&context), scale_(scale) {
  constexpr int kKeys = 16;  // side by side in a factor
  if (matrices != nullptr && !matrices->matrix_lanes && matrices->matrix_columns != MatrixColumns::None &&
      scale.width >= kKeys)
    columns_ = matrices->matrix_columns == MatrixColumns::Held ? 1U : 0U;
}

Done GmflowNearMatching::record(Recorder& recorder, PipelineCache& pipelines, const BufferView& tokens,
                                const BufferView& flow, const BufferView& corrected,
                                const BufferView& weights) const {
  const auto width = static_cast<std::uint32_t>(scale_.width);
  const auto height = static_cast<std::uint32_t>(scale_.height);
  const auto groups = [&](std::uint32_t side) -> Chain::Groups {
    return {detail::groups_for(width, side), detail::groups_for(height, side), 2};
  };
  Chain chain(recorder, pipelines);
  if (columns_)
    chain.reach("gmflow_local_columns", std::array{*columns_},
                Reached{.reads = std::array{tokens, flow}, .writes = std::array{corrected}},
                NearColumnsPush{.tokens = address_of(*context_, tokens),
                                .flow = address_of(*context_, flow),
                                .result = address_of(*context_, corrected),
                                .width = width,
                                .height = height},
                groups(16));
  else
    chain.run("gmflow_local", flag(false), std::array{tokens, corrected, flow, weights},
              NearPush{.width = width, .height = height}, groups(8));
  return chain.done();
}

}  // namespace kirari::gpu::vk
