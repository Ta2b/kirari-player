#include "gpu/vulkan/backend/nets/gmfss/transformer_columns.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <utility>

#include "gpu/vulkan/backend/nets/gmfss/chain.h"
#include "gpu/vulkan/backend/nets/gmfss/flow_tiles.h"
#include "gpu/vulkan/backend/nets/gmfss/key_bytes.h"
#include "gpu/vulkan/backend/nets/gmfss/tiled_scales.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"

namespace kirari::gpu::vk {
namespace {

using gmflow::Chain;

constexpr int kQueryTiles = 4;  // of a group of gmflow_attention_columns.comp

struct AttentionPush {
  VkDeviceAddress queries;
  VkDeviceAddress values;
  VkDeviceAddress keys;
  VkDeviceAddress result;
  VkDeviceAddress weights;
  VkDeviceAddress jobs;
  float epsilon;
};
struct MlpPush {
  VkDeviceAddress tokens;
  VkDeviceAddress message;
  VkDeviceAddress result;
  VkDeviceAddress weights;
  VkDeviceAddress places;
  float epsilon;
};
struct PaddingPush {
  std::uint32_t count;
};

class ColumnTransformer final : public GmflowTransformer {
 public:
  ColumnTransformer(const VkContext& context, const DeviceProfile& profile)
      : context_(context),
        held_(profile.matrix_columns == MatrixColumns::Held ? 1 : 0),
        bytes_(profile.matrix_bytes) {}

  Done take(VkContext& context, MemoryAllocator& memory, const GmflowNet& net, const GmflowScales& sizes);

  Room room(std::size_t scale) const override {
    const gmflow::TiledScale& s = scales_[scale];
    return {.tokens = s.rows * gmflow::kTokenBytes, .keys = bytes_ ? gmflow::key_bytes(s) : 0};
  }
  Entry entry(std::size_t scale) const override {
    return {.places = scales_[scale].entry, .stride = scales_[scale].stride};
  }

  Done record(Recorder& recorder, PipelineCache& pipelines, std::size_t scale, const Zones& zones,
              std::size_t first, std::size_t last) const override;

 private:
  VkDeviceAddress at(const BufferView& view) const { return address_of(context_, view); }

  const VkContext& context_;
  std::uint32_t held_;  // the lanes hold what the kernels suppose (kColumns)
  bool bytes_;          // queries and keys compared in 8 bits
  gmflow::TiledScales scales_;
  gmflow::Shifted shifted_{};
  std::array<BufferView, onnx::kGmflowBlocks> centres_;  // of the keys, in 8 bits
  std::array<BufferView, onnx::kGmflowLayers> attention_;
  std::array<BufferView, onnx::kGmflowBlocks> mlp_;
  float attention_epsilon_ = 0.F;
  std::array<float, onnx::kGmflowBlocks> mlp_epsilon_{};
  std::optional<Buffer> constants_;
};

Done ColumnTransformer::take(VkContext& context, MemoryAllocator& memory, const GmflowNet& net,
                             const GmflowScales& sizes) {
  const auto& [attention, mlp, propagation] = net;
  if (mlp.hidden != gmflow::kTiledHidden)
    return refuse(RefusalCode::ModelMismatch, "GMFlow on matrix units: another hidden layer");
  gmflow::Gathered all;
  attention_epsilon_ = attention.epsilon;
  for (std::size_t layer = 0; layer < attention_.size(); ++layer)
    all.add(attention_[layer], gmflow::attention_blocks(attention.layers[layer], attention.scale));
  for (std::size_t block = 0; block < mlp_.size(); ++block) {
    shifted_[block] = attention.layers[2 * block].shifted;
    if (attention.layers[2 * block + 1].shifted != shifted_[block])
      return refuse(RefusalCode::ModelMismatch, "GMFlow on matrix units: two cuts in a block");
    if (bytes_) all.add(centres_[block], gmflow::halves_of(attention.centres[block]));
    all.add(mlp_[block], gmflow::mlp_blocks(mlp.layers[block]));
    mlp_epsilon_[block] = mlp.layers[block].epsilon;
  }
  gmflow::add_tables(all, scales_, sizes, shifted_, kQueryTiles, gmflow::KeysBy::Tokens);
  auto constants = all.place(context, memory);
  if (!constants) return std::unexpected(std::move(constants.error()));
  constants_.emplace(std::move(*constants));
  return {};
}

Done ColumnTransformer::record(Recorder& recorder, PipelineCache& pipelines, std::size_t scale,
                               const Zones& zones, std::size_t first, std::size_t last) const {
  const gmflow::TiledScale& s = scales_[scale];
  Chain chain(recorder, pipelines);
  for (std::size_t block = first; block < last; ++block) {
    const gmflow::TiledWindows& w = s.of(shifted_, block);
    if (bytes_)
      gmflow::write_key_bytes(chain, context_, w, s.images, zones.tokens, centres_[block], zones.keys,
                              std::numeric_limits<std::uint32_t>::max());
    else if (w.padded > 0)
      chain.run("gmflow_padding", std::array{zones.tokens, w.padding}, PaddingPush{.count = w.padded},
                {detail::groups_for(w.padded, 64), 1, 1});
    const auto attention = [&](std::size_t layer, const BufferView& queries, const BufferView& to,
                               bool cross) {
      const BufferView& jobs = w.jobs[cross ? 1 : 0];
      // Without keys in 8 bits, the kernel reads them in the tokens.
      const BufferView& keys = bytes_ ? zones.keys : zones.tokens;
      chain.reach(bytes_ ? "gmflow_attention_columns_bytes" : "gmflow_attention_columns",
                  std::array<std::uint32_t, 2>{held_, cross ? 0U : 1U},
                  Reached{.reads = std::array{queries, zones.tokens, keys, attention_[layer], jobs},
                          .writes = std::array{to}},
                  AttentionPush{.queries = at(queries),
                                .values = at(zones.tokens),
                                .keys = at(keys),
                                .result = at(to),
                                .weights = at(attention_[layer]),
                                .jobs = at(jobs),
                                .epsilon = attention_epsilon_},
                  {w.count, 1, 1});
    };
    attention(2 * block, zones.tokens, zones.turned, false);
    attention(2 * block + 1, zones.turned, zones.message, true);
    const BufferView& places = s.moves(shifted_, block);
    static const bool wide = std::getenv("KIRARI_AB_MLP") != nullptr;  // LAB
    chain.reach(wide ? "gmflow_mlp_wide" : "gmflow_mlp_columns", std::array<std::uint32_t, 1>{held_},
                Reached{.reads = std::array{zones.turned, zones.message, mlp_[block], places},
                        .writes = std::array{zones.tokens}},
                MlpPush{.tokens = at(zones.turned),
                        .message = at(zones.message),
                        .result = at(zones.tokens),
                        .weights = at(mlp_[block]),
                        .places = at(places),
                        .epsilon = mlp_epsilon_[block]},
                {detail::groups_for(w.tiles * s.images * kernels::gmflow::kTile, wide ? 256 : gmflow::kPassRows), 1, 1});
  }
  return chain.done();
}

}  // namespace

std::expected<std::unique_ptr<GmflowTransformer>, Refusal> column_transformer(VkContext& context,
                                                                              MemoryAllocator& memory,
                                                                              const DeviceProfile& profile,
                                                                              const GmflowNet& net,
                                                                              const GmflowScales& scales) {
  if (profile.matrix_columns == MatrixColumns::None)
    return refuse(RefusalCode::FeatureUnavailable, "GMFlow on matrix units: not on this card or driver");
  auto made = std::make_unique<ColumnTransformer>(context, profile);
  if (auto ok = made->take(context, memory, net, scales); !ok) return std::unexpected(ok.error());
  return made;
}

}  // namespace kirari::gpu::vk
