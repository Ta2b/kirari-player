#include "gpu/vulkan/backend/nets/gmfss/transformer_matrix.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "gpu/vulkan/backend/device/family.h"
#include "gpu/vulkan/backend/nets/gmfss/chain.h"
#include "gpu/vulkan/backend/nets/gmfss/flow_tiles.h"
#include "gpu/vulkan/backend/nets/gmfss/tiled_scales.h"
#include "gpu/vulkan/backend/nets/gmfss/transformer_columns.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "kernels/spec/gmflow_windows.h"

namespace kirari::gpu::vk {
namespace {

using gmflow::Chain;
using gmflow::flag;
using gmflow::kPassRows;
using kernels::gmflow::kTile;

constexpr std::uint32_t kKeyTiles = 16;                     // of a group of gmflow_keys_matrix.comp
constexpr VkDeviceSize kKeyBytes = VkDeviceSize{272} * 16;  // of a tile: gmflow_matrix.glsl, kKeyLines

// What a family of cards takes. The groups of the attention fill a processor, whose shared memory holds the
// tiles of two of them or, on Turing, of one: that one then takes all its subgroups.
struct Kernels {
  std::string_view attention;
  std::string_view mlp;
  std::uint32_t queries;       // tiles of a job, one by subgroup
  std::uint32_t by_processor;  // groups side by side
};
Kernels kernels_of(GpuFamily family) {
  if (family == GpuFamily::NvidiaTuring)
    return {.attention = "gmflow_attention_matrix_by8",
            .mlp = "gmflow_mlp_matrix_by8",
            .queries = 8,
            .by_processor = 1};
  return {
      .attention = "gmflow_attention_matrix", .mlp = "gmflow_mlp_matrix", .queries = 4, .by_processor = 2};
}

struct KeysPush {
  VkDeviceAddress tokens;
  VkDeviceAddress padding;
  VkDeviceAddress values;
  VkDeviceAddress scales;
  VkDeviceAddress centre;
  VkDeviceAddress order;
  std::uint32_t tiles;
  std::uint32_t images;
};
struct AttentionPush {
  VkDeviceAddress queries;
  VkDeviceAddress values;
  VkDeviceAddress keys;
  VkDeviceAddress result;
  VkDeviceAddress weights;
  VkDeviceAddress norm;
  VkDeviceAddress jobs;
  std::uint32_t count;
  float epsilon;
};
struct MlpPush {
  VkDeviceAddress tokens;
  VkDeviceAddress message;
  VkDeviceAddress result;
  VkDeviceAddress weights;
  VkDeviceAddress norm;
  VkDeviceAddress places;
  std::uint32_t passes;
  float epsilon;
};

std::uint32_t divided_up(std::size_t count, std::uint32_t by) {
  return static_cast<std::uint32_t>((count + by - 1) / by);
}

class MatrixTransformer final : public GmflowTransformer {
 public:
  MatrixTransformer(const VkContext& context, GpuFamily family)
      : context_(context), processors_(context.caps().compute_units), kernels_(kernels_of(family)) {}

  Done take(VkContext& context, MemoryAllocator& memory, const GmflowNet& net, const GmflowScales& sizes);

  Room room(std::size_t scale) const override {
    const gmflow::TiledScale& s = scales_[scale];
    return {.tokens = s.rows * gmflow::kTokenBytes, .keys = s.rows / kTile * kKeyBytes};
  }

  Entry entry(std::size_t scale) const override {
    return {.places = scales_[scale].entry, .stride = scales_[scale].stride};
  }

  Done record(Recorder& recorder, PipelineCache& pipelines, std::size_t scale, const Zones& zones,
              std::size_t first, std::size_t last) const override;

 private:
  VkDeviceAddress at(const BufferView& view) const { return address_of(context_, view); }

  const VkContext& context_;
  std::uint32_t processors_;
  Kernels kernels_;
  gmflow::TiledScales scales_;
  gmflow::Shifted shifted_{};
  std::array<BufferView, onnx::kGmflowBlocks> centres_;
  std::array<BufferView, onnx::kGmflowLayers> attention_;
  std::array<BufferView, onnx::kGmflowLayers> attention_norm_;
  std::array<BufferView, onnx::kGmflowBlocks> mlp_;
  std::array<BufferView, onnx::kGmflowBlocks> mlp_norm_;
  float attention_epsilon_ = 0.F;
  std::array<float, onnx::kGmflowBlocks> mlp_epsilon_{};
  std::optional<Buffer> constants_;
};

// --- What the kernels read ---

Done MatrixTransformer::take(VkContext& context, MemoryAllocator& memory, const GmflowNet& net,
                             const GmflowScales& sizes) {
  const auto& [attention, mlp, propagation] = net;
  if (mlp.hidden != gmflow::kTiledHidden)
    return refuse(RefusalCode::ModelMismatch, "GMFlow on matrix units: another hidden layer");
  gmflow::Gathered all;
  attention_epsilon_ = attention.epsilon;
  for (std::size_t layer = 0; layer < attention_.size(); ++layer) {
    all.add(attention_[layer], gmflow::attention_tiles(attention.layers[layer], attention.scale));
    all.add(attention_norm_[layer], gmflow::attention_norm(attention.layers[layer]));
  }
  for (std::size_t block = 0; block < mlp_.size(); ++block) {
    shifted_[block] = attention.layers[2 * block].shifted;
    if (attention.layers[2 * block + 1].shifted != shifted_[block])
      return refuse(RefusalCode::ModelMismatch, "GMFlow on matrix units: two cuts in a block");
    all.add(centres_[block], gmflow::halves_of(attention.centres[block]));
    const onnx::GmflowMlpLayer& layer = mlp.layers[block];
    all.add(mlp_[block], gmflow::mlp_tiles(layer));
    std::vector<float> norm = layer.gamma;
    norm.insert(norm.end(), layer.beta.begin(), layer.beta.end());
    all.add(mlp_norm_[block], norm);
    mlp_epsilon_[block] = layer.epsilon;
  }
  gmflow::add_tables(all, scales_, sizes, shifted_, static_cast<int>(kernels_.queries),
                     gmflow::KeysBy::Tiles);
  auto constants = all.place(context, memory);
  if (!constants) return std::unexpected(std::move(constants.error()));
  constants_.emplace(std::move(*constants));
  return {};
}

// --- Recordings ---

Done MatrixTransformer::record(Recorder& recorder, PipelineCache& pipelines, std::size_t scale,
                               const Zones& zones, std::size_t first, std::size_t last) const {
  const gmflow::TiledScale& s = scales_[scale];
  Chain chain(recorder, pipelines);
  for (std::size_t block = first; block < last; ++block) {
    const gmflow::TiledWindows& w = s.of(shifted_, block);
    const std::uint32_t tiles = w.tiles * s.images;
    chain.reach("gmflow_keys_matrix", {},
                Reached{.reads = std::array{zones.tokens, centres_[block], w.order},
                        .writes = std::array{zones.tokens, zones.keys}},
                KeysPush{.tokens = at(zones.tokens),
                         .padding = at(zones.tokens),
                         .values = at(zones.keys),
                         .scales = at(zones.keys),
                         .centre = at(centres_[block]),
                         .order = at(w.order),
                         .tiles = w.tiles,
                         .images = s.images},
                {std::min(processors_, divided_up(tiles, kKeyTiles)), 1, 1});
    const auto attention = [&](std::size_t layer, const BufferView& queries, const BufferView& to,
                               bool cross) {
      const BufferView& jobs = w.jobs[cross ? 1 : 0];
      chain.reach(kernels_.attention, flag(!cross),
                  Reached{.reads = std::array{queries, zones.tokens, zones.keys, attention_[layer],
                                              attention_norm_[layer], jobs},
                          .writes = std::array{to}},
                  AttentionPush{.queries = at(queries),
                                .values = at(zones.tokens),
                                .keys = at(zones.keys),
                                .result = at(to),
                                .weights = at(attention_[layer]),
                                .norm = at(attention_norm_[layer]),
                                .jobs = at(jobs),
                                .count = w.count,
                                .epsilon = attention_epsilon_},
                  {std::min(kernels_.by_processor * processors_, w.count), 1, 1});
    };
    attention(2 * block, zones.tokens, zones.turned, false);
    attention(2 * block + 1, zones.turned, zones.message, true);
    const BufferView& places = s.moves(shifted_, block);
    const std::uint32_t passes = divided_up(std::size_t{tiles} * kTile, kPassRows);
    chain.reach(
        kernels_.mlp, {},
        Reached{.reads = std::array{zones.turned, zones.message, mlp_[block], mlp_norm_[block], places},
                .writes = std::array{zones.tokens}},
        MlpPush{.tokens = at(zones.turned),
                .message = at(zones.message),
                .result = at(zones.tokens),
                .weights = at(mlp_[block]),
                .norm = at(mlp_norm_[block]),
                .places = at(places),
                .passes = passes,
                .epsilon = mlp_epsilon_[block]},
        {std::min(processors_, passes), 1, 1});
  }
  return chain.done();
}

}  // namespace

std::expected<std::unique_ptr<GmflowTransformer>, Refusal> matrix_transformer(VkContext& context,
                                                                              MemoryAllocator& memory,
                                                                              const DeviceProfile& profile,
                                                                              const GmflowNet& net,
                                                                              const GmflowScales& scales) {
  if (!profile.matrix_lanes) return column_transformer(context, memory, profile, net, scales);
  auto made = std::make_unique<MatrixTransformer>(context, profile.family);
  if (auto ok = made->take(context, memory, net, scales); !ok) return std::unexpected(ok.error());
  return made;
}

}  // namespace kirari::gpu::vk
