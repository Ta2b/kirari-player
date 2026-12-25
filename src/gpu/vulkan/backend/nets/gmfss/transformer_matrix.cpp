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
#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "kernels/spec/gmflow_windows.h"

namespace kirari::gpu::vk {
namespace {

using gmflow::Chain;
using gmflow::flag;
using kernels::gmflow::Cut;
using kernels::gmflow::kTile;

constexpr std::uint32_t kKeyTiles = 16;                     // of a group of gmflow_keys_matrix.comp
constexpr std::uint32_t kPassRows = 128;                    // tokens of a pass of gmflow_mlp_matrix.comp
constexpr VkDeviceSize kKeyBytes = VkDeviceSize{272} * 16;  // of a tile: gmflow_matrix.glsl, kKeyLines
constexpr std::size_t kInImage = 2;  // Scale::Windows::moves, after the plain and the shifted windows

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
    const Scale& s = scales_[scale];
    return {.tokens = s.rows * gmflow::kTokenBytes, .keys = s.rows / kTile * kKeyBytes};
  }

  Entry entry(std::size_t scale) const override {
    const Scale& s = scales_[scale];
    return {.places = s.entry, .stride = s.windows[shifted_[0] ? 1 : 0].tiles * kTile};
  }

  Done record(Recorder& recorder, PipelineCache& pipelines, std::size_t scale, const Zones& zones,
              std::size_t first, std::size_t last) const override;

 private:
  // The tokens of a scale cut by plain or by shifted windows.
  struct Windows {
    std::uint32_t tiles = 0;         // of an image
    BufferView order;                // by place: the token of the image, negative in the padding
    std::array<BufferView, 2> jobs;  // of the self-attention, of the cross-attention
    std::uint32_t count = 0;         // of jobs, for each
    // By row: where the token goes for the block that comes next, plain or shifted, or in the image.
    std::array<BufferView, 3> moves;
  };
  struct Scale {
    std::uint32_t images = 0;
    std::size_t rows = 0;  // of a zone of tokens: whole passes, whatever the windows
    BufferView entry;
    std::array<Windows, 2> windows;
  };

  // Where the tokens of a block go: the windows of the next one, or the image after the last one.
  std::size_t after(std::size_t block) const {
    return block + 1 == shifted_.size() ? kInImage : shifted_[block + 1] ? 1 : 0;
  }
  VkDeviceAddress at(const BufferView& view) const { return address_of(context_, view); }

  const VkContext& context_;
  std::uint32_t processors_;
  Kernels kernels_;
  std::array<Scale, std::tuple_size_v<GmflowScales>> scales_;
  std::array<bool, onnx::kGmflowBlocks> shifted_{};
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
  for (std::size_t s = 0; s < sizes.size(); ++s) {
    const GmflowScale& size = sizes[s];
    Scale& scale = scales_[s];
    scale.images = static_cast<std::uint32_t>(size.images);
    // Of each cut then of the image: the place of each token, and how many places an image takes.
    std::array<std::vector<std::uint32_t>, 3> places;
    std::array<std::size_t, 3> strides{};
    std::array<Cut, 2> cuts;
    for (std::size_t w = 0; w < cuts.size(); ++w) {
      cuts[w] = kernels::gmflow::cut(size.height, size.width, size.splits, w != 0);
      places[w] = gmflow::places_of(cuts[w]);
      strides[w] = cuts[w].order.size();
    }
    strides[kInImage] = static_cast<std::size_t>(size.plane());
    places[kInImage].resize(strides[kInImage]);
    std::iota(places[kInImage].begin(), places[kInImage].end(), 0U);
    const std::size_t rows = std::max(strides[0], strides[1]) * scale.images;
    scale.rows = std::size_t{divided_up(rows, kPassRows)} * kPassRows;
    all.add(scale.entry, places[shifted_[0] ? 1 : 0]);
    for (std::size_t w = 0; w < cuts.size(); ++w) {
      Windows& windows = scale.windows[w];
      windows.tiles = static_cast<std::uint32_t>(cuts[w].tiles());
      all.add(windows.order, cuts[w].order);
      for (std::size_t cross = 0; cross < 2; ++cross) {
        const std::vector<std::uint32_t> jobs =
            gmflow::attention_tile_jobs(cuts[w], size.images, static_cast<int>(kernels_.queries), cross != 0);
        windows.count = static_cast<std::uint32_t>(jobs.size() / 4);
        all.add(windows.jobs[cross], jobs);
      }
      for (std::size_t to = 0; to < windows.moves.size(); ++to)
        all.add(windows.moves[to], gmflow::moves(cuts[w], places[to], strides[to], size.images, scale.rows));
    }
  }
  auto constants = all.place(context, memory);
  if (!constants) return std::unexpected(std::move(constants.error()));
  constants_.emplace(std::move(*constants));
  return {};
}

// --- Recordings ---

Done MatrixTransformer::record(Recorder& recorder, PipelineCache& pipelines, std::size_t scale,
                               const Zones& zones, std::size_t first, std::size_t last) const {
  const Scale& s = scales_[scale];
  Chain chain(recorder, pipelines);
  for (std::size_t block = first; block < last; ++block) {
    const Windows& w = s.windows[shifted_[block] ? 1 : 0];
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
    const BufferView& places = w.moves[after(block)];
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
  if (!profile.matrix_lanes)
    return refuse(RefusalCode::FeatureUnavailable, "GMFlow on matrix units: not on this card or driver");
  auto made = std::make_unique<MatrixTransformer>(context, profile.family);
  if (auto ok = made->take(context, memory, net, scales); !ok) return std::unexpected(ok.error());
  return made;
}

}  // namespace kirari::gpu::vk
