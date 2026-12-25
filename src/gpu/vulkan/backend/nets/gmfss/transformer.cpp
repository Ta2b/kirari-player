#include "gpu/vulkan/backend/nets/gmfss/transformer.h"

#include <array>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

#include "gpu/vulkan/backend/nets/gmfss/chain.h"
#include "gpu/vulkan/backend/nets/gmfss/flow_weights.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"

namespace kirari::gpu::vk {
namespace {

using gmflow::Chain;
using gmflow::flag;

struct AttentionPush {
  std::uint32_t width;
  std::uint32_t plane;
  std::uint32_t images;
  std::uint32_t further;
  float epsilon;
};
struct MlpPush {
  std::uint32_t count;
  std::uint32_t hidden;
  float epsilon;
};

class PortableTransformer final : public GmflowTransformer {
 public:
  static std::expected<std::unique_ptr<GmflowTransformer>, Refusal> create(VkContext& context,
                                                                           MemoryAllocator& memory,
                                                                           const GmflowNet& net,
                                                                           const GmflowScales& sizes) {
    auto made = std::make_unique<PortableTransformer>();
    gmflow::Gathered all;
    const auto& [attention, mlp, propagation] = net;
    for (std::size_t layer = 0; layer < made->attention_.size(); ++layer) {
      all.add(made->attention_[layer], gmflow::attention_weights(attention.layers[layer], attention.scale));
      made->shifted_[layer] = attention.layers[layer].shifted;
    }
    made->attention_epsilon_ = attention.epsilon;
    made->hidden_ = static_cast<std::uint32_t>(mlp.hidden);
    for (std::size_t block = 0; block < made->mlp_.size(); ++block) {
      all.add(made->mlp_[block], gmflow::mlp_weights(mlp.layers[block], mlp.hidden));
      made->mlp_epsilon_[block] = mlp.layers[block].epsilon;
    }
    for (std::size_t s = 0; s < sizes.size(); ++s) {
      const GmflowScale& size = sizes[s];
      Scale& scale = made->scales_[s];
      scale.width = static_cast<std::uint32_t>(size.width);
      scale.plane = static_cast<std::uint32_t>(size.plane());
      scale.images = static_cast<std::uint32_t>(size.images);
      for (std::size_t shifted = 0; shifted < 2; ++shifted) {
        const std::vector<std::uint32_t> jobs =
            gmflow::attention_jobs(size.height, size.width, size.splits, shifted != 0);
        scale.groups[shifted] = static_cast<std::uint32_t>(jobs.size() / 4);
        all.add(scale.jobs[shifted], jobs);
      }
      std::vector<std::uint32_t> places(scale.plane);
      std::iota(places.begin(), places.end(), 0U);
      all.add(scale.places, places);
    }
    auto constants = all.place(context, memory);
    if (!constants) return std::unexpected(std::move(constants.error()));
    made->constants_.emplace(std::move(*constants));
    return made;
  }

  Room room(std::size_t scale) const override {
    const Scale& s = scales_[scale];
    return {.tokens = VkDeviceSize{s.images} * s.plane * gmflow::kTokenBytes};
  }

  Entry entry(std::size_t scale) const override {
    return {.places = scales_[scale].places, .stride = scales_[scale].plane};
  }

  Done record(Recorder& recorder, PipelineCache& pipelines, std::size_t scale, const Zones& zones,
              std::size_t first, std::size_t last) const override {
    const Scale& s = scales_[scale];
    Chain chain(recorder, pipelines);
    for (std::size_t block = first; block < last; ++block) {
      const auto attention = [&](std::size_t layer, const BufferView& queries, const BufferView& to,
                                 bool cross) {
        const std::size_t windows = shifted_[layer] ? 1 : 0;
        chain.run("gmflow_attention", flag(!cross),
                  std::array{queries, zones.tokens, to, attention_[layer], s.jobs[windows]},
                  AttentionPush{.width = s.width,
                                .plane = s.plane,
                                .images = s.images,
                                .further = cross ? s.images / 2 : 0,
                                .epsilon = attention_epsilon_},
                  {s.groups[windows], s.images, 1});
      };
      attention(2 * block, zones.tokens, zones.turned, false);
      attention(2 * block + 1, zones.turned, zones.message, true);
      const std::uint32_t count = s.images * s.plane;
      chain.run("gmflow_mlp", std::array{zones.turned, zones.message, zones.tokens, mlp_[block]},
                MlpPush{.count = count, .hidden = hidden_, .epsilon = mlp_epsilon_[block]},
                {detail::groups_for(count, 64), 1, 1});
    }
    return chain.done();
  }

 private:
  // What depends on the size of a scale; the windows, plain then shifted.
  struct Scale {
    std::uint32_t width = 0;
    std::uint32_t plane = 0;
    std::uint32_t images = 0;
    BufferView places;
    std::array<BufferView, 2> jobs;
    std::array<std::uint32_t, 2> groups{};
  };

  std::array<Scale, std::tuple_size_v<GmflowScales>> scales_;
  std::array<BufferView, onnx::kGmflowLayers> attention_;
  std::array<bool, onnx::kGmflowLayers> shifted_{};
  std::array<BufferView, onnx::kGmflowBlocks> mlp_;
  std::uint32_t hidden_ = 0;
  float attention_epsilon_ = 0.F;
  std::array<float, onnx::kGmflowBlocks> mlp_epsilon_{};
  std::optional<Buffer> constants_;
};

}  // namespace

std::expected<std::unique_ptr<GmflowTransformer>, Refusal> portable_transformer(VkContext& context,
                                                                                MemoryAllocator& memory,
                                                                                const GmflowNet& net,
                                                                                const GmflowScales& scales) {
  return PortableTransformer::create(context, memory, net, scales);
}

EntryPush entry_push(const GmflowScale& scale, const GmflowTransformer::Entry& entry) {
  return {.width = static_cast<std::uint32_t>(scale.width),
          .height = static_cast<std::uint32_t>(scale.height),
          .window_width = static_cast<std::uint32_t>(scale.width / scale.splits),
          .window_height = static_cast<std::uint32_t>(scale.height / scale.splits),
          .stride = entry.stride};
}

Done record_entry(Recorder& recorder, PipelineCache& pipelines, const GmflowScale& scale,
                  const GmflowTransformer::Entry& entry, const BufferView& planes,
                  const BufferView& positions, const BufferView& tokens) {
  // Lines of a token by tokens, for each image.
  const Chain::Groups groups{1, detail::groups_for(static_cast<std::uint32_t>(scale.plane())),
                             static_cast<std::uint32_t>(scale.images)};
  Chain chain(recorder, pipelines);
  chain.run("gmflow_tokens", flag(true), std::array{planes, positions, tokens, entry.places},
            entry_push(scale, entry), groups);
  return chain.done();
}

}  // namespace kirari::gpu::vk
