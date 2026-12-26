// The IFNet of GMFSS Fortuna Union on the Vulkan backend (kernels/spec/gmfss.h): the networks of its four
// blocks, each a NetEngine, and the kernels that join them (nets/gmfss/ifnet_kernels.h), from the two half
// images and the instant to the image that the GridNet of the fusion reads.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "core/types.h"
#include "gpu/vulkan/backend/backend.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/nets/entry.h"
#include "gpu/vulkan/backend/nets/gmfss/ifnet_kernels.h"
#include "gpu/vulkan/backend/nets/kernel_weights.h"
#include "gpu/vulkan/backend/nets/rife/ends.h"
#include "gpu/vulkan/backend/nets/rife/held.h"
#include "gpu/vulkan/backend/sched/queue.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/spec/gmfss.h"
#include "lower/ir.h"

namespace kirari::gpu::vk {

// The layers of the blocks that our kernels make on a device; the networks are built without them.
enum class IfnetLayers : std::uint8_t {
  None,
  Last,          // the cards whose registers hold the weights (nets/rife/held.h)
  FirstAndLast,  // cooperative matrices
};
IfnetLayers ifnet_layers(const net::Target& target);
// How the network of a block is then built.
void ask_ifnet_block(net::BuildRequest& request, IfnetLayers ours);

class GmfssIfnet {
 public:
  static constexpr std::size_t kBlocks = kernels::kGmfssIfnetBlocks;

  // A block: its network, and its layers that our kernels make.
  struct Block {
    std::unique_ptr<VulkanEngine> network;
    std::optional<net::ConvHead> first;
    std::optional<net::ConvTail> last;
  };
  // Those of ifnet_layers, read in the graph of a block. Refused: those of net::read_head and
  // net::read_tail.
  static std::expected<Block, Refusal> read_block(std::unique_ptr<VulkanEngine> network,
                                                  const lower::Graph& graph, IfnetLayers ours);

  // For half images of height × width. time: the instant, a half; image: what it makes, in planes. Refused:
  // InputMismatch (a network of other shapes, a layer missing), those of the allocations.
  static std::expected<std::unique_ptr<GmfssIfnet>, Refusal> create(
      VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const net::Target& target,
      int height, int width, std::array<Block, kBlocks> blocks, const BufferView& time,
      const BufferView& image);

  // Makes the recordings that every image replays; while the pipelines are rehearsed, takes note of theirs.
  Done record();
  // The texels of the half images a and b, in planes: a recording of the caller's, before submit.
  Done record_images(Recorder& recorder, const BufferView& a, const BufferView& b) const {
    return record_ifnet_texels(pipelines_, recorder, textures_, a, b);
  }
  Done submit(BackendQueue& queue);

 private:
  struct Layer {
    std::unique_ptr<VulkanEngine> network;
    bool by_pixel = false;  // its input
    TakenWeights first;     // nothing: the network has this layer
    EntryCut first_cut;
    TakenWeights last;  // likewise
    RifeEndCut last_cut;
    std::optional<RifeHeldEndCut> held;
    BufferView in;  // what the network reads, and leaves
    BufferView out;
  };

  GmfssIfnet(VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, IfnetTextures textures,
             const BufferView& time, const BufferView& image)
      : context_(context),
        memory_(memory),
        pipelines_(pipelines),
        textures_(std::move(textures)),
        time_(time),
        image_(image) {}
  Done take(const net::Target& target, std::array<Block, kBlocks> blocks);
  Done take_layers(Layer& layer, int k, const Block& block, const net::Target& target);
  Done allocate();
  // The input of block k, or what replaces it; what block k found.
  Done record_entry(Recorder& recorder, int k) const;
  Done record_found(Recorder& recorder, int k) const;

  VkContext& context_;
  MemoryAllocator& memory_;
  PipelineCache& pipelines_;
  IfnetTextures textures_;
  BufferView time_;
  BufferView image_;
  std::array<Layer, kBlocks> layers_;
  std::optional<Buffer> work_;
  // Before each block, then after the last one.
  std::array<std::unique_ptr<Recording>, kBlocks + 1> between_;
};

}  // namespace kirari::gpu::vk
