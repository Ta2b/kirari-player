#include "gpu/vulkan/backend/nets/gmfss/ifnet.h"

#include <algorithm>
#include <cstddef>
#include <format>
#include <span>

#include "gpu/vulkan/backend/nets/gmfss/pieces.h"
#include "gpu/vulkan/backend/nets/rife/fused_engine.h"
#include "kernels/spec/rife_fused.h"
#include "lower/graph.h"

namespace kirari::gpu::vk {
namespace {

constexpr std::int64_t kByPixel = 16;  // channels of an input by pixel
constexpr std::int64_t kPhases = 16;   // pixels of the input of a block, for one of its features

// The shapes that the network of a block reads and leaves.
struct Shapes {
  lower::Dims in;
  lower::Dims out;
};

Shapes shapes_of(int k, int height, int width, const GmfssIfnet::Block& block) {
  const std::int64_t reduce = kernels::gmfss_ifnet_reduce(k);
  const std::int64_t h = height / reduce, w = width / reduce;
  Shapes shapes{.in = {1, kernels::gmfss_ifnet_inputs(k), h, w},
                .out = {1, kPhases * kIfnetPhaseGroup, h / 4, w / 4}};
  if (block.first) shapes.in = {1, block.first->out_channels, h / 2, w / 2};
  if (block.last) shapes.out = {1, block.last->in_channels, h / 4, w / 4};
  return shapes;
}

VkDeviceSize half_bytes(const lower::Dims& dims) {
  VkDeviceSize bytes = sizeof(std::uint16_t);
  for (const std::int64_t d : dims) bytes *= static_cast<VkDeviceSize>(d);
  return bytes;
}

// The network has one input and one output, in FP16, of these shapes, and leaves the latter by pixel.
Done check_block(const lower::Graph& graph, int k, const Shapes& want) {
  const auto is = [&](const std::vector<lower::TensorId>& ids, const lower::Dims& dims) {
    return ids.size() == 1 && graph.tensors[ids[0]].type == lower::DataType::F16 &&
           graph.tensors[ids[0]].dims == dims;
  };
  if (is(graph.inputs, want.in) && is(graph.outputs, want.out) && gmfss_by_pixel(graph, graph.outputs[0]))
    return {};
  return refuse(RefusalCode::InputMismatch,
                std::format("GMFSS's IFNet: block {}: {} → {} by pixel expected", k,
                            lower::format_dims(want.in), lower::format_dims(want.out)));
}

}  // namespace

// --- The networks of the blocks ---

IfnetLayers ifnet_layers(const net::Target& target) {
  if (fused_glue_matrix_subgroup(target) != 0) return IfnetLayers::FirstAndLast;
  return rife_holds_weights(target) ? IfnetLayers::Last : IfnetLayers::None;
}

void ask_ifnet_block(net::BuildRequest& request, IfnetLayers ours) {
  request.nhwc_input = true;
  request.head_dropped = ours == IfnetLayers::FirstAndLast;
  if (ours == IfnetLayers::None) {
    request.output_channels = kernels::kGmfssIfnetRead;
    request.output_phase_group = kIfnetPhaseGroup;
  } else {
    request.tail_dropped = true;
    request.nhwc_output = true;
  }
}

std::expected<GmfssIfnet::Block, Refusal> GmfssIfnet::read_block(std::unique_ptr<VulkanEngine> network,
                                                                 const lower::Graph& graph,
                                                                 IfnetLayers ours) {
  Block block{.network = std::move(network), .first = {}, .last = {}};
  if (ours == IfnetLayers::FirstAndLast) {
    auto first = net::read_head(graph);
    if (!first) return std::unexpected(std::move(first.error()));
    block.first = std::move(*first);
  }
  if (ours != IfnetLayers::None) {
    auto last = net::read_tail(graph, kernels::kGmfssIfnetRead);
    if (!last) return std::unexpected(std::move(last.error()));
    block.last = std::move(*last);
  }
  return block;
}

// --- Creation ---

std::expected<std::unique_ptr<GmfssIfnet>, Refusal> GmfssIfnet::create(
    VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const net::Target& target,
    int height, int width, std::array<Block, kBlocks> blocks, const BufferView& time,
    const BufferView& image) {
  auto textures = IfnetTextures::create(context, memory, height, width);
  if (!textures) return std::unexpected(textures.error());
  std::unique_ptr<GmfssIfnet> made(
      new GmfssIfnet(context, memory, pipelines, std::move(*textures), time, image));
  if (auto ok = made->take(target, std::move(blocks)); !ok) return std::unexpected(ok.error());
  if (auto ok = made->allocate(); !ok) return std::unexpected(ok.error());
  return made;
}

Done GmfssIfnet::take(const net::Target& target, std::array<Block, kBlocks> blocks) {
  for (std::size_t i = 0; i < kBlocks; ++i) {
    const int k = static_cast<int>(i);
    const lower::Graph& graph = blocks[i].network->net().graph();
    const Shapes shapes = shapes_of(k, textures_.height(), textures_.width(), blocks[i]);
    if (auto ok = check_block(graph, k, shapes); !ok) return ok;
    Layer& layer = layers_[i];
    if (auto ok = take_layers(layer, k, blocks[i], target); !ok) return ok;
    layer.network = std::move(blocks[i].network);
    layer.by_pixel = gmfss_by_pixel(graph, graph.inputs[0]);
    if (blocks[i].first && !layer.by_pixel)
      return refuse(RefusalCode::InputMismatch, std::format("GMFSS's IFNet: block {} reads planes", k));
    lower::Dims in = shapes.in;
    if (layer.by_pixel) in[1] = (in[1] + kByPixel - 1) / kByPixel * kByPixel;
    layer.in.size = half_bytes(in);
    layer.out.size = half_bytes(shapes.out);
  }
  return {};
}

Done GmfssIfnet::take_layers(Layer& layer, int k, const Block& block, const net::Target& target) {
  const auto keep = [&](TakenWeights& taken, const std::expected<KernelWeights, Refusal>& host,
                        int channels) -> Done {
    auto weights = take_weights(context_, memory_, host, channels);
    if (!weights) return std::unexpected(std::move(weights.error()));
    taken = std::move(*weights);
    return {};
  };
  if (block.first) {
    const int channels = block.first->out_channels;
    layer.first_cut = ifnet_entry_cut(target, k, channels);
    if (auto ok =
            keep(layer.first, ifnet_entry_weights(*block.first, layer.first_cut.weights_columns), channels);
        !ok)
      return ok;
  }
  if (!block.last) return {};
  const int channels = block.last->in_channels;
  if (block.first) {
    layer.last_cut = rife_end_cut(target, channels, true);
    return keep(layer.last, rife_end_weights(*block.last, true, layer.last_cut.weights_columns), channels);
  }
  layer.held = rife_held_end_cut(target, channels);
  if (!layer.held)
    return refuse(RefusalCode::InputMismatch, std::format("GMFSS's IFNet: last layer of block {}", k));
  return keep(layer.last, rife_held_end_weights(*block.last), channels);
}

Done GmfssIfnet::allocate() {
  // One after the other, the blocks use the same memory: their inputs, then what they leave.
  VkDeviceSize in = 0, out = 0;
  for (const Layer& layer : layers_) {
    in = std::max(in, layer.in.size);
    out = std::max(out, layer.out.size);
  }
  in = kernels::fused_align(in);
  auto work = Buffer::create(context_, memory_, in + out, MemoryUse::Device);
  if (!work) return std::unexpected(std::move(work.error()));
  work_.emplace(std::move(*work));
  for (Layer& layer : layers_) {
    layer.in.buffer = layer.out.buffer = work_->handle();
    layer.out.offset = in;
  }
  return {};
}

// --- What an image replays ---

Done GmfssIfnet::record_entry(Recorder& recorder, int k) const {
  const Layer& layer = layers_[static_cast<std::size_t>(k)];
  if (layer.first.buffer)
    return record_ifnet_entry_matrix(pipelines_, recorder, textures_, k, time_, layer.first, layer.in,
                                     layer.first_cut);
  return record_ifnet_entry(pipelines_, recorder, textures_, k, time_, layer.in, layer.by_pixel);
}

Done GmfssIfnet::record_found(Recorder& recorder, int k) const {
  const Layer& layer = layers_[static_cast<std::size_t>(k)];
  if (!layer.last.buffer) return record_ifnet_found(pipelines_, recorder, textures_, k, layer.out);
  if (layer.held)
    return record_ifnet_found_held(pipelines_, recorder, textures_, k, layer.out, layer.last, *layer.held);
  return record_ifnet_found_matrix(pipelines_, recorder, textures_, k, layer.out, layer.last, layer.last_cut);
}

Done GmfssIfnet::record() {
  for (std::size_t i = 0; i <= kBlocks; ++i) {
    const int k = static_cast<int>(i);
    auto made = gmfss_recording(context_, memory_, [&](Recorder& r) -> Done {
      if (k > 0)
        if (auto ok = record_found(r, k - 1); !ok) return ok;
      return i < kBlocks ? record_entry(r, k) : record_ifnet_image(pipelines_, r, textures_, image_);
    });
    if (!made) return std::unexpected(std::move(made.error()));
    between_[i] = std::move(*made);
  }
  return {};
}

Done GmfssIfnet::submit(BackendQueue& queue) {
  for (std::size_t i = 0; i < kBlocks; ++i) {
    if (auto ok = queue.submit(*between_[i]); !ok) return ok;
    Layer& layer = layers_[i];
    auto network = layer.network->net().recording(std::span(&layer.in, 1), std::span(&layer.out, 1));
    if (!network) return std::unexpected(network.error());
    if (auto ok = queue.submit(**network); !ok) return ok;
  }
  return queue.submit(*between_[kBlocks]);
}

}  // namespace kirari::gpu::vk
