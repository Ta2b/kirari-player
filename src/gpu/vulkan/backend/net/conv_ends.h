// The linear layers at both ends of SPAN's blocks, for the cards that keep the weights of the blocks in the
// registers of a whole unit (net/conv_relay.h); so do these two (net_conv_ends.comp). "from_image" is the 3 ×
// 3 that opens the network, "joined" the 1 × 1 that closes it, over the output of the first one and three
// others. Both read the image itself, and compute what the node before them prepares, the SpaceToDepth or the
// Concat: as the opening is linear, its share of the closing is again a 3 × 3 of the image, which is four to
// five times smaller than its output. They compute any rows of their output, like the layers of the blocks,
// whose waves they may join (net/waves.h).
//
// A duel times a node alone, and cannot judge them: the whole network does (tune/wave_choice.h). Internal to
// the lowering (net/lower.cpp).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/conv_relay.h"
#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kFromImage = "from_image";
inline constexpr std::string_view kJoined = "joined";

struct EndsLayer {
  RelayLayer size;          // of the output
  std::size_t before = 0;   // the node that the kernel computes as well
  std::size_t opening = 0;  // the 3 × 3 of the image: this node, or the one that "joined" reads
  lower::TensorId image = lower::kNoTensor;  // an input of the graph: three planes, 2 × 2 values for a pixel
  lower::BlockMode mode = lower::BlockMode::Dcr;  // the order in which the SpaceToDepth gives these values
  std::array<std::uint32_t, 4>
      ranks{};  // "joined": among the inputs of the Concat, the opening then the others
};

// The node as such a layer, nothing if it is not one: Target::relay or ends_by_columns, constant weights,
// everything in float16, no other reader of what the node before it prepares. nodes: the index of the graph.
std::optional<EndsLayer> ends_layer(const lower::Graph& graph, lower::GraphIndex& nodes, std::size_t node,
                                    const Target& target);

// Whether the target computes these layers by columns (net_conv_ends_columns.comp): a card whose lanes hold
// half a column of a matrix, without Target::relay.
bool ends_by_columns(const Target& target);

// Its kernel.
KernelChoice ends_choice(const EndsLayer& layer, std::size_t node);
bool ends_kernel(const KernelChoice& choice);

// The weights of a node as such a layer, [part of the outputs][step][sixteen of outputs][lane], sixteen bytes
// each, and its bias in float32, [part][sixteen of outputs][lane / 4][2]: the steps of net_conv_ends.comp,
// sixteen inputs each.
struct EndsWeights {
  std::vector<std::byte> weights;
  std::vector<std::byte> bias;
};
EndsWeights ends_weights(const lower::Graph& graph, std::size_t node, const EndsLayer& layer);
// The same for net_conv_ends_columns.comp: tiles of 16 × 16 by rows of outputs, [sixteen of outputs][step].
EndsWeights ends_columns_weights(const lower::Graph& graph, std::size_t node, const EndsLayer& layer);

}  // namespace kirari::gpu::vk::net::detail
