// The last 3 × 3 of a block of SPAN and the 1 × 1 with the gate that ends it, in one dispatch, for the cards
// that keep the weights of the blocks in the registers of a whole unit (net/conv_relay.h, whose "relay" and
// "block_end" they are otherwise): what passes from one to the other stays in the shared memory of a group
// (net_relay_gate.glsl). 48 channels: with 64, the registers have no room for the weights of both. Internal
// to the lowering (net/lower.cpp).
#pragma once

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

inline constexpr std::string_view kRelayEnd = "relay_end";

struct RelayEnd {
  RelayLayer size;
  std::size_t before = 0;  // the 3 × 3
};

// The 1 × 1 as the end of such a pair, nothing if it is not one: a block end (block_end_layer) and the only
// reader of a relay layer without activation (relay_layer).
std::optional<RelayEnd> relay_end_layer(const lower::Graph& graph, lower::GraphIndex& nodes, std::size_t node,
                                        const Target& target);

// The weights of both nodes, relay_weights then [sixteen of inputs][sixteen of outputs][lane], sixteen bytes
// each; the bias of both, by output channel.
std::vector<std::byte> relay_end_weights(const lower::Tensor& square, const lower::Tensor& point);
std::vector<std::byte> relay_end_bias(const lower::Tensor* square, const lower::Tensor* point,
                                      std::uint32_t channels);

}  // namespace kirari::gpu::vk::net::detail
