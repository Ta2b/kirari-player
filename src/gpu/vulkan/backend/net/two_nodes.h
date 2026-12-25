// The kernels that compute the node before their own as well (net/conv_ends.h, net/relay_end.h). A duel times
// a node alone, and cannot judge them: the whole network does (tune/wave_choice.h). Internal to the lowering.
#pragma once

#include <cstddef>
#include <optional>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net::detail {

struct TwoNodes {
  KernelChoice choice;
  std::size_t before = 0;
};

// The one that takes this node, nothing if none does.
std::optional<TwoNodes> two_nodes(const lower::Graph& graph, lower::GraphIndex& nodes, std::size_t node,
                                  const Target& target);
bool of_two_nodes(const KernelChoice& choice);

}  // namespace kirari::gpu::vk::net::detail
