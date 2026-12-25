// The kernels that compute two nodes; the contract is in two_nodes.h.
#include "gpu/vulkan/backend/net/two_nodes.h"

#include <cstddef>
#include <format>
#include <optional>
#include <string>

#include "gpu/vulkan/backend/net/conv_ends.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/relay_end.h"

namespace kirari::gpu::vk::net {
namespace detail {

std::optional<TwoNodes> two_nodes(const lower::Graph& graph, lower::GraphIndex& nodes, std::size_t node,
                                  const Target& target) {
  if (const auto layer = ends_layer(graph, nodes, node, target))
    return TwoNodes{.choice = ends_choice(*layer, node), .before = layer->before};
  if (const auto layer = relay_end_layer(graph, nodes, node, target))
    return TwoNodes{.choice = {.variant = std::string(kRelayEnd), .tuning = {}}, .before = layer->before};
  return std::nullopt;
}

bool of_two_nodes(const KernelChoice& choice) {
  return ends_kernel(choice) || choice.variant == kRelayEnd;
}

}  // namespace detail

std::expected<void, Refusal> Lowerer::take_two_nodes(std::span<const KernelChoice> choices) {
  lower::GraphIndex nodes(graph_);
  for (std::size_t k = 0; k < choices.size(); ++k) {
    if (!detail::of_two_nodes(choices[k])) continue;
    const lower::Node& n = graph_.nodes[k];
    const auto taken = detail::two_nodes(graph_, nodes, k, target_);
    if (!taken || taken->choice != choices[k])
      return detail::refuse_node(RefusalCode::FeatureUnavailable, n,
                                 std::format("{} unavailable for this node", choices[k].variant));
    absorbed_.resize(graph_.nodes.size(), false);
    absorbed_[taken->before] = true;
    // What a Concat would have joined is read where each layer writes it.
    const lower::TensorId between = n.inputs[lower::kConvX];
    for (lower::Alias& alias : aliases_)
      if (alias.parent == between) alias = {};
    program_.together.push_back({.first = taken->before, .last = k, .elsewhere = {between}});
  }
  return {};
}

}  // namespace kirari::gpu::vk::net
