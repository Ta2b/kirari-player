// The held_sums variant of a float16 3 × 3 Conv of stride 1 or 2 (net_conv_held_sums_f16.comp), for small
// images and many layers in a row, those of the interpolation networks: most of the subgroups of a group
// multiply and keep the sums of a few rows in their registers from the first inputs to the last, the others
// bring the image to shared memory, and the weights go through the registers a step ahead. Weights held
// instead (matrix_resident) are all awaited before the first product: a quarter of such a layer. On
// cooperative matrices of 16 × 16 × 16 whose lanes hold what device/matrix_lanes.h says
// (Target::matrix_lanes). The products of a row of taps, or of a step, add up in float16, over 144 inputs
// in the cuts below, everything after that is in float: no precision of its own to announce. Internal to the
// lowering (net/lower_conv.cpp, net/lower.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kHeldSums = "held_sums";

// The Conv, then how a group shares it between its subgroups of 32.
struct HeldSumsShape {
  std::uint32_t cin = 0;  // filled up to a multiple of 16
  std::uint32_t cout = 0;
  std::uint32_t stride = 1;
  std::uint32_t height = 0;  // of the output
  std::uint32_t rows = 0;    // of the output, over its strips of 16 columns and its images
  std::uint32_t shares = 1;  // tiles of 16 output channels of a group
  std::uint32_t slots = 2;   // of a step of the input in shared memory, 2 to 8
  std::uint32_t team = 1;    // movers that bring a step together
  std::uint32_t movers = 1;  // the subgroups that do not multiply, a multiple of team
  std::uint32_t depth = 1;   // of a step, in sixteens of input channels
  // That share the rows, for the same output channels; 0: the card does not hold it.
  std::uint32_t groups = 0;

  std::uint32_t subgroups() const { return (4 * shares) + movers; }
  // Rows of a group, at most.
  std::uint32_t group_rows() const { return (rows + groups - 1) / groups; }
  // Dispatches side by side of the groups that share the rows: one per share of the output channels.
  std::uint32_t splits() const { return cout / 16 / shares; }
  std::uint32_t shared_bytes() const;
};

// How the groups share this Conv, its best cut on an L4, for a card of this many units.
HeldSumsShape held_sums_cut(HeldSumsShape shape, std::uint32_t units, const Target& target);

// The settings of the variant for a node of this shape: {shares, slots, team, movers, depth, groups}; nothing
// if it does not suit the node or the card.
std::optional<KernelChoice> held_sums_choice(const lower::Graph& graph, const lower::Node& node,
                                             const Target& target);
void add_held_sums_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                              std::vector<KernelChoice>& out);

// The weights in the order of the kernel, in float16.
std::vector<std::byte> held_sums_weights(const lower::Tensor& weights);

}  // namespace kirari::gpu::vk::net::detail
