// The matrix_resident variant of a float16 Conv: the 16 × 16 tiles of its weights stay in the registers of
// the subgroups of a group, which goes down its share of the rows one per step
// (net_conv_resident_matrix_f16.comp), on cooperative matrices of 16 × 16 × 16. "matrix_resident": float
// sums, the same products and sums as coopmat, in the same order of the taps, so no precision of its own to
// announce; "matrix_resident_acc16": float16 sums, reduced precision (tune/autotune.h, low_precision), twice
// as many products per cycle on a GeForce RTX 40. Internal to the lowering (net/lower_conv.cpp,
// net/lower.cpp).
#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kMatrixResident = "matrix_resident";
inline constexpr std::string_view kMatrixResidentAcc16 = "matrix_resident_acc16";

// The Conv, then how a group shares it between its subgroups of 32.
struct ResidentMatrixShape {
  std::uint32_t cin = 0;
  std::uint32_t cout = 0;  // before a fused DepthToSpace
  std::uint32_t kh = 1;
  std::uint32_t kw = 1;
  std::uint32_t sh = 1;
  std::uint32_t sw = 1;
  std::uint32_t tm = 1;       // tiles of 16 output columns of a subgroup
  std::uint32_t outs = 1;     // its tiles of 16 output channels
  std::uint32_t parts = 1;    // subgroups that share the input channels
  std::uint32_t shares = 1;   // subgroups that share the output channels of a group
  std::uint32_t columns = 1;  // subgroups side by side
  std::uint32_t groups = 1;   // that share the rows, for the same output channels

  std::uint32_t in_tiles() const { return (cin + 15) / 16; }
  std::uint32_t out_tiles() const { return (cout + 15) / 16; }
  // Tiles of weights of a subgroup, output rows an input row serves, output columns of a group.
  std::uint32_t held() const { return kh * kw * (in_tiles() / parts) * outs; }
  std::uint32_t live() const { return ((kh - 1) / sh) + 1; }
  std::uint32_t width() const { return columns * tm * 16; }
  std::uint32_t subgroups() const { return parts * shares * columns; }
  // Dispatches side by side of the groups that share the rows: one per share of the output channels.
  std::uint32_t splits() const { return out_tiles() / (shares * outs); }
  // 32-bit registers of an invocation that hold matrices all along: weights, sums, bias.
  std::uint32_t registers() const;
  // Shared memory of a group. own: with a place per subgroup for the outputs that no matrix writes.
  std::uint32_t shared_bytes() const;
};

// What a layer makes, and the card that makes it.
struct ResidentMatrixWork {
  std::uint32_t images = 1;
  std::uint32_t height = 0;  // of the output, before a fused DepthToSpace
  std::uint32_t width = 0;
  std::uint32_t units = 0;  // Target::compute_units
};
// How a group shares this Conv (cin to sw of shape), its best cut on an L4 for each layer of our networks; no
// groups where the card does not hold it.
ResidentMatrixShape resident_matrix_cut(ResidentMatrixShape shape, const ResidentMatrixWork& work,
                                        const Target& target);

// The settings of the variant for a node of this shape: {tm, outs, parts, shares, columns, groups, weights in
// columns}; nothing if it does not suit the node.
std::optional<KernelChoice> resident_matrix_choice(const lower::Graph& graph, const lower::Node& node,
                                                   const Target& target);

// The candidates of Target::matrix_resident, added to out: by Winograd first (net/conv_resident_wino.h), each
// in float16 sums, then in float.
void add_matrix_resident_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                                    std::vector<KernelChoice>& out);

}  // namespace kirari::gpu::vk::net::detail
