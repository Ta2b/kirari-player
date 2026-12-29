// The wino_resident variants of a float16 Conv: 3 × 3 of stride 1 by Winograd F(2 × 2, 3 × 3), whose
// transformed weights stay in the registers of the subgroups of a group (net_conv_resident_wino_f16.comp), on
// cooperative matrices of 16 × 16 × 16 with float sums: 16 products for four pixels instead of 36, for the
// layers whose products count more than what surrounds them. The columns of the input and the transformed
// weights round in float16 before the products, the sums of the points after them: a loss to announce, like
// that of the cN_wino variants in float sums (net/conv_cn_wino.h). Internal to the lowering.
#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kResidentWino = "wino_resident";
inline constexpr std::string_view kResidentWinoAcc16 = "wino_resident_acc16";  // float16 sums

// How a group shares the Conv between its subgroups of 32: four per part, one for each point of the rows.
struct ResidentWinoShape {
  std::uint32_t cin = 0;
  std::uint32_t cout = 0;
  std::uint32_t outs = 1;    // tiles of 16 output channels of a group
  std::uint32_t parts = 1;   // subgroups that share the input channels of a point
  std::uint32_t chunk = 1;   // tiles of 16 input channels of a step, a multiple of parts
  std::uint32_t groups = 1;  // that share the image, for the same output channels

  std::uint32_t in_tiles() const { return (cin + 15) / 16; }
  std::uint32_t out_tiles() const { return (cout + 15) / 16; }
  std::uint32_t subgroups() const { return 4 * parts; }
  std::uint32_t splits() const { return out_tiles() / outs; }
  // Tiles of weights of a subgroup.
  std::uint32_t held() const { return 4 * in_tiles() / parts * outs; }
  // Whether the tiles divide, and whether the invocations of a group take the columns of a step at once, one
  // for eight channels of each.
  bool whole() const {
    return outs > 0 && parts > 0 && chunk > 0 && out_tiles() % outs == 0 && in_tiles() % chunk == 0 &&
           chunk % parts == 0 && chunk <= 2 * parts;
  }
  std::uint32_t shared_bytes() const;
};

// Whether the variant can compute the node: 3 × 3 of stride 1 and border 1 without groups nor dilation,
// constant weights, whole tiles of channels in and out, float16 in Nhwc16, an activation without a parameter
// per channel, and no fused gate nor DepthToSpace.
// A window of 3 × 3, stride and dilation 1, border 1.
bool centred_3x3(const Window& win);
bool resident_wino_suits(const lower::Graph& graph, const lower::Node& node);

// The settings of the variant for a node that it suits: {outs, parts, chunk, groups, weights in columns};
// nothing if the card cannot hold it.
std::optional<KernelChoice> resident_wino_choice(const lower::Graph& graph, const lower::Node& node,
                                                 const Target& target);

}  // namespace kirari::gpu::vk::net::detail
