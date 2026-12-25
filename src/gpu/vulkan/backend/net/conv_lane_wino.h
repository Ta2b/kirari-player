// The lane_wino variants of a float16 3 × 3 Conv with stride 1: Winograd F(4×4) or F(4×2), 36 products for 16
// pixels or 24 for 8 instead of 9 each, each lane of a subgroup with a tile of its own
// (net_conv_lane_wino.glsl). For cards without cooperative matrices whose lanes share registers
// (Target::lane_wino): a weight is read once for them all. "lane_wino": float16 pairs in float sums;
// "lane_wino_f16p": packed float16 products and short float16 sums, reduced precision (tune/autotune.h,
// low_precision). Either computes SPAN's end-of-block gate too (net/conv_gate.h). Internal to the lowering
// (net/lower_conv.cpp, net/lower.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kLaneWino = "lane_wino";
inline constexpr std::string_view kLaneWinoPacked = "lane_wino_f16p";

// What a group computes: a tile per lane, in rows of 16, for every output channel, outs per subgroup. The
// counts are those of net_conv_lane_wino.glsl.
struct LaneWinoShape {
  std::uint32_t cin = 0;
  std::uint32_t cout = 0;     // before a fused DepthToSpace
  std::uint32_t columns = 4;  // output columns of a tile, 2 or 4
  std::uint32_t lanes = 32;   // of a subgroup: 16, 32 or 64
  std::uint32_t outs = 8;     // output channels of a lane: 4, 8 or 16
  std::uint32_t parts = 1;    // parts of the input channels, that shared memory holds in turn

  std::uint32_t in_packs() const;   // packs of eight channels, an even number of them
  std::uint32_t out_packs() const;  // likewise
  std::uint32_t subgroups() const;
  std::uint32_t invocations() const;
  // The transformed input of a third of the points for a part; with the gate, or a row of its outputs v.
  std::uint32_t shared_bytes(bool gate = false) const;
};

// The shape of the node with the settings of shape (columns to parts), nothing if the variant does not suit
// it: the layer (net/wino_conv.h), the subgroup size, a group within the limits of the device.
std::optional<LaneWinoShape> lane_wino_shape(const lower::Graph& graph, const lower::Node& node,
                                             const Target& target, LaneWinoShape shape);

// The candidates, added to out, the usually best one first: tuning {output columns of a tile, lanes, output
// channels of a lane, parts of the input channels}. Float sums under Target::f16_dot2, tiles of four columns;
// packed float16 products with float16 compute, tiles of two.
void add_lane_wino_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                              std::vector<KernelChoice>& out);

// ONNX weights [cout][cin][3][3] at the points of the tiles (net/wino_conv.h), then those of SPAN's gate,
// w1, [cout][cout][1][1] (nullptr without it), in the kernel's order of use: point, pack of eight input
// channels, subgroup, then the pairs of a lane, by input channels and outputs (packed: two outputs of an
// input; otherwise two inputs of an output).
std::vector<std::byte> lane_wino_weights(const lower::Tensor& w, const lower::Tensor* w1,
                                         const LaneWinoShape& shape, bool packed);

}  // namespace kirari::gpu::vk::net::detail
