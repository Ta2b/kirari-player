// The two kernels of SPAN's blocks whose weights stay in the registers of a whole unit of a GeForce: "relay",
// the 3 × 3 from C to C channels (net_conv_relay.comp), 24 products for eight pixels instead of 72, whose
// subgroups take turns at the matrix units and at the memory, and "block_end", the 1 × 1 with the gate that
// ends a block (net_conv_block_end.comp). A dispatch has one group per unit of the card, which reads its
// weights once and goes through its share of the image: it suits large layers. Both compute any rows of their
// output, so that the layers of a block may run in waves (net/waves.h). Internal to the lowering
// (net/lower_conv.cpp, net/lower.cpp).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kRelay = "relay";
inline constexpr std::string_view kBlockEnd = "block_end";

// The channels that these kernels are compiled for.
inline constexpr std::array<std::uint32_t, 2> kRelayChannels{64, 48};
// Of net_conv_relay.comp, at 64 channels; and the group of both kernels, eight subgroups of 32.
inline constexpr std::uint32_t kRelaySharedBytes = 44288;
inline constexpr std::uint32_t kRelayInvocations = 256;

// The layer that one of them computes: from so many channels to as many, on an image of this size.
struct RelayLayer {
  std::uint32_t channels = 0;
  std::uint32_t height = 0;
  std::uint32_t width = 0;
};

// The node as such a layer, nothing if it is not one: Target::relay, one image in float16 and Nhwc16 on both
// sides, read as it is (ConvAttrs::in_slope of 1), constant weights, output of the size of the input.
// relay_layer: 3 × 3 with stride and dilation 1, alone or with a Relu. block_end_layer: 1 × 1 with SPAN's
// gate (Epilogue::gate) and a Tanh.
std::optional<RelayLayer> relay_layer(const lower::Graph& graph, const lower::Node& node,
                                      const Target& target);
std::optional<RelayLayer> block_end_layer(const lower::Graph& graph, const lower::Node& node,
                                          const Target& target);

// The candidate of the node, added to out if it has one: without settings.
void add_relay_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                          std::vector<KernelChoice>& out);

// ONNX weights [C][C][3][3] transformed, rounded once to float16: [subgroup][product][lane], sixteen bytes
// each, in the order of the registers of a lane (LANE_HOLD of net_matrix_lanes.glsl).
std::vector<std::byte> relay_weights(const lower::Tensor& w);
// ONNX weights [C][C][1][1] of a block end: [product][lane], likewise; and its bias, by output matrix, then
// by lane.
std::vector<std::byte> block_end_weights(const lower::Tensor& w);
std::vector<std::byte> block_end_bias(const lower::Tensor* b, std::uint32_t channels);

}  // namespace kirari::gpu::vk::net::detail
