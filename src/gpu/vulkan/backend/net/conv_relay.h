// The two kernels whose weights stay in the registers of a whole unit of a GeForce: "relay", the 3 × 3 from
// 64 or 48 channels to as many (net_conv_relay.comp), 24 products for eight pixels instead of 72, whose
// subgroups take turns at the matrix units and at the memory, and "block_end", the 1 × 1 with the gate that
// ends a block of SPAN (net_conv_block_end.comp). A dispatch has one group per unit of the card, which reads
// its weights once and goes through its share of the image: it suits large layers. Both compute any rows of
// their output, so that the layers of a block may run in waves (net/waves.h). Internal to the lowering
// (net/lower_conv.cpp, net/lower.cpp).
//
// A 3 × 3 of several times 64 channels goes by slices of 64. Its inputs take a dispatch each, in turn: it
// adds to what those before it have left in the outputs, whose slices share the units, so that a unit reads
// the weights of one of them only.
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
inline constexpr std::uint32_t kRelaySharedBytes = 44352;
inline constexpr std::uint32_t kRelayInvocations = 256;

// The layer that one of them computes: from so many channels to so many, on an image of this size.
struct RelayLayer {
  std::uint32_t inputs = 0;
  std::uint32_t outputs = 0;
  std::uint32_t height = 0;
  std::uint32_t width = 0;
  // Its window in the 3 × 3 around the pixel of the output: the row and the column of its first tap.
  std::uint32_t top = 0;
  std::uint32_t left = 0;
  // Pixels that it writes for each of its own, on a side (DepthToSpace), and whether their channels are the
  // first index of its outputs (lower::BlockMode::Crd).
  std::uint32_t space = 1;
  bool channel_first = false;
  bool planes = false;  // those pixels, 4 × 4 of them, go to the three planes of an image
};

// The node as such a layer, nothing if it is not one: Target::relay, one image in float16 and Nhwc16 on both
// sides, constant weights, output of the size of the input. relay_layer: 3 × 3 with stride and dilation 1, or
// any part of it (a phase of a ConvTranspose), from 48 channels to 48 or between multiples of 64; a residual
// or a DepthToSpace of 2, a Relu or a LeakyRelu of the outputs, a LeakyRelu of the inputs
// (ConvAttrs::in_slope); or to planes, from 64 channels or 48, without anything on the outputs.
// block_end_layer: 1 × 1 with SPAN's gate (Epilogue::gate) and a Tanh.
std::optional<RelayLayer> relay_layer(const lower::Graph& graph, const lower::Node& node,
                                      const Target& target);
std::optional<RelayLayer> block_end_layer(const lower::Graph& graph, const lower::Node& node,
                                          const Target& target);

// Whether the window of a Conv is side × side, centred, with stride and dilation 1.
bool centred_window(const lower::Graph& graph, const lower::Node& node, std::uint32_t side);

// The candidate of the node, added to out if it has one: without settings.
void add_relay_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                          std::vector<KernelChoice>& out);

// So many channels of a layer on each side, from these ones on; those of the outputs in the order of their
// slices, pixel after pixel of a DepthToSpace, or plane after plane.
struct RelaySlice {
  std::uint32_t inputs = 0;
  std::uint32_t outputs = 0;
  std::uint32_t input = 0;
  std::uint32_t output = 0;
};
// The weights of a slice, from ONNX's [outputs][inputs][rows][columns] times a factor, transformed, rounded
// once to float16: [subgroup][product][lane], sixteen bytes each, in the order of the registers of a lane
// (LANE_HOLD of net_matrix_lanes.glsl).
std::vector<std::byte> relay_weights(const lower::Tensor& w, const RelayLayer& layer, const RelaySlice& slice,
                                     double factor);
// The output channel that the sums have at row of the matrix o, for a lane that stores the pairs of its
// channels side by side in the pixel: eight channels of 64, four of the first 32 and two of the last sixteen
// of 48.
std::uint32_t block_end_channel(std::uint32_t channels, std::uint32_t o, std::uint32_t row);
// ONNX weights [C][C][1][1] of a block end: [product][lane], likewise; and its bias, by output matrix, then
// by lane.
std::vector<std::byte> block_end_weights(const lower::Tensor& w);
std::vector<std::byte> block_end_bias(const lower::Tensor* b, std::uint32_t channels);

}  // namespace kirari::gpu::vk::net::detail
