// The "window" variants of a Conv, on cooperative matrices of 16 × 16 × 16: a group copies one window of the
// input and multiplies it by the weights of every output channel (net_conv_window_f16.comp). They take what
// the Winograd on matrices (net/conv_matrix_wino.h) leaves: strides of 2, inputs too wide for its shared
// memory, and the Conv that a 4 × 4 ConvTranspose with stride 2 became with its DepthToSpace
// (lower::transposes_as_convs), whose zeros they skip and whose enlarged image they write themselves.
// "window", and "enlarge" for these last: float sums; with "_acc16": float16 sums, reduced precision
// (tune/autotune.h, low_precision).
// Internal to the lowering.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kWindow = "window";
inline constexpr std::string_view kEnlarge = "enlarge";  // no other kernel skips these zeros

// What the kernel computes: a Conv without groups or dilation of whole sixteens of channels, float16 in
// Nhwc16 on both sides, at least 16 columns wide.
struct WindowShape {
  std::uint32_t cin = 0;
  std::uint32_t cout = 0;    // of the output: per phase where it enlarges
  std::uint32_t height = 0;  // computed, before a DepthToSpace
  std::uint32_t width = 0;   // likewise
  std::uint32_t kh = 0, kw = 0, stride = 1;
  bool enlarges = false;  // a fused DepthToSpace of 2 in DCR order, the weights zeros outside each phase

  // The window of a group of so many rows, for so many input channels at a time.
  std::uint32_t shared_bytes(std::uint32_t rows, std::uint32_t channels) const;
  // How many groups of so many rows share the output channels: the fewest that give two groups to each unit
  // of the card, or as many as there are tiles of sixteen channels. A small image has fewer groups than the
  // card has units, whose others would wait. 1 where the units are not known.
  std::uint32_t parts(std::uint32_t rows, std::uint32_t units) const;
};

// The node as such a layer, nothing if it is not one: Target::matrix_window, constant weights, an epilogue of
// a residual in Nhwc16 and an activation without a tensor of its own, or the DepthToSpace alone.
std::optional<WindowShape> window_shape(const lower::Graph& graph, const lower::Node& node,
                                        const Target& target);

// The candidates, added to out, the one to take first in front: tuning {rows of 16 pixels per group, input
// channels of a window, Target::matrix_columns_held, groups that share the output channels}.
void add_window_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                           std::vector<KernelChoice>& out);

// ONNX weights [cout, or 4 × cout][cin][kh][kw] in the kernel's order: 16 input channels, phase, tap, 16
// output channels, then the 16 × 16 tile in float16 (output, input).
std::vector<std::byte> window_weights(const lower::Tensor& w, bool enlarges);

}  // namespace kirari::gpu::vk::net::detail
