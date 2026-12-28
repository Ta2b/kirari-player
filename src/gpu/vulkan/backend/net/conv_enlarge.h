// The "enlarge" variants of the Conv that a 4 × 4 ConvTranspose with stride 2 became with its DepthToSpace
// (lower::transposes_as_convs): on cooperative matrices of 16 × 16 × 16, in one dispatch that writes the
// enlarged image and skips the zeros of its 3 × 3 (net_conv_enlarge_f16.comp), 16 products of matrices
// for 36. As a Conv per phase, the same products take four dispatches, then one or two that only move
// values: 2.1 of the 25.6 ms of an image of GMFSS at 1080p on an RX 9070 class card. "enlarge": float sums;
// "enlarge_acc16": float16 sums, reduced precision (tune/autotune.h, low_precision). Internal to the
// lowering.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kEnlarge = "enlarge";
inline constexpr std::string_view kEnlargeAcc16 = "enlarge_acc16";

// Shared memory of a group: the window of so many rows of 16 pixels.
std::uint32_t enlarge_shared_bytes(std::uint32_t cin, std::uint32_t rows);

// Does this Conv suit the variant, in groups of so many rows: Target::matrix_enlarge, 3 × 3 with stride 1 in
// whole sixteens of input channels and of output channels per phase, constant weights that are zeros outside
// the 2 × 2 of each phase, one bias for the four, a fused DepthToSpace of 2 in DCR order and nothing else,
// float16 in Nhwc16 on both sides, a frame of 16 columns at least?
bool enlarge_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target,
                      std::uint32_t rows);

// The candidates, added to out, the one to take first in front: tuning {rows of 16 pixels per group, weights
// in columns}.
void add_enlarge_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                            std::vector<KernelChoice>& out);

// ONNX weights [4 × cout][cin][3][3] in the kernel's order: 16 input channels, phase, tap, 16 output
// channels, then the 16 × 16 tile in float16, in rows (input, output) or in columns.
std::vector<std::byte> enlarge_weights(const lower::Tensor& w, bool by_column);

}  // namespace kirari::gpu::vk::net::detail
