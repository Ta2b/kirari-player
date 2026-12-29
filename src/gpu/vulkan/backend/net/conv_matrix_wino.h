// The matrix_wino variants of a float16 3 × 3 Conv with stride 1: Winograd F(4×4, 3×3), or F(4×2, 3×3), on
// cooperative matrices of 16 × 16 × 16 (net_conv_matrix_wino.glsl), 36 products for 16 pixels, or 24 for 8,
// instead of 144 and 72. "matrix_wino": float sums; "matrix_wino_acc16": float16 sums, reduced precision
// (tune/autotune.h, low_precision). Either computes SPAN's end-of-block gate too (net/conv_gate.h), where its
// outputs fit in shared memory. Internal to the lowering (net/lower_conv.cpp, net/lower.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/net/wino_conv.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kMatrixWino = "matrix_wino";
inline constexpr std::string_view kMatrixWinoAcc16 = "matrix_wino_acc16";

// What a group computes: batch rows of 16 tiles, each of 4 rows by columns outputs, for every output channel,
// or its share of them (matrix_wino_teams), 16 per subgroup.
struct MatrixWinoShape {
  std::uint32_t cin = 0;
  std::uint32_t cout = 0;     // of the group, before a fused DepthToSpace
  std::uint32_t columns = 4;  // output columns of a tile, 2 or 4
  std::uint32_t batch = 1;
  bool held = false;  // Target::matrix_columns_held

  std::uint32_t invocations() const;
  // The transformed input that waits there, or a matrix of outputs per subgroup; with the gate, or two rows
  // of outputs. In float16.
  std::uint32_t shared_bytes(bool gate = false) const;
  // Is the transformed input better in shared memory one row point at a time (SPLIT of the shader), rather
  // than two? Only where the lanes hold whole columns of a matrix.
  bool splits(bool gate) const;
  // Then, how many parts of the input channels take turns there, so that each has a lane per pack (PARTS of
  // the shader); 1 otherwise.
  std::uint32_t parts(bool gate) const;

 private:
  // No more input channels than outputs, or a multiple of them.
  bool in_step() const;
};

// The shape of the node with these settings, nothing if the variant does not suit it: matrices of 16 × 16 ×
// 16, subgroups of 32, single group Conv of 3 × 3 with stride and dilation 1, without SPAN's gate, float16
// input in Nhwc16, constant weights, a group within the limits of the device.
std::optional<MatrixWinoShape> matrix_wino_shape(const lower::Graph& graph, const lower::Node& node,
                                                 const Target& target, std::uint32_t columns,
                                                 std::uint32_t batch, std::uint32_t teams = 1);

// How many groups share the output channels of the same tiles. A small image makes fewer groups than the card
// has units: the subgroups of each wait for each other there while the other units have nothing to do. But
// each group transforms the whole input again: more of them only where the estimate drops by a tenth. It
// follows the timings of layers of 64 to 192 channels on an RTX. units: those that run a group each; 1 team
// if unknown.
std::uint32_t matrix_wino_teams(const WinoLayer& layer, std::uint32_t columns, std::uint32_t batch,
                                std::uint32_t units);

// The other number of groups whose estimate is the closest, 0 if none is within a quarter: the estimate errs
// by as much (128 channels at 192 × 320 on an R9700: 12 % more expected of two groups, 13 % less measured),
// and a measurement decides between both (challengers in tune/deduced.h).
std::uint32_t matrix_wino_other_teams(const WinoLayer& layer, std::uint32_t columns, std::uint32_t batch,
                                      std::uint32_t units);

// The candidates, added to out, the usually best one first, that of matrix_wino_other_teams last: tuning
// {output columns of a tile, rows of 16 tiles per group, Target::matrix_columns_held}, then the teams where
// there are several.
void add_matrix_wino_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                                std::vector<KernelChoice>& out);

// The variant that takes the node in waves (tune/wave_choice.h), nothing if none does: the outputs of one
// image, or of the gate that the kernel computes, written by packs of eight channels.
std::optional<KernelChoice> matrix_wino_in_waves(const lower::Graph& graph, const lower::Node& node,
                                                 const Target& target);

// ONNX weights [cout][cin][3][3] transformed, rounded once to float16, in the kernel's order of use: row
// point, column point, 16 input channels, 16 output channels, then the 16 × 16 tile (output, input). The
// points: 0, ∞, ±√½, ±√2, or 0, ∞, ±1 for two columns.
std::vector<std::byte> matrix_wino_weights(const lower::Tensor& w, std::uint32_t columns);

}  // namespace kirari::gpu::vk::net::detail
