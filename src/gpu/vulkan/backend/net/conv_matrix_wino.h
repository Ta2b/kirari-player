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
#include "lower/graph.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kMatrixWino = "matrix_wino";
inline constexpr std::string_view kMatrixWinoAcc16 = "matrix_wino_acc16";

// What a group computes: batch rows of 16 tiles, each of 4 rows by columns outputs, for every output channel,
// 16 per subgroup.
struct MatrixWinoShape {
  std::uint32_t cin = 0;
  std::uint32_t cout = 0;     // before a fused DepthToSpace
  std::uint32_t columns = 4;  // output columns of a tile, 2 or 4
  std::uint32_t batch = 1;

  std::uint32_t invocations() const;  // of a team
  // The transformed input of a third of the points, or a matrix of outputs per subgroup; with the gate, or
  // two rows of outputs. In float16.
  std::uint32_t shared_bytes(bool gate = false) const;
  // Lanes that hold whole columns: is the transformed input better in shared memory one row point at a time
  // (SPLIT of the shader)?
  bool splits(bool gate) const;
  // As many teams (TEAMS of the shader) as a compute unit of RDNA runs waves of these kernels, whose
  // registers let it have twelve, within the limits of the device; one where the input is not split.
  std::uint32_t teams(const Target& target) const;
};

// The shape of the node with these settings, nothing if the variant does not suit it: matrices of 16 × 16 ×
// 16, subgroups of 32, single group Conv of 3 × 3 with stride and dilation 1, without SPAN's gate, float16
// input in Nhwc16, constant weights, a group within the limits of the device.
std::optional<MatrixWinoShape> matrix_wino_shape(const lower::Graph& graph, const lower::Node& node,
                                                 const Target& target, std::uint32_t columns,
                                                 std::uint32_t batch);

// The candidates, added to out, the usually best one first: tuning {output columns of a tile, rows of 16
// tiles per group, Target::matrix_columns_held}, then the teams of a group if it has several.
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
