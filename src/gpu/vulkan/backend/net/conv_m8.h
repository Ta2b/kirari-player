// The coopmat_m8 variant of a float16 Conv: cooperative matrices of eight rows, f16 × f16 → f32
// (Target::matrix_m8), those that Intel's XMX offer: 8 × 16 × 16 on Xe2 (Arc B, Lunar Lake), 8 × 8 × 16 on
// Arc A. A group is one subgroup: a lane per pixel, its sums in registers, neither shared memory nor barrier
// (net_conv_m8.glsl). Compiled by Mesa for these cards, never timed on one: only taken by a duel or a
// measurement on the card (tune/autotune.h). Internal to the lowering (net/lower_conv.cpp, net/lower.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kMatrixM8 = "coopmat_m8";
inline constexpr std::string_view kMatrixM8Shader = "net_conv_m8_f16";

// What a group computes: rows × lanes neighbouring pixels, for outs output channels.
struct MatrixM8Shape {
  std::uint32_t kh = 1;
  std::uint32_t kw = 1;
  std::uint32_t cin = 0;
  std::uint32_t cout = 0;    // before a fused DepthToSpace
  std::uint32_t lanes = 16;  // of the subgroup, 16 or 8: Target::matrix_m8
  std::uint32_t rows = 1;
  std::uint32_t outs = 64;  // a multiple of 8

  std::uint32_t in_tiles() const;   // sixteens of input channels
  std::uint32_t out_packs() const;  // eights of output channels, an even number of them
  std::uint32_t groups() const;     // groups along the output channels
};

// The shape of the node with these settings, nothing if the variant does not suit it: its tiles, a single
// group Conv, float16 input in Nhwc16, constant weights, sums that fit in the registers.
std::optional<MatrixM8Shape> matrix_m8_shape(const lower::Graph& graph, const lower::Node& node,
                                             const Target& target, std::uint32_t rows, std::uint32_t outs);

// The candidates, added to out, the usually best one first: tuning {rows, output channels of a group}.
void add_matrix_m8_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                              std::vector<KernelChoice>& out);

// ONNX weights [cout][cin][kh][kw] in the kernel's order of use: kernel row, sixteen of input channels,
// kernel column, eight of output channels, then the pairs of inputs that each lane holds of the 8 × 16
// matrix.
std::vector<std::byte> matrix_m8_weights(const lower::Tensor& w, const MatrixM8Shape& shape);

}  // namespace kirari::gpu::vk::net::detail
