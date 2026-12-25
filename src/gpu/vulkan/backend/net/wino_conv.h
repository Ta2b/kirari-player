// What the Winograd F(4×4, 3×3) and F(4×2, 3×3) variants share, whose tiles are those of net_wino_tiles.glsl
// (net/conv_matrix_wino.h, net/conv_lane_wino.h): the layers they suit, the weights at the points of a tile,
// the tensors and constants of their dispatch. Internal to the lowering; Lowerer::wino_conv and
// Lowerer::emit_wino are defined with it.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::uint32_t kWinoRows = 4;                   // output rows of a tile
inline constexpr std::uint32_t kWinoRowPoints = kWinoRows + 2;  // in the shader's order: 0, ∞, ±√½, ±√2

// A layer that these tiles suit; its output before a fused DepthToSpace.
struct WinoLayer {
  std::uint32_t cin = 0;
  std::uint32_t cout = 0;
  std::uint32_t images = 0;
  std::uint32_t height = 0;
  std::uint32_t width = 0;

  // Do groups of rows × columns outputs cover it, one image each, within the limits of a dispatch?
  bool covered_by(std::uint32_t rows, std::uint32_t columns) const;
};

// The node as such a layer: single group Conv of 3 × 3 with stride and dilation 1, constant weights, float16
// input in Nhwc16, without a gate of its own (Epilogue::gate). Nothing otherwise.
std::optional<WinoLayer> wino_layer(const lower::Graph& graph, const lower::Node& node);

// The weight of an input and an output channel, w in ONNX order [cout][cin][3][3], by row point then column
// point, rounded once to float16. columns: those of a tile, 4 (the points of the rows) or 2, whose points are
// 0, ∞ and ±1 (the first four).
using WinoPoints = std::array<std::array<std::uint16_t, 6>, kWinoRowPoints>;
WinoPoints wino_points(const lower::Tensor& w, std::uint32_t output, std::uint32_t input,
                       std::uint32_t columns);

// The Conv as its dispatch takes it, with SPAN's gate where the same dispatch computes it (net/conv_gate.h).
struct WinoConv {
  std::optional<std::size_t> gate;  // the gate's node
  const lower::Tensor* w = nullptr;
  const lower::Tensor* w1 = nullptr;         // of the gate, nullptr without it
  std::vector<const lower::Tensor*> biases;  // of the Conv, nullptr if it has none, then of the gate
  Desc4 outputs;                             // of the Conv, before a fused DepthToSpace
  std::vector<std::uint32_t> constants;      // 0 to 40, which both shaders number alike
  Binding x;
  Binding slope;
  Binding residual;  // of the Conv or of the gate
  Binding y;         // likewise
};

}  // namespace kirari::gpu::vk::net::detail
