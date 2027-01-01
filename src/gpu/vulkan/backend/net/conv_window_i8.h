// Native INT8-in-VRAM 2D convolution on Nhwc16 tensors (net_conv_window_i8.comp).
// Internal to the lowering.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kWindowI8 = "window_i8";
inline constexpr std::string_view kWindowI8F16 = "window_i8_f16";
inline constexpr std::string_view kDot4I8F16 = "dot4_i8_f16";

// True when the node is a fused symmetric INT8 Conv eligible for net_conv_window_i8.comp.
bool window_i8_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target,
                        bool emulated = false);

// True when an FP16 Nhwc16 Conv (Cin >= 64, Cout >= 64) is eligible for dynamic on-the-fly INT8 WMMA.
bool window_i8_f16_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target);

// True when an FP16 Nhwc16 Conv (Cin >= 64, Cout >= 64) is eligible for portable non-matrix dotPacked4x8EXT.
bool dot4_i8_f16_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target);

// Quantizes ONNX [COUT][CIN][KH][KW] float weights per output channel into [COUT/16][CIN/16][KH*KW][16][16]
// int8_t tiles and returns the pre-multiplied eff_scale[oc] = in_scale * w_scale[oc] array.
struct WindowI8Weights {
  std::vector<std::byte> bytes;
  std::vector<std::byte> eff_scales;
};
WindowI8Weights window_i8_weights(const lower::Tensor& w, float in_scale);

}  // namespace kirari::gpu::vk::net::detail
