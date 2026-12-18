// The dot4_int8 variant of a Conv quantized to INT8 (ConvAttrs::in_quant): four-byte dot products
// (Target::int_dot4, accelerated VK_KHR_shader_integer_dot_product), for the cards without cooperative
// matrices (RDNA 1 and 2, GTX 16, Pascal). Kernel net_conv_dot4_int8_f16: same computation as coopmat_int8
// (net/conv_int8.h), without tiles; same biases and scales, weights reordered by packs of 16 input channels
// (dot4_weights). Behind the direct kernel, which stays the default choice and the autotuner's reference.
// Internal to the lowering (net/lower_conv.cpp, net/lower.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kDot4Int8 = "dot4_int8";
inline constexpr std::string_view kDot4Int8Shader = "net_conv_dot4_int8_f16";

// Does the variant suit the node? Accelerated products advertised, shader compiled, single-group Conv whose
// float16 input in Nhwc16 is rounded to the INT8 grid, constant weights on the INT8 grid.
bool dot4_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target);

// The variant's candidates, added to out: tuning {pixels per invocation, group size}.
void add_dot4_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                         std::vector<KernelChoice>& out);

// The bytes [tap][cinp][np] of int8_blobs reordered into [tap][cinp / 16][np][16]: the 16 input channels of
// an output channel follow each other, one uvec4 of the kernel.
std::vector<std::byte> dot4_weights(const std::vector<std::byte>& matrix, std::uint32_t taps,
                                    std::uint32_t cin_padded, std::uint32_t cout_padded);

}  // namespace kirari::gpu::vk::net::detail
