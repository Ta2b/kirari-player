// The coopmat_int8 variant of a Conv quantized to INT8 (ConvAttrs::in_quant): s8 → s32 tiles of RDNA 3 and 4
// and of the RTX (Target::matrix_i8, net_conv_coopmat_int8.glsl). Internal to the lowering
// (net/lower_conv.cpp, net/conv_dot4.cpp): eligibility, autotuner candidates, stored weights and scales.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kMatrixInt8 = "coopmat_int8";  // INT8 × INT8 products, integer sums
inline constexpr std::string_view kMatrixInt8Shader = "net_conv_coopmat_int8_f16";

// Subgroup size of the cooperative matrices: 32 required when the device allows it (the WMMA of RDNA in
// wave32, like llama.cpp; the AMD driver advertises 64 by default), otherwise the driver's.
std::uint32_t matrix_subgroup(const Target& target);

// Does the variant suit the node? INT8 tiles advertised by the driver, shader compiled, single-group Conv
// whose float16 input in Nhwc16 is rounded to the INT8 grid, at most 16 tiles of 16 output channels, constant
// weights stored on the grid (recover_int8_weights).
bool int8_matrix_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target);

// The variant's candidates, if it is eligible, added to out: behind the direct kernel, which stays the
// default choice and the autotuner's reference (output compared before keeping the variant).
void add_int8_matrix_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                                std::vector<KernelChoice>& out);

// The weights stored [ky][kx][cin rounded][cout rounded] as INT8 bytes, then the biases and the scales
// (in_scale × scale of each channel); nullopt if the weights do not fall on the grid.
struct Int8Blobs {
  std::vector<std::byte> weights;
  std::vector<std::byte> bias;
};
std::optional<Int8Blobs> int8_blobs(const lower::Tensor& weights, const lower::Tensor* bias, float in_scale,
                                    std::uint32_t cin_padded, std::uint32_t cout_padded);

}  // namespace kirari::gpu::vk::net::detail
