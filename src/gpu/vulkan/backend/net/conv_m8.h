// The coopmat_m8 variant of a float16 Conv: cooperative matrices in 8 × 16 × 16 tiles (f16 × f16 → f32,
// Target::matrix_m8), those that the XMX of Intel Xe2 (Lunar Lake, Battlemage) advertise under ANV. Kernel
// net_conv_coopmat_m8_f16: net_conv_coopmat.glsl in tiles of 8 pixels (KIRARI_COOPMAT_M8), weights stored
// like the coopmat variant (matrix_weights: N and K stay 16), B read from the buffer or shared, neither halo,
// nor register epilogue, nor split channels. Subgroups of 16 required. Never first among the candidates:
// written without an Intel card to try it, it is only picked by the autotuner, which compares its output with
// the direct kernel's, then by the end-to-end gate. Internal to the lowering (net/lower_conv.cpp,
// net/lower.cpp).
#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kMatrixM8 = "coopmat_m8";
inline constexpr std::string_view kMatrixM8Shader = "net_conv_coopmat_m8_f16";
inline constexpr std::uint32_t kMatrixM8Pixels = 8;  // M: pixels of a tile

// Subgroup size of the variant: 16, the SIMD width of the Xe2 and that of their N tile, when the device lets
// it be required (full subgroups, between subgroup_min and subgroup_max); 0 otherwise, and the variant is not
// offered. Not matrix_subgroup, which requires 32 as soon as it can (the WMMA of RDNA in wave32).
std::uint32_t matrix_m8_subgroup(const Target& target);

// Shared memory that net_conv_coopmat_m8_f16 declares: like matrix_shared_bytes, in tiles of 8 pixels (two
// buffers of A of subgroups × tm × 8 rows, one epilogue tile of 8 × 16 floats per subgroup, two buffers of
// B). The count must equal the kernel's declaration.
std::uint32_t matrix_m8_shared_bytes(std::uint32_t subgroups, std::uint32_t tm, std::uint32_t kc,
                                     std::uint32_t np);

// Does the variant suit the node? Tiles advertised, subgroups of 16 allowed, single-group Conv without FP8 or
// INT8 rounding, float16 input in Nhwc16, at most 16 tiles of 16 output channels, constant weights.
bool matrix_m8_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target);

// The variant's candidates, added to out (behind the direct kernel): tuning {tm, subgroups} or {tm,
// subgroups, 1} for B in shared memory.
void add_matrix_m8_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                              std::vector<KernelChoice>& out);

}  // namespace kirari::gpu::vk::net::detail
