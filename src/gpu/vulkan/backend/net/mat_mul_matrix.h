// The matrix_product variant of a MatMul of two float16 factors (net_mat_mul_matrix_f16.comp), on cooperative
// matrices of 16 × 16 × 16: tiles of 64 rows by 64 columns, in float sums, so no precision of its own to
// announce. For the tokens of a small attention, which the
// generic engine runs (NeuFlow v2); GMFlow's transformer has kernels of its own (nets/gmfss/transformer.h).
// Offered against the direct kernel, which it has to beat on the card (tune/deduced.h, challengers).
// Internal to the lowering (net/lower_matrix.cpp, net/lower.cpp).
#pragma once

#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kMatrixProduct = "matrix_product";

// Factors and product in float16 and in planes, of sixteen rows, terms and columns at least, the last two
// multiples of four, on a card with these matrices.
bool matrix_product_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target);

// The candidates of a MatMul: the direct kernel, and this one where it can.
std::vector<KernelChoice> mat_mul_candidates(const lower::Graph& graph, const lower::Node& node,
                                             const Target& target);

}  // namespace kirari::gpu::vk::net::detail
