// SPAN's end-of-block gate, output = activation(W1·v + b1) × (v + r), computed by the 3 × 3 Conv that makes v
// (the kGate mode of the CUDA kernels, nets/span/native.cuh): v stays in shared memory, and the block reads
// and writes one tensor less. Shared by the variants that fuse it (net/conv_cn_wino.h,
// net/conv_matrix_wino.h, net/conv_lane_wino.h). Internal to the lowering; Lowerer::gate_residual and
// Lowerer::absorb_gate are defined with it.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include "lower/graph.h"
#include "lower/memory_plan.h"

namespace kirari::gpu::vk::net::detail {

// The gate that the node, a Conv, can compute in its epilogue: the only reader of its output v, a 1 × 1 Conv
// from C channels to C with a gate (Epilogue::gate), without PRelu or DepthToSpace; v is neither a graph
// output nor stored in another tensor. The node itself: neither residual, nor gate, nor DepthToSpace. Nothing
// otherwise.
std::optional<std::size_t> fused_gate(const lower::Graph& graph, std::size_t node,
                                      std::span<const lower::Alias> aliases);

// The same for a kernel that reads r and writes the output by eight channels (net_conv_gate.glsl): both in
// float16 and Nhwc16, and no PRelu on v, whose slope has no place there.
std::optional<std::size_t> packed_gate(const lower::Graph& graph, std::size_t node,
                                       std::span<const lower::Alias> aliases);

// The constants of a kernel that fuses this gate: 1, its activation, its three parameters.
std::array<std::uint32_t, 5> gate_constants(const lower::Node& gate);

}  // namespace kirari::gpu::vk::net::detail
