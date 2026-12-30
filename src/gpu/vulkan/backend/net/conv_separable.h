// A separable layer in one launch: a depthwise 3 × 3, the 1 × 1 that reads it, their residual and their
// LeakyRelu, as in TemporalFix's blocks. A group goes down a strip of sixteen points and keeps in its
// registers the sums of three rows and the weights of the 1 × 1: a subgroup on cooperative matrices
// (net_conv_separable_f16.comp), several without them (net_conv_held_separable_f16p.comp). Internal to the
// lowering: Lowerer::conv_separable is defined with it, which net/conv_depthwise.cpp calls.
#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"
#include "lower/memory_plan.h"

namespace kirari::gpu::vk::net::detail {

// Whether the card, without cooperative matrices, takes the kernel that does without them: NVIDIA's, whose
// registers hold the 64 weights of an invocation.
bool held_separable(const Target& target);

// Whether the card has a kernel for such layers: that one, the lanes of NVIDIA's driver
// (Target::matrix_lanes), or those of RADV on RDNA 4, which hold half a column each
// (net_conv_separable_columns.comp).
bool separable_layers(const Target& target);

// The 1 × 1 Conv that ends a separable layer begun by the node: a depthwise Conv that depthwise_run suits;
// the only reader of its output, from C channels to C, by sixteens up to 64, whose residual is the input of
// the node. Nothing otherwise, or on a card without separable_layers.
std::optional<std::size_t> separable_end(const lower::Graph& graph, std::size_t node, const Target& target,
                                         std::span<const lower::Alias> aliases);

// Whether the kernel chosen for that 1 × 1 adds up in float16, as the one launch does: the layer then
// takes it. In float sums, or with the reference kernels, it keeps its two launches.
bool separable_sums(const KernelChoice& end);

// For a build whose gate lets such sums through: the 1 × 1 of each separable layer takes, of its options, a
// kernel that adds up so, whatever the one that wins alone.
void end_separable_layers(const lower::Graph& graph, const Target& target,
                          std::span<const std::vector<KernelChoice>> options,
                          std::span<KernelChoice> choices);

}  // namespace kirari::gpu::vk::net::detail
