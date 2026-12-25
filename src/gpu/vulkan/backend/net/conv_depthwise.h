// The depthwise_run variant of a depthwise float16 Conv: 3 × 3 with stride 1, an invocation per four channels
// and run of columns, which reads each point once (net_conv_depthwise_f16.comp). The other depthwise Convs
// keep the depthwise variant (net_conv.glsl, KIRARI_CONV_DW). Internal to the lowering (net/lower_conv.cpp,
// net/lower.cpp).
#pragma once

#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kDepthwiseRun = "depthwise_run";

// Whether the variant suits the node: float16 input and output in Nhwc16, as many channels as groups,
// constant weights, 3 × 3 without stride nor dilation, no gate, no DepthToSpace, no slope per channel.
bool depthwise_run_suits(const lower::Graph& graph, const lower::Node& node, const Target& target);

// Its settings, added to out: {columns of a run, invocations of a group}.
void add_depthwise_run_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                                  std::vector<KernelChoice>& out);

}  // namespace kirari::gpu::vk::net::detail
