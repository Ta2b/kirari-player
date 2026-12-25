// The "planes" variant of a Conv: a float16 input stored in planes (Nchw), the image that enters a network,
// and a float16 output in Nhwc16, in float sums (net_conv_planes_f16.comp). The matrix and tiled variants
// only read Nhwc16, and the direct kernel goes through such an input value by value. Internal to the lowering
// (net/lower_conv.cpp, net/lower.cpp).
#pragma once

#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kPlanes = "planes";

// A Conv of a single group, without dilation, residual, gate or fused DepthToSpace, whose weights are
// constant and whose outputs fill the sixteens of channels that Nhwc16 stores.
bool planes_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target);

// The candidates, added to out, the usually best one first: tuning {neighbouring pixels of an invocation, its
// quads of output channels, invocations}.
void add_planes_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                           std::vector<KernelChoice>& out);

}  // namespace kirari::gpu::vk::net::detail
