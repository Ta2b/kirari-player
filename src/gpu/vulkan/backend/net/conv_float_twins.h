// The float-sum twins of the settings that candidates() only offers in packed fp16 on a card that computes in
// fp16: several pixels per invocation, required subgroup size, K split (direct), required subgroup size
// (winograd). Same module as the original kernel, only the precision of the sums changes (net_conv.glsl,
// net_conv_wino.glsl). Under the strict gate (TunerOptions::strict), which sets aside every `_f16p`, these
// settings disappeared with fp16: on an RDNA 2 without cooperative matrices, only the one-pixel direct kernel
// and Winograd were left. On by default (Target::float_twins; docs/engines.md). Internal to the lowering
// (net/lower_conv.cpp).
#pragma once

#include <vector>

#include "gpu/vulkan/backend/net/program.h"

namespace kirari::gpu::vk::net::detail {

// Behind the candidates of out, the float-sum twin of each direct_f16p with more than two settings and of
// each winograd_f16p with a required subgroup, if it is not there already; nothing without
// Target::float_twins.
void add_float_twins(const Target& target, std::vector<KernelChoice>& out);

}  // namespace kirari::gpu::vk::net::detail
