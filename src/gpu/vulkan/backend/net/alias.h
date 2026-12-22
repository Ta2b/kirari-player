// Copy-free tensors of the Vulkan engine: the inputs of a Concat that their producer writes directly into
// their slice, the outputs of a Split or of a Slice read in their source, and the Reshapes that only rename
// memory. Only contiguous slices in Nchw qualify (axes before the slicing axis at 1, step 1), of the same
// type, at an offset the device can bind. The lowering emits no dispatch for them, the memory plan reserves
// the whole family, and NetEngine binds each member through a view into its root.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "lower/ir.h"
#include "lower/memory_plan.h"

namespace kirari::gpu::vk::net {

// The kernels that write their output through its descriptor (index t_index, at pixel stride cp): a Concat
// child receives its channel slice there without the kernel knowing, and an input that they alone produce
// does not need to be copied (net/hoist.cpp).
bool writes_through_descriptor(lower::OpKind op);

// One alias per graph tensor; alignment: alignment of the device's buffer views. concat_in_place: the Conv
// inputs of a Concat on Nhwc16 channels are stored in the output. split_views: the outputs of a Split on
// Nhwc16 channels are views of its input.
std::vector<lower::Alias> plan_aliases(const lower::Graph& graph, std::uint64_t alignment,
                                       bool concat_in_place = true, bool split_views = true);

// Bytes from the start of whole to element start of axis axis, if the slice that starts there is contiguous
// (all axes before axis are 1) and whole is stored in Nchw.
std::optional<std::uint64_t> slab_offset(const lower::Tensor& whole, std::size_t axis, std::int64_t start);

// Is the child tensor a channel slice of parent at this offset (bytes)?
inline bool channel_slab_of(const std::vector<lower::Alias>& aliases, lower::TensorId child,
                            lower::TensorId parent, std::uint64_t offset) {
  return child < aliases.size() && aliases[child].channel_slab && aliases[child].parent == parent &&
         aliases[child].offset == offset;
}

// Is the child tensor stored in parent at this offset?
inline bool aliased(const std::vector<lower::Alias>& aliases, lower::TensorId child, lower::TensorId parent,
                    std::uint64_t offset = 0) {
  return child < aliases.size() && aliases[child].parent == parent && aliases[child].offset == offset;
}

}  // namespace kirari::gpu::vk::net
