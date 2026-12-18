// Reducing Resize moved up ahead of the copies that precede it (a pass specific to the Vulkan engine).
//
// A Resize treats each (batch, channel) separately. Reducing an image before copying it gives the same
// result, bit for bit, with copies of the reduced size:
//   Resize(Concat(a, b, ...))              → Concat(Resize(a), Resize(b), ...)
//   Resize(Reshape(y))     [y output of a Split with batch > 1]  → Reshape(Resize(y))
//   Resize(o_0), Resize(o_1), ... [all outputs of a Split with batch > 1]
//                                          → Split(Resize(z))
// In RIFE, each block concatenates full-size maps (images, flows, mask) that only a Resize reads afterwards:
// the Concat and Split copies, half the time of the copy dispatches, disappear; each input is reduced where
// it is (graph input, view of another tensor, output of a kernel), without being moved.
#pragma once

#include "lower/ir.h"

namespace kirari::gpu::vk::net {

// Rewrites the graph (known shapes, tensors in Nchw); returns the number of rewrites. Orphan tensors are not
// removed: eliminate_dead_code afterwards.
int hoist_downscales(lower::Graph& graph);

}  // namespace kirari::gpu::vk::net
