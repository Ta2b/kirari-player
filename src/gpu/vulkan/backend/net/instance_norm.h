// InstanceNormalization of a float16 Nhwc16 tensor by lines of eight channels, in three dispatches that go
// through the memory in its order (net_instance_norm_f16.comp), and the nodes that the last one computes as
// it writes: GMFlow's residual blocks normalize, activate, add and activate. Internal to the lowering;
// Lowerer::instance_norm is defined with it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"
#include "lower/memory_plan.h"

namespace kirari::gpu::vk::net::detail {

// How the three dispatches share the lines (sixteen bytes) of an image: a step of a group takes `width` of
// them, whole pixels, and a run is what a group goes through.
struct NormRuns {
  std::uint32_t lines = 0;   // of an image
  std::uint32_t across = 0;  // of a pixel
  std::uint32_t width = 0;
  std::uint32_t run = 0;
  std::uint32_t runs = 0;  // of an image
  // Of the work buffer: two floats by channel, for each run, then for the image.
  std::uint64_t scratch_bytes = 0;
};
// Nothing for another layout, a pixel wider than a group, a tensor stored in a slice of another one, or a
// device without float16 arithmetic: net_normalize.comp then.
std::optional<NormRuns> norm_runs(const Desc4& x, const Target& target);

// What follows the normalization and goes with it: Relu, the addition of a tensor computed before it, Relu,
// each if it is there. output is the only tensor written; those in between do not exist.
struct NormTail {
  bool first_relu = false;
  std::optional<lower::TensorId> residual;
  bool last_relu = false;
  std::vector<std::size_t> nodes;
  lower::TensorId output = lower::kNoTensor;
};
NormTail norm_tail(const lower::Graph& graph, std::size_t node, std::span<const lower::Alias> aliases);

}  // namespace kirari::gpu::vk::net::detail
