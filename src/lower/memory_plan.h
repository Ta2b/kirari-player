// Memory plan: lifetime of each internal activation and place in a single arena, reusing the buffers whose
// lives do not cross.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "core/types.h"
#include "lower/ir.h"

namespace kirari::lower {

// Offset alignment: Vulkan's largest minStorageBufferOffsetAlignment.
inline constexpr std::uint64_t kBufferAlignment = 256;
inline constexpr std::uint64_t kMaxBufferAlignment = 65536;

struct Allocation {
  TensorId tensor = kNoTensor;
  std::uint64_t offset = 0;
  std::uint64_t bytes = 0;  // rounded to the alignment
  std::size_t first = 0;    // node that writes the tensor
  std::size_t last = 0;     // last node that reads it; the number of nodes if every run reads it again
};

// A tensor stored inside another, without a copy: a contiguous slice (input of a Concat that its producer
// writes in place, output of a Split or a Slice) or the same memory viewed differently (Reshape). The parent
// may itself be stored inside another; the root of the chain has its own place, in the arena or in a graph
// input or output.
struct Alias {
  TensorId parent = kNoTensor;
  std::uint64_t offset = 0;  // bytes from the start of the parent
  // Channel slice of an Nhwc16 parent (input of a channel Concat written in place): at offset, the child is
  // stored with the parent's pixel stride, it does not fit flat in the arena.
  bool channel_slab = false;
};

// Nodes that run together, first to last: each one has several turns, a part of its output at a time, before
// the next ones have finished. What they read or write lives through all of them; the tensors stored
// elsewhere have no place in the arena.
struct Together {
  std::size_t first = 0;
  std::size_t last = 0;
  std::vector<TensorId> elsewhere;
};

// The Convs that follow each other in the graph and do not read one another: a card runs them at the same
// time, if their tensors have places of their own.
std::vector<Together> convs_side_by_side(const Graph& graph);

struct MemoryPlan {
  std::vector<Allocation> allocations;  // internal activations, by tensor identifier
  std::uint64_t arena_bytes = 0;        // arena size with reuse
  std::uint64_t unshared_bytes = 0;     // sum of the buffers without reuse
  std::uint64_t held_bytes = 0;         // values of the constant nodes, kept in the arena from run to run
  std::uint64_t constant_bytes = 0;     // weights and other constants read by the nodes
  std::uint64_t io_bytes = 0;           // graph inputs and outputs, outside the arena
};

// Greedy placement from largest to smallest, at the lowest offset free during the whole lifetime. Sizes
// follow each tensor's layout (storage_bytes). A tensor stored inside another (aliases, one per tensor, or
// empty) has no place of its own: its root stands for it, reserved for the life of its whole family. What the
// constant nodes at the head of the graph (graph.h, constant_prefix) leave to the others keeps its place to
// the end: an engine runs these nodes once, then only the others, in the same arena. together: the nodes that
// take turns, if some do. Refuses an invalid graph, an unknown shape, an alignment outside [1,
// kMaxBufferAlignment], aliases of a size other than the graph's and nodes or tensors that the graph does not
// have.
std::expected<MemoryPlan, Refusal> plan_memory(const Graph& graph, std::uint64_t alignment = kBufferAlignment,
                                               std::span<const Alias> aliases = {},
                                               std::span<const Together> together = {});

}  // namespace kirari::lower
