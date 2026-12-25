#include "lower/memory_plan.h"

#include <algorithm>
#include <format>

#include "lower/graph.h"

namespace kirari::lower {
namespace {

std::uint64_t round_up(std::uint64_t value, std::uint64_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

bool lives_overlap(const Allocation& a, const Allocation& b) {
  return a.first <= b.last && b.first <= a.last;
}

// When each tensor lives, as node indices.
struct Lifetimes {
  std::vector<std::size_t> first;   // the node that writes it; kNoNode without one
  std::vector<std::size_t> last;    // the last one that reads it; the number of nodes: held from run to run
  std::vector<bool> constant_read;  // a constant that a node reads
  std::vector<bool> aliased;        // lives in the buffer of its root
};

Lifetimes lifetimes_of(const Graph& graph, std::span<const Alias> aliases,
                       std::span<const Together> together) {
  const std::size_t count = graph.tensors.size();
  Lifetimes t{.first = std::vector<std::size_t>(count, kNoNode),
              .last = std::vector<std::size_t>(count, 0),
              .constant_read = std::vector<bool>(count, false),
              .aliased = std::vector<bool>(count, false)};
  for (std::size_t n = 0; n < graph.nodes.size(); ++n) {
    for (const TensorId id : graph.nodes[n].outputs) {
      t.first[id] = n;
      t.last[id] = n;
    }
    for (const TensorId id : graph.nodes[n].inputs) {
      if (id == kNoTensor) continue;
      t.last[id] = std::max(t.last[id], n);
      t.constant_read[id] = graph.tensors[id].kind == TensorKind::Constant;
    }
  }

  // Each alias family lives from the first write to the last read of its members, carried by its root.
  const auto root_of = [&](TensorId id) {
    for (std::size_t hops = 0; !aliases.empty() && aliases[id].parent != kNoTensor && hops < count; ++hops)
      id = aliases[id].parent;
    return id;
  };
  for (TensorId id = 0; id < count; ++id) {
    const TensorId root = root_of(id);
    if (root == id || t.first[id] == kNoNode) continue;
    t.aliased[id] = true;
    t.first[root] = std::min(t.first[root], t.first[id]);
    t.last[root] = std::max(t.last[root], t.last[id]);
  }

  // What nodes that take turns read or write is written from the first turn to the last.
  for (const Together& group : together) {
    const auto inside = [&](std::size_t node) { return node >= group.first && node <= group.last; };
    for (TensorId id = 0; id < count; ++id) {
      if (t.first[id] == kNoNode) continue;
      if (inside(t.first[id])) t.first[id] = group.first;
      if (inside(t.last[id])) t.last[id] = group.last;
    }
  }

  // What the constant nodes leave to the others serves every run: nothing else takes its place.
  const std::size_t prefix = constant_prefix(graph);
  for (TensorId id = 0; id < count; ++id) {
    if (t.first[id] < prefix && t.last[id] >= prefix) t.last[id] = graph.nodes.size();
  }
  return t;
}

// The tensors that the nodes which run together keep elsewhere; refused if a group is not one of the graph.
std::expected<std::vector<bool>, Refusal> stored_elsewhere(const Graph& graph,
                                                           std::span<const Together> together) {
  std::vector<bool> elsewhere(graph.tensors.size(), false);
  for (const Together& group : together) {
    if (group.first > group.last || group.last >= graph.nodes.size() ||
        std::ranges::any_of(group.elsewhere, [&](TensorId id) { return id >= elsewhere.size(); })) {
      return std::unexpected(Refusal{
          RefusalCode::InputMismatch,
          std::format("nodes {} to {} together, of {}", group.first, group.last, graph.nodes.size())});
    }
    for (const TensorId id : group.elsewhere) elsewhere[id] = true;
  }
  return elsewhere;
}

}  // namespace

std::expected<MemoryPlan, Refusal> plan_memory(const Graph& graph, std::uint64_t alignment,
                                               std::span<const Alias> aliases,
                                               std::span<const Together> together) {
  if (alignment == 0 || alignment > kMaxBufferAlignment) {
    return std::unexpected(
        Refusal{RefusalCode::FieldOutOfRange,
                std::format("alignment {} outside [1, {}]", alignment, kMaxBufferAlignment)});
  }
  if (auto ok = validate(graph); !ok) return std::unexpected(ok.error());
  if (!aliases.empty() && aliases.size() != graph.tensors.size()) {
    return std::unexpected(
        Refusal{RefusalCode::InputMismatch,
                std::format("{} aliases for {} tensors", aliases.size(), graph.tensors.size())});
  }
  for (const Tensor& tensor : graph.tensors) {
    if (!tensor.known) {
      return std::unexpected(
          Refusal{RefusalCode::ShapeInvalid,
                  std::format("{}: shape {} unknown", tensor.name, format_dims(tensor.dims))});
    }
  }
  MemoryPlan plan;
  const std::size_t count = graph.tensors.size();
  const auto elsewhere = stored_elsewhere(graph, together);
  if (!elsewhere) return std::unexpected(elsewhere.error());
  std::vector<bool> io(count, false);
  for (const TensorId id : graph.inputs) io[id] = true;
  for (const TensorId id : graph.outputs) io[id] = true;

  const Lifetimes t = lifetimes_of(graph, aliases, together);
  for (TensorId id = 0; id < count; ++id) {
    const Tensor& tensor = graph.tensors[id];
    if (t.aliased[id] || (*elsewhere)[id]) continue;
    if (io[id]) {
      plan.io_bytes += storage_bytes(tensor);
    } else if (t.constant_read[id]) {
      plan.constant_bytes += storage_bytes(tensor);
    } else if (tensor.kind == TensorKind::Activation && t.first[id] != kNoNode) {
      const std::uint64_t bytes = round_up(storage_bytes(tensor), alignment);
      plan.allocations.push_back({.tensor = id, .bytes = bytes, .first = t.first[id], .last = t.last[id]});
      plan.unshared_bytes += bytes;
      if (t.last[id] == graph.nodes.size()) plan.held_bytes += bytes;
    }
  }

  // From largest to smallest; at equal size, in write order.
  std::vector<std::size_t> order(plan.allocations.size());
  for (std::size_t k = 0; k < order.size(); ++k) order[k] = k;
  std::ranges::stable_sort(order, [&](std::size_t a, std::size_t b) {
    return plan.allocations[a].bytes > plan.allocations[b].bytes;
  });

  std::vector<std::size_t> placed;
  for (const std::size_t k : order) {
    Allocation& alloc = plan.allocations[k];
    // Already placed buffers whose life crosses this one, by increasing offset.
    std::vector<const Allocation*> busy;
    for (const std::size_t p : placed) {
      if (lives_overlap(alloc, plan.allocations[p])) busy.push_back(&plan.allocations[p]);
    }
    std::ranges::sort(busy, [](const Allocation* a, const Allocation* b) { return a->offset < b->offset; });
    std::uint64_t offset = 0;
    for (const Allocation* other : busy) {
      if (offset + alloc.bytes <= other->offset) break;
      offset = std::max(offset, round_up(other->offset + other->bytes, alignment));
    }
    alloc.offset = offset;
    plan.arena_bytes = std::max(plan.arena_bytes, offset + alloc.bytes);
    placed.push_back(k);
  }
  return plan;
}

}  // namespace kirari::lower
