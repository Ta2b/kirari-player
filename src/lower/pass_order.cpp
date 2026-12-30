// The order of the nodes of a network with branches: two by two, so that a card computes a layer of one while
// the last groups of another end, by a list scheduling (Graham, "Bounds on Multiprocessing Timing Anomalies",
// 1969) on the length of what each node leaves to do; or by runs of the same size, which waves go through.
#include <algorithm>
#include <cstddef>
#include <iterator>
#include <ranges>
#include <utility>
#include <vector>

#include "lower/graph.h"
#include "lower/memory_plan.h"
#include "lower/passes.h"

namespace kirari::lower {
namespace {

// The nodes that read what each node writes, by rank.
std::vector<std::vector<std::size_t>> readers_of(const Graph& graph) {
  const std::vector<std::size_t> written_by = producers(graph);
  std::vector<std::vector<std::size_t>> readers(graph.nodes.size());
  for (std::size_t n = 0; n < graph.nodes.size(); ++n)
    for (const TensorId id : graph.nodes[n].inputs)
      if (id != kNoTensor && written_by[id] != kNoNode && !std::ranges::contains(readers[written_by[id]], n))
        readers[written_by[id]].push_back(n);
  return readers;
}

// The nodes after the first prefix ones, in this order.
void put_in_order(Graph& graph, std::size_t prefix, const std::vector<std::size_t>& order) {
  std::vector<Node> nodes(std::make_move_iterator(graph.nodes.begin()),
                          std::make_move_iterator(graph.nodes.begin() + static_cast<std::ptrdiff_t>(prefix)));
  for (const std::size_t n : order) nodes.push_back(std::move(graph.nodes[n]));
  graph.nodes = std::move(nodes);
}

}  // namespace

int pair_branches(Graph& graph) {
  constexpr std::size_t kSideBySide = 2;
  const std::size_t count = graph.nodes.size();
  const std::size_t prefix = constant_prefix(graph);
  const std::vector<std::vector<std::size_t>> readers = readers_of(graph);
  // Of each node, those that must follow one another from it to the end; and what it still waits for.
  std::vector<std::size_t> ahead(count, 1), waits(count, 0);
  for (std::size_t n = count; n-- > 0;) {
    for (const std::size_t reader : readers[n]) {
      ahead[n] = std::max(ahead[n], ahead[reader] + 1);
      if (n >= prefix) ++waits[reader];
    }
  }
  std::vector<std::size_t> order, ready;
  for (std::size_t n = prefix; n < count; ++n)
    if (waits[n] == 0) ready.push_back(n);
  int paired = 0;
  while (!ready.empty()) {
    std::ranges::sort(ready, [&](std::size_t a, std::size_t b) {
      return ahead[a] != ahead[b] ? ahead[a] > ahead[b] : a < b;
    });
    const std::size_t taken = std::min(kSideBySide, ready.size());
    if (taken > 1) paired += static_cast<int>(taken);
    const std::vector<std::size_t> together(ready.begin(),
                                            ready.begin() + static_cast<std::ptrdiff_t>(taken));
    ready.erase(ready.begin(), ready.begin() + static_cast<std::ptrdiff_t>(taken));
    for (const std::size_t n : together) {
      order.push_back(n);
      for (const std::size_t reader : readers[n])
        if (--waits[reader] == 0) ready.push_back(reader);
    }
  }
  put_in_order(graph, prefix, order);
  return paired;
}

void run_by_size(Graph& graph) {
  const std::size_t count = graph.nodes.size();
  const std::size_t prefix = constant_prefix(graph);
  const std::vector<std::vector<std::size_t>> readers = readers_of(graph);
  std::vector<std::size_t> waits(count, 0);
  for (std::size_t n = prefix; n < count; ++n)
    for (const std::size_t reader : readers[n]) ++waits[reader];
  const auto written = [&](std::size_t n) -> const Dims& {
    return graph.tensors[graph.nodes[n].outputs[0]].dims;
  };
  const auto resizes = [&](std::size_t n) {
    const Dims& from = graph.tensors[graph.nodes[n].inputs[0]].dims;
    return from.size() != written(n).size() ||
           !std::ranges::equal(from | std::views::drop(2), written(n) | std::views::drop(2));
  };
  // Of those that wait for nothing, in the order of the graph: one of the run; once it is over, all that
  // change the size, which the next run may read; then the first of that run.
  std::vector<std::size_t> order, ready;
  for (std::size_t n = prefix; n < count; ++n)
    if (waits[n] == 0) ready.push_back(n);
  while (!ready.empty()) {
    std::ranges::sort(ready);
    auto next = ready.begin();
    if (!order.empty()) {
      const std::size_t last = order.back();
      const auto of_run = [&](std::size_t n) { return !resizes(n) && written(n) == written(last); };
      if (resizes(last)) {
        next = std::ranges::find_if(ready, resizes);
        if (next == ready.end()) next = std::ranges::find_if(ready, of_run);
      } else {
        next = std::ranges::find_if(ready, of_run);
        if (next == ready.end()) next = std::ranges::find_if(ready, resizes);
      }
      if (next == ready.end()) next = ready.begin();
    }
    const std::size_t node = *next;
    ready.erase(next);
    order.push_back(node);
    for (const std::size_t reader : readers[node])
      if (--waits[reader] == 0) ready.push_back(reader);
  }
  put_in_order(graph, prefix, order);
}

std::vector<Together> convs_side_by_side(const Graph& graph) {
  std::vector<Together> out;
  const auto reads = [&](std::size_t node, const Together& group) {
    for (std::size_t k = group.first; k <= group.last; ++k)
      for (const TensorId id : graph.nodes[k].outputs)
        if (std::ranges::contains(graph.nodes[node].inputs, id)) return true;
    return false;
  };
  Together group;
  const auto close = [&] {
    if (group.last > group.first) out.push_back(group);
  };
  for (std::size_t n = 0; n < graph.nodes.size(); ++n) {
    const bool conv = graph.nodes[n].op == OpKind::Conv;
    if (n > 0 && conv && graph.nodes[n - 1].op == OpKind::Conv && !reads(n, group)) {
      group.last = n;
      continue;
    }
    close();
    group = {.first = n, .last = n};
  }
  close();
  return out;
}

}  // namespace kirari::lower
