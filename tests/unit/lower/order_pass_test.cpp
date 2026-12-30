// The nodes of a network with branches two by two (pair_branches) or by runs of the same size (run_by_size),
// and the places apart of the layers that a card then runs at the same time (convs_side_by_side): the
// interpreter gives the same image, bit for bit.
#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "lower/graph.h"
#include "lower/memory_plan.h"
#include "lower/passes.h"
#include "test_util.h"

using namespace kirari::lower;
using namespace kirari::lower::test;

namespace {

// Two branches of three layers, one after the other in the file, and the layer that sums them.
Graph two_branches() {
  ModelBuilder m;
  m.input("x", {1, 4, 6, 6});
  std::size_t seed = 1;
  const auto conv = [&](const std::string& in, const std::string& out) {
    m.weight("w" + out, {4, 4, 1, 1}, sequence(16, -1, 1, seed++)).node("Conv", {in, "w" + out}, {out});
  };
  conv("x", "a1");
  conv("a1", "a2");
  conv("a2", "a3");
  conv("x", "b1");
  conv("b1", "b2");
  m.node("Add", {"a3", "b2"}, {"y"}).output("y");
  return build(m);
}

std::vector<std::string> outputs_in_order(const Graph& graph) {
  std::vector<std::string> names;
  for (const Node& node : graph.nodes) names.push_back(graph.tensors[node.outputs[0]].name);
  return names;
}

}  // namespace

TEST_CASE("order: the layers of two branches two by two, the longest one first", "[lower][order]") {
  Graph graph = two_branches();
  const std::vector<NamedValue> x = {{"x", random_floats({1, 4, 6, 6}, 9)}};
  const auto before = execute(graph, x);
  CHECK(convs_side_by_side(graph).size() == 1);  // a3 and b1, as in the file
  CHECK(pair_branches(graph) == 4);
  CHECK(outputs_in_order(graph) == std::vector<std::string>{"a1", "b1", "a2", "b2", "a3", "y"});
  const auto after = execute(graph, x);
  REQUIRE(after.size() == 1);
  CHECK(max_abs_diff(after[0].value.f, before[0].value.f) == 0.0F);

  const auto groups = convs_side_by_side(graph);
  REQUIRE(groups.size() == 2);
  CHECK((groups[0].first == 0 && groups[0].last == 1));
  CHECK((groups[1].first == 2 && groups[1].last == 3));
  // Neither layer of a pair writes where the other one reads or writes.
  const auto plan = plan_memory(graph, kBufferAlignment, {}, groups);
  REQUIRE(plan);
  for (const Together& group : groups) {
    std::vector<TensorId> ids;
    for (std::size_t n = group.first; n <= group.last; ++n) {
      ids.push_back(graph.nodes[n].inputs[0]);
      ids.push_back(graph.nodes[n].outputs[0]);
    }
    for (const Allocation& a : plan->allocations)
      for (const Allocation& b : plan->allocations)
        if (a.tensor != b.tensor && std::ranges::contains(ids, a.tensor) &&
            std::ranges::contains(ids, b.tensor))
          CHECK((a.offset + a.bytes <= b.offset || b.offset + b.bytes <= a.offset));
  }
}

TEST_CASE("order: the layers by runs of the same size, those that change it between them", "[lower][order]") {
  ModelBuilder m;
  m.input("x", {1, 4, 8, 8});
  std::size_t seed = 1;
  const auto conv = [&](const std::string& in, const std::string& out, std::int64_t stride) {
    m.weight("w" + out, {4, 4, 1, 1}, sequence(16, -1, 1, seed++))
        .node("Conv", {in, "w" + out}, {out}, {attr_ints("strides", {stride, stride})});
  };
  // Column by column, as GMFSS's grid: a layer of each row, then the one below.
  conv("x", "a1", 1);
  conv("a1", "b0", 2);
  conv("b0", "b1", 1);
  conv("a1", "a2", 1);
  conv("a2", "c0", 2);
  m.node("Add", {"b1", "c0"}, {"b2"});
  conv("a2", "a3", 1);
  conv("b2", "b3", 1);
  m.output("a3").output("b3");
  Graph graph = build(m);
  const std::vector<NamedValue> x = {{"x", random_floats({1, 4, 8, 8}, 9)}};
  const auto before = execute(graph, x);
  run_by_size(graph);
  CHECK(outputs_in_order(graph) == std::vector<std::string>{"a1", "a2", "a3", "b0", "c0", "b1", "b2", "b3"});
  const auto after = execute(graph, x);
  REQUIRE(after.size() == 2);
  for (std::size_t k = 0; k < after.size(); ++k)
    CHECK(max_abs_diff(after[k].value.f, before[k].value.f) == 0.0F);
}

TEST_CASE("order: a chain keeps its order, the constant nodes their place", "[lower][order]") {
  ModelBuilder m;
  m.input("x", {1, 4, 4, 4})
      .weight("w", {1, 4, 4, 4}, sequence(64, -1, 1, 5))
      .node("Tanh", {"w"}, {"kept"})
      .node("Relu", {"x"}, {"a"})
      .node("Add", {"a", "kept"}, {"b"})
      .node("Sigmoid", {"b"}, {"y"})
      .output("y");
  Graph graph = build(m);
  const auto order = outputs_in_order(graph);
  CHECK(pair_branches(graph) == 0);
  CHECK(outputs_in_order(graph) == order);
  CHECK(convs_side_by_side(graph).empty());
  run_by_size(graph);
  CHECK(outputs_in_order(graph) == order);
}
