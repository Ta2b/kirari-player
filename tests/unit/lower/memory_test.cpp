// NHWC16 layout and memory plan.
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/types.h"
#include "lower/graph.h"
#include "lower/memory_plan.h"
#include "lower/passes.h"
#include "test_util.h"

using namespace kirari::lower;
using namespace kirari::lower::test;

namespace {

// x -> Conv -> Conv -> ... -> y, all activations of shape [1, 8, 8, 8].
ModelBuilder conv_chain(int count) {
  ModelBuilder m;
  m.input("x", {1, 8, 8, 8}).weight("w", {8, 8, 1, 1}, sequence(64, -0.5F, 0.5F, 1));
  std::string previous = "x";
  for (int k = 0; k < count; ++k) {
    const std::string out = k + 1 == count ? "y" : "t" + std::to_string(k);
    m.node("Conv", {previous, "w"}, {out});
    previous = out;
  }
  m.output("y");
  return m;
}

// No pair of buffers alive at the same time overlaps in the arena.
void check_disjoint(const MemoryPlan& plan, std::uint64_t alignment = kBufferAlignment) {
  for (std::size_t a = 0; a < plan.allocations.size(); ++a) {
    const Allocation& p = plan.allocations[a];
    CHECK(p.offset % alignment == 0);
    CHECK(p.offset + p.bytes <= plan.arena_bytes);
    for (std::size_t b = a + 1; b < plan.allocations.size(); ++b) {
      const Allocation& q = plan.allocations[b];
      const bool alive_together = p.first <= q.last && q.first <= p.last;
      const bool apart = p.offset + p.bytes <= q.offset || q.offset + q.bytes <= p.offset;
      if (alive_together && !apart) FAIL("buffers " << p.tensor << " and " << q.tensor << " overlap");
    }
  }
  CHECK(plan.arena_bytes <= plan.unshared_bytes);
}

}  // namespace

TEST_CASE("memory: a Conv chain alternates between two buffers", "[lower][memory]") {
  Graph graph = build(conv_chain(4));
  REQUIRE(optimize(graph));
  auto planned = plan_memory(graph);
  REQUIRE(planned);
  const MemoryPlan& plan = *planned;
  REQUIRE(plan.allocations.size() == 3);
  constexpr std::uint64_t kBuffer = std::uint64_t{8} * 8 * 16 * 4;  // 8 channels stored on 16, in F32
  for (const Allocation& a : plan.allocations) {
    CHECK(a.bytes == kBuffer);
    CHECK(a.last == a.first + 1);
  }
  CHECK(plan.unshared_bytes == 3 * kBuffer);
  CHECK(plan.arena_bytes == 2 * kBuffer);
  CHECK(plan.io_bytes == std::uint64_t{2} * 8 * 8 * 8 * 4);
  CHECK(plan.constant_bytes == std::uint64_t{64} * 4);
  check_disjoint(plan);
}

TEST_CASE("memory: a buffer read further on stays reserved", "[lower][memory]") {
  // a is re-read by the last Add: it lives during the whole chain.
  ModelBuilder m;
  m.input("x", {1, 4, 4, 4})
      .node("Relu", {"x"}, {"a"})
      .node("Sigmoid", {"a"}, {"b"})
      .node("Tanh", {"b"}, {"c"})
      .node("Relu", {"c"}, {"d"})
      .node("Add", {"a", "d"}, {"y"})
      .output("y");
  Graph graph = build(m);
  auto planned = plan_memory(graph);  // without passes: Nchw layout
  REQUIRE(planned);
  const MemoryPlan& plan = *planned;
  REQUIRE(plan.allocations.size() == 4);
  constexpr std::uint64_t kBuffer = std::uint64_t{4} * 4 * 4 * 4;
  CHECK(plan.allocations[0].first == 0);
  CHECK(plan.allocations[0].last == 4);
  CHECK(plan.arena_bytes == 3 * std::max<std::uint64_t>(kBuffer, kBufferAlignment));
  check_disjoint(plan);
}

TEST_CASE("memory: what the constant nodes leave to the others keeps its place", "[lower][memory]") {
  ModelBuilder m;
  m.input("x", {1, 4, 8, 8})
      .weight("w", {1, 4, 8, 8}, sequence(256, -1, 1, 5))
      .node("Relu", {"x"}, {"a"})
      .node("Sigmoid", {"w"}, {"once"})  // read by the next constant node alone
      .node("Tanh", {"once"}, {"kept"})  // read by each run
      .node("Add", {"a", "kept"}, {"b"})
      .node("Relu", {"b"}, {"c"})
      .node("Tanh", {"c"}, {"d"})
      .node("Relu", {"d"}, {"y"})
      .node("Relu", {"w"}, {"z"})  // written by constants alone, but the caller gives its place
      .output("y")
      .output("z");
  Graph graph = build(m);
  CHECK(constant_prefix(graph) == 0);
  REQUIRE(constant_nodes_first(graph) == 2);
  CHECK(constant_prefix(graph) == 2);
  CHECK(graph.nodes[2].op == OpKind::Relu);  // the others keep their order
  const auto plan = plan_memory(graph);
  REQUIRE(plan);
  constexpr std::uint64_t kBuffer = std::uint64_t{4} * 8 * 8 * 4;
  CHECK(plan->held_bytes == kBuffer);
  const auto place = [&](std::string_view name) {
    const TensorId id = find_tensor(graph, name).value_or(kNoTensor);
    const auto found = std::ranges::find(plan->allocations, id, &Allocation::tensor);
    REQUIRE(found != plan->allocations.end());
    return *found;
  };
  // Nothing takes the place of "kept", even after its last reader: the next run reads it again.
  const Allocation kept = place("kept");
  CHECK(kept.last == graph.nodes.size());
  for (const std::string_view name : {"once", "a", "b", "c", "d"}) {
    INFO(name);
    CHECK(place(name).offset != kept.offset);
  }
  CHECK(plan->arena_bytes == 3 * kBuffer);
  check_disjoint(*plan);
}

TEST_CASE("memory: nodes that take turns keep all they read and write", "[lower][memory]") {
  ModelBuilder m;
  m.input("x", {1, 4, 8, 8})
      .node("Relu", {"x"}, {"before"})
      .node("Sigmoid", {"before"}, {"a"})
      .node("Tanh", {"a"}, {"b"})
      .node("Relu", {"b"}, {"c"})
      .node("Tanh", {"c"}, {"after"})
      .node("Relu", {"after"}, {"y"})
      .output("y");
  Graph graph = build(m);
  const auto id = [&](std::string_view name) { return find_tensor(graph, name).value_or(kNoTensor); };
  constexpr std::uint64_t kBuffer = std::uint64_t{4} * 8 * 8 * 4;
  CHECK(plan_memory(graph)->arena_bytes == 2 * kBuffer);

  // Sigmoid, Tanh and Relu a part of their output at a time: their input, their outputs, all at once.
  const std::vector<Together> turns{{.first = 1, .last = 3, .elsewhere = {}}};
  const auto all = plan_memory(graph, kBufferAlignment, {}, turns);
  REQUIRE(all);
  CHECK(all->arena_bytes == 4 * kBuffer);
  for (const Allocation& a : all->allocations) {
    if (a.tensor == id("after")) continue;
    INFO(graph.tensors[a.tensor].name);
    CHECK(a.last >= 3U);
  }
  check_disjoint(*all);

  // What they pass on to one another stored elsewhere: no place for it.
  const std::vector<Together> elsewhere{{.first = 1, .last = 3, .elsewhere = {id("a"), id("b")}}};
  const auto less = plan_memory(graph, kBufferAlignment, {}, elsewhere);
  REQUIRE(less);
  CHECK(less->arena_bytes == 2 * kBuffer);
  CHECK(less->allocations.size() == 3);
  check_disjoint(*less);

  // Nodes, or a tensor, that the graph does not have.
  for (const Together& wrong :
       {Together{.first = 3, .last = 1, .elsewhere = {}}, Together{.first = 1, .last = 6, .elsewhere = {}},
        Together{.first = 1, .last = 2, .elsewhere = {static_cast<TensorId>(graph.tensors.size())}}}) {
    const auto refused = plan_memory(graph, kBufferAlignment, {}, std::span(&wrong, 1));
    REQUIRE_FALSE(refused);
    CHECK(refused.error().code == kirari::RefusalCode::InputMismatch);
  }
}

TEST_CASE("memory: various sizes, chosen alignment", "[lower][memory]") {
  ModelBuilder m;
  m.input("x", {1, 3, 9, 7})
      .weight("w1", {5, 3, 3, 3}, sequence(135, -1, 1, 2))
      .weight("w2", {17, 5, 1, 1}, sequence(85, -1, 1, 3))
      .weight("w3", {2, 17, 3, 3}, sequence(306, -1, 1, 4))
      .node("Conv", {"x", "w1"}, {"a"}, {attr_ints("pads", {1, 1, 1, 1})})
      .node("Conv", {"a", "w2"}, {"b"})
      .node("Conv", {"b", "w3"}, {"c"}, {attr_ints("strides", {2, 2})})
      .node("Relu", {"c"}, {"d"})
      .node("Concat", {"a", "a"}, {"e"}, {attr_int("axis", 1)})
      .node("ReduceMean", {"e"}, {"f"}, {attr_ints("axes", {1})})
      .output("d")
      .output("f");
  Graph graph = build(m);
  REQUIRE(optimize(graph));
  for (const std::uint64_t alignment : {std::uint64_t{1}, std::uint64_t{64}, kBufferAlignment}) {
    auto plan = plan_memory(graph, alignment);
    REQUIRE(plan);
    for (const Allocation& a : plan->allocations) CHECK(a.bytes % alignment == 0);
    check_disjoint(*plan, alignment);
  }
  // Zero alignment (division by zero) or an excessive one: refused, not corrected.
  for (const std::uint64_t alignment : {std::uint64_t{0}, kMaxBufferAlignment + 1}) {
    auto plan = plan_memory(graph, alignment);
    REQUIRE_FALSE(plan);
    CHECK(plan.error().code == kirari::RefusalCode::FieldOutOfRange);
  }
  // b has 17 channels: 32 in NHWC16.
  const TensorId b = find_tensor(graph, "b").value_or(kNoTensor);
  REQUIRE(b != kNoTensor);
  CHECK(graph.tensors[b].layout == Layout::Nhwc16);
  CHECK(storage_bytes(graph.tensors[b]) == std::uint64_t{9} * 7 * 32 * 4);
}

TEST_CASE("layout: the nodes that reinterpret the axes keep Nchw", "[lower][memory]") {
  ModelBuilder m;
  m.input("x", {1, 4, 4, 4})
      .weight("w", {8, 4, 1, 1}, sequence(32, -1, 1, 5))
      .weight("v", {2, 8, 1, 1}, sequence(16, -1, 1, 6))
      .ints("shape", {1, 8, 2, 8})
      .node("Conv", {"x", "w"}, {"c"})
      .node("Relu", {"c"}, {"r"})
      .node("Reshape", {"r", "shape"}, {"s"})
      .node("Conv", {"s", "v"}, {"y"})
      .output("y");
  Graph graph = build(m);
  REQUIRE(optimize(graph));
  // Relu is fused into the Conv; its output is read by Reshape, which cannot read NHWC.
  for (const Tensor& t : graph.tensors) {
    if (t.kind == TensorKind::Activation) CHECK(t.layout == Layout::Nchw);
  }
  const Value got = execute1(graph, {{.name = "x", .value = random_floats({1, 4, 4, 4}, 7)}});
  CHECK(got.dims == Dims{1, 2, 2, 8});
}
