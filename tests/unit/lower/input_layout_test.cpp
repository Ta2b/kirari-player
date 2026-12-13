// Entrées du graphe copiées en Nhwc16 devant les Conv qui les lisent (inputs_as_nhwc) : la copie
// n'apparaît que si seules des Conv lisent l'entrée comme image et qu'elle a assez de canaux ; mêmes
// sorties de l'interpréteur.
#include <cstdint>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "lower/passes.h"
#include "test_util.h"

using namespace kirari::lower;
using namespace kirari::lower::test;

namespace {

// x [1, cin, 10, 12] → Conv 3 × 3 de pas 2 (cin → 16) et Conv 1 × 1 (cin → 16) ; avec add, x entre
// aussi dans un Add de la seconde.
ModelBuilder input_model(std::int64_t cin, bool add) {
  ModelBuilder m(17);
  const auto weights = [&](std::int64_t k) { return static_cast<std::size_t>(16 * cin * k * k); };
  m.input("x", {1, cin, 10, 12})
      .weight("w3", {16, cin, 3, 3}, sequence(weights(3), -0.3F, 0.3F, 51))
      .weight("w1", {cin, cin, 1, 1}, sequence(static_cast<std::size_t>(cin * cin), -0.3F, 0.3F, 52));
  m.node("Conv", {"x", "w3"}, {"a"}, {attr_ints("strides", {2, 2}), attr_ints("pads", {1, 1, 1, 1})});
  m.node("Conv", {"x", "w1"}, {add ? "c" : "b"});
  if (add) m.node("Add", {"c", "x"}, {"b"});
  m.output("a").output("b");
  return m;
}

PassStats check(const ModelBuilder& model, std::int64_t cin, Graph& after) {
  const Graph before = build(model);
  after = before;
  auto stats = optimize(after, {.input_nhwc = true});
  if (!stats) FAIL("refus " << kirari::name(stats.error().code) << " : " << stats.error().detail);
  const std::vector<NamedValue> inputs{{.name = "x", .value = random_floats({1, cin, 10, 12}, 53)}};
  const std::vector<NamedValue> expected = execute(before, inputs);
  const std::vector<NamedValue> got = execute(after, inputs);
  REQUIRE(got.size() == expected.size());
  for (std::size_t k = 0; k < got.size(); ++k) {
    REQUIRE(got[k].value.dims == expected[k].value.dims);
    CHECK(max_abs_diff(got[k].value.f, expected[k].value.f) < 1e-5F);
  }
  return *stats;
}

}  // namespace

TEST_CASE("Entrée lue par des Conv seules : une copie Nhwc16 avant la première", "[lower][passes]") {
  Graph after;
  const PassStats stats = check(input_model(24, false), 24, after);
  CHECK(stats.input_copies == 1);
  REQUIRE(after.nodes.front().op == OpKind::Identity);
  const TensorId input = after.inputs.front();
  const TensorId copy = after.nodes.front().outputs[0];
  CHECK(after.nodes.front().inputs[0] == input);
  CHECK(after.tensors[input].layout == Layout::Nchw);
  CHECK(after.tensors[copy].layout == Layout::Nhwc16);
  CHECK(after.tensors[copy].kind == TensorKind::Activation);
  for (const Node& node : after.nodes) {
    if (node.op == OpKind::Conv) CHECK(node.inputs[kConvX] == copy);
  }
}

TEST_CASE("Entrée lue hors d'une Conv ou de trop peu de canaux : pas de copie", "[lower][passes]") {
  Graph after;
  CHECK(check(input_model(24, true), 24, after).input_copies == 0);
  CHECK(count_ops(after, OpKind::Identity) == 0);
  CHECK(check(input_model(4, false), 4, after).input_copies == 0);
  // Sans l'option, la passe ne joue pas.
  Graph plain = build(input_model(24, false));
  const auto stats = optimize(plain);
  REQUIRE(stats.has_value());
  CHECK(stats->input_copies == 0);
  CHECK(count_ops(plain, OpKind::Identity) == 0);
}

TEST_CASE("Entrée déclarée en Nhwc16 par l'appelant : ni copie, entrée en Nhwc16", "[lower][passes]") {
  Graph graph = build(input_model(24, false));
  const auto stats = optimize(graph, {.input_nhwc = true, .input_nhwc_external = true});
  REQUIRE(stats.has_value());
  CHECK(stats->input_copies == 0);
  CHECK(count_ops(graph, OpKind::Identity) == 0);
  CHECK(graph.tensors[graph.inputs.front()].layout == Layout::Nhwc16);
  // Lue aussi par un Add : l'entrée reste en Nchw.
  Graph mixed = build(input_model(24, true));
  REQUIRE(optimize(mixed, {.input_nhwc_external = true}).has_value());
  CHECK(mixed.tensors[mixed.inputs.front()].layout == Layout::Nchw);
}

TEST_CASE("Entrée déclarée en Nhwc16 par l'appelant : une plus étroite que le seuil reste en plans",
          "[lower][passes]") {
  Graph narrow = build(input_model(24, false));
  REQUIRE(optimize(narrow, {.input_nhwc_min_channels = 64, .input_nhwc_external = true}).has_value());
  CHECK(narrow.tensors[narrow.inputs.front()].layout == Layout::Nchw);
  Graph wide = build(input_model(24, false));
  REQUIRE(optimize(wide, {.input_nhwc_min_channels = 24, .input_nhwc_external = true}).has_value());
  CHECK(wide.tensors[wide.inputs.front()].layout == Layout::Nhwc16);
}
