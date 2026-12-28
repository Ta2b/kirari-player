// The end of a network that enlarges its image, a Conv, its DepthToSpace of two by two and a last Conv, made
// one Conv (join_last_convs): the interpreter gives the same image, its outermost pixels included.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "kernels/ref/half.h"
#include "lower/describe.h"
#include "lower/passes.h"
#include "test_util.h"

using namespace kirari::lower;
using namespace kirari::lower::test;
using kirari::kernels::ref::round_to_half;

namespace {

struct End {
  std::string_view mode = "DCR";
  std::int64_t inputs = 16;
  std::int64_t middle = 16;  // channels of the enlarged image between both layers
  std::int64_t colours = 3;
  bool biases = true;
  std::string_view before;   // an activation of what a 1 × 1 Conv makes of the input
  std::string_view between;  // of the image between both
  std::string_view after;    // of the output
  bool read = false;         // the image between both is an output too
  std::int64_t pad = 1;      // of the last layer
  std::int64_t n = 1, h = 5, w = 6;
};

ModelBuilder end_of(const End& end) {
  ModelBuilder m(17);
  const auto pads = [](std::int64_t p) { return attr_ints("pads", {p, p, p, p}); };
  const std::int64_t wide = 4 * end.middle;
  m.input("x", {end.n, end.inputs, end.h, end.w})
      .weight("w1", {wide, end.inputs, 3, 3},
              sequence(static_cast<std::size_t>(wide * end.inputs * 9), -0.1F, 0.1F, 61))
      .weight("b1", {wide}, sequence(static_cast<std::size_t>(wide), -0.2F, 0.2F, 62))
      .weight("w2", {end.colours, end.middle, 3, 3},
              sequence(static_cast<std::size_t>(end.colours * end.middle * 9), -0.2F, 0.2F, 63))
      .weight("b2", {end.colours}, sequence(static_cast<std::size_t>(end.colours), -0.2F, 0.6F, 64));
  std::string last = "x";
  const auto activation = [&](std::string_view op, const std::string& name) {
    if (op.empty()) return;
    m.node(op, {last}, {name});
    last = name;
  };
  const auto conv = [&](const std::string& weights, const std::string& bias, std::int64_t pad,
                        const std::string& name) {
    if (end.biases) m.node("Conv", {last, weights, bias}, {name}, {pads(pad)});
    if (!end.biases) m.node("Conv", {last, weights}, {name}, {pads(pad)});
    last = name;
  };
  if (!end.before.empty()) {
    m.weight("w0", {end.inputs, end.inputs, 1, 1},
             sequence(static_cast<std::size_t>(end.inputs * end.inputs), -0.3F, 0.3F, 68));
    // Read by another layer too, so that the activation goes to its reader and not to this Conv.
    m.node("Conv", {"x", "w0"}, {"c0"}).node("Conv", {"c0", "w0"}, {"beside"}).output("beside");
    last = "c0";
    activation(end.before, "a0");
  }
  conv("w1", "b1", 1, "c1");
  m.node("DepthToSpace", {last}, {"s"}, {attr_int("blocksize", 2), attr_string("mode", end.mode)});
  last = "s";
  if (end.read) m.output("s");
  activation(end.between, "a1");
  conv("w2", "b2", end.pad, "c2");
  activation(end.after, "a2");
  m.output(last);
  return m;
}

// The graph once optimized, whose outputs are those of the one before; `joined` pairs were made one.
Graph check(const End& end, int joined) {
  INFO(end.mode << ", " << end.inputs << " → " << end.middle << " → " << end.colours << ", " << end.h << " × "
                << end.w << ", '" << end.before << "' '" << end.between << "' '" << end.after << "'");
  const Graph before = build(end_of(end));
  Graph after = before;
  const auto stats = optimize(after);
  if (!stats) FAIL("refusal " << kirari::name(stats.error().code) << ": " << stats.error().detail);
  CHECK(stats->joined == joined);
  const std::vector<NamedValue> x{
      {.name = "x", .value = random_floats({end.n, end.inputs, end.h, end.w}, 65)}};
  const std::vector<NamedValue> expected = execute(before, x);
  const std::vector<NamedValue> got = execute(after, x);
  REQUIRE(got.size() == expected.size());
  for (std::size_t k = 0; k < got.size(); ++k) {
    REQUIRE(got[k].value.dims == expected[k].value.dims);
    CHECK(max_abs_diff(got[k].value.f, expected[k].value.f) < 1e-5F);
  }
  return after;
}

const ConvAttrs& last_conv(const Graph& graph, std::size_t nodes = 1) {
  REQUIRE(graph.nodes.size() == nodes);
  return std::get<ConvAttrs>(graph.nodes.back().attrs);
}

}  // namespace

TEST_CASE("Joined end: one Conv gives the image of the two, its outermost pixels included",
          "[lower][passes]") {
  for (const std::string_view mode : {"DCR", "CRD"})
    for (const auto& [h, w] : {std::array<std::int64_t, 2>{5, 6}, {1, 1}, {1, 7}, {2, 1}, {8, 3}}) {
      const Graph graph = check({.mode = mode, .h = h, .w = w}, 1);
      const ConvAttrs& conv = last_conv(graph);
      CHECK(conv.kernel == Pair{5, 5});
      CHECK(conv.pads == Quad{2, 2, 2, 2});
      CHECK(conv.epilogue.space == 2);
      CHECK(graph.tensors[graph.nodes[0].inputs[kConvRim]].dims == Dims{16, 3, 16 * 25 + 1});
      CHECK(describe_nodes(graph).contains("+rim"));
    }
  (void)check({.biases = false}, 1);
  (void)check({.middle = 32, .colours = 4, .n = 2}, 1);
  (void)check({.colours = 1}, 1);
}

TEST_CASE("Joined end: the activations on both sides stay with the Conv", "[lower][passes]") {
  const Graph graph = check({.before = "LeakyRelu", .after = "Relu"}, 1);
  const ConvAttrs& conv = last_conv(graph, 3);
  CHECK(conv.epilogue.space == 2);
  CHECK(conv.epilogue.act == Activation::Relu);
  CHECK(conv.in_slope == 0.01F);  // the slope of ONNX by default
}

TEST_CASE("Joined end: two Convs that are not one stay two", "[lower][passes]") {
  (void)check({.between = "Relu"}, 0);
  (void)check({.read = true}, 0);
  (void)check({.pad = 0}, 0);
  (void)check({.colours = 5}, 0);
  // 4 × 4 × 16 and 4 × 3 × 4 inputs times 9 for the two, 4 × 3 × 16 times 25 for one.
  (void)check({.middle = 4}, 0);
}

TEST_CASE("Joined end: the weights of a float16 graph are halves", "[lower][passes]") {
  ModelBuilder m;
  m.input("x", {1, 16, 4, 4}, onnx::kFloat16)
      .initializer(tensor_f16("w1", {64, 16, 3, 3}, sequence(9216, -0.1F, 0.1F, 66)))
      .initializer(tensor_f16("w2", {3, 16, 3, 3}, sequence(432, -0.2F, 0.2F, 67)))
      .node("Conv", {"x", "w1"}, {"c"}, {attr_ints("pads", {1, 1, 1, 1})})
      .node("DepthToSpace", {"c"}, {"s"}, {attr_int("blocksize", 2)})
      .node("Conv", {"s", "w2"}, {"y"}, {attr_ints("pads", {1, 1, 1, 1})})
      .output("y", onnx::kFloat16);
  for (const bool halves : {true, false}) {
    Graph graph = build(m);
    const auto stats = optimize(graph, {.float16 = halves});
    REQUIRE(stats);
    CHECK(stats->joined == 1);
    const auto rounded = [&](std::size_t input) {
      return std::ranges::all_of(graph.tensors[graph.nodes[0].inputs[input]].value.f,
                                 [](float v) { return v == round_to_half(v); });
    };
    CHECK(rounded(kConvW) == halves);
    CHECK(rounded(kConvRim) == halves);
  }
}
