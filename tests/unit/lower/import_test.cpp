// ONNX import into the IR, then shape inference.
#include <chrono>
#include <cstdint>
#include <format>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "lower/ops.h"
#include "lower/shape.h"
#include "test_util.h"

using kirari::Refusal;
using kirari::RefusalCode;
using namespace kirari::lower;
using namespace kirari::lower::test;

namespace {

Refusal load_refusal(const ModelBuilder& m) {
  auto graph = load_onnx(m.bytes());
  REQUIRE_FALSE(graph);
  return graph.error();
}

const Tensor& tensor_named(const Graph& graph, std::string_view name) {
  const TensorId id = find_tensor(graph, name).value_or(kNoTensor);
  REQUIRE(id != kNoTensor);
  return graph.tensors[id];
}

}  // namespace

TEST_CASE("import: an unknown operator is refused with its name", "[lower][import]") {
  ModelBuilder m;
  m.input("x", {1, 4}).node("Relu", {"x"}, {"r"}).node("Einsum", {"r"}, {"y"}).output("y");
  const Refusal refused = load_refusal(m);
  CHECK(refused.code == RefusalCode::OperatorUnknown);
  CHECK(refused.detail == "Einsum");

  ModelBuilder custom;
  custom.input("x", {1, 4}).node("FusedConv", {"x"}, {"y"}, {}, "com.microsoft").output("y");
  const Refusal domain = load_refusal(custom);
  CHECK(domain.code == RefusalCode::OperatorUnknown);
  CHECK(domain.detail == "com.microsoft:FusedConv");

  // An IR operator name in another domain stays unknown.
  ModelBuilder relu_elsewhere;
  relu_elsewhere.input("x", {1}).node("Relu", {"x"}, {"y"}, {}, "ai.onnx.ml").output("y");
  CHECK(load_refusal(relu_elsewhere).code == RefusalCode::OperatorUnknown);
}

TEST_CASE("import: each operator of the IR's set is recognized", "[lower][import]") {
  for (const std::string_view op :
       {"Conv",      "ConvTranspose", "Add",       "Sub",          "Mul",          "Div",    "Relu",
        "LeakyRelu", "PRelu",         "Sigmoid",   "Tanh",         "Clip",         "Concat", "Slice",
        "Split",     "Reshape",       "Transpose", "DepthToSpace", "SpaceToDepth", "Resize", "GridSample",
        "Pad",       "Cast",          "Identity",  "ReduceMean",   "AveragePool"}) {
    INFO(op);
    CHECK(op_from_onnx(op));
  }
  CHECK_FALSE(op_from_onnx("Constant"));  // turned into a constant tensor at import
  CHECK_FALSE(op_from_onnx("Einsum"));
}

TEST_CASE("import: a LumaChroma node from a file, without the pass's attributes, is refused",
          "[lower][import]") {
  ModelBuilder m;
  m.input("rgb", {1, 3, 2, 2})
      .input("luma", {1, 1, 4, 4})
      .node("LumaChroma", {"rgb", "luma"}, {"y"})
      .output("y");
  CHECK(refusal(m).code == RefusalCode::OperatorUnknown);
  ModelBuilder internal;
  internal.input("rgb", {1, 3, 2, 2})
      .input("luma", {1, 1, 4, 4})
      .node("LumaChroma", {"rgb", "luma"}, {"y"}, {}, kInternalDomain)
      .output("y");
  CHECK(refusal(internal).code == RefusalCode::GraphInvalid);
}

// The internal operators are written by the import's own rewrites, never read from a file under their name.
TEST_CASE("import: an internal operator named in the default domain is refused", "[lower][import]") {
  CHECK_FALSE(op_from_onnx("FakeQuantInt8"));
  CHECK_FALSE(op_from_onnx("LumaChroma"));
  CHECK(op_from_onnx("FakeQuantInt8", true) == OpKind::FakeQuantInt8);
  CHECK_FALSE(op_from_onnx("Relu", true));
  ModelBuilder m;
  m.input("x", {1, 4}).initializer(tensor_f32("s", {}, std::vector<float>{0.1F}));
  m.node("FakeQuantInt8", {"x", "s"}, {"y"}).output("y");
  const Refusal refused = refusal(m);
  CHECK(refused.code == RefusalCode::OperatorUnknown);
  CHECK(refused.detail == "FakeQuantInt8");
  ModelBuilder relu_internal;
  relu_internal.input("x", {1}).node("Relu", {"x"}, {"y"}, {}, kInternalDomain).output("y");
  CHECK(refusal(relu_internal).code == RefusalCode::OperatorUnknown);
}

TEST_CASE("import: opsets outside the known range refused", "[lower][import]") {
  for (const std::int64_t opset : {kMinOpset - 1, kMaxOpset + 1}) {
    ModelBuilder m(opset);
    m.input("x", {1}).node("Relu", {"x"}, {"y"}).output("y");
    CHECK(load_refusal(m).code == RefusalCode::OnnxUnsupported);
  }
  ModelBuilder none;
  none.input("x", {1}).node("Relu", {"x"}, {"y"}).output("y");
  ProtoWriter model;
  model.message(7, none.graph()).message(8, ProtoWriter{}.bytes(1, "com.microsoft").varint(2, 1));
  CHECK(load_onnx(model.data()).error().code == RefusalCode::OnnxUnsupported);  // no ONNX opset
}

TEST_CASE("import: Constant nodes turned into constant tensors", "[lower][import]") {
  ModelBuilder m;
  m.input("x", {2})
      .node("Constant", {}, {"k"}, {attr_tensor("value", tensor_f32("", {2}, std::vector<float>{3, 4}))})
      .node("Constant", {}, {"s"}, {attr_float("value_float", 0.5F)})
      .node("Constant", {}, {"axes"}, {attr_ints("value_ints", {0})})
      .node("Mul", {"x", "k"}, {"m"})
      .node("Mul", {"m", "s"}, {"y"})
      .output("y");
  const Graph graph = build(m);
  CHECK(graph.nodes.size() == 2);
  CHECK(tensor_named(graph, "k").kind == TensorKind::Constant);
  CHECK(tensor_named(graph, "k").value.f == std::vector<float>{3, 4});
  CHECK(tensor_named(graph, "s").value.dims.empty());
  CHECK(tensor_named(graph, "axes").value.i == std::vector<std::int64_t>{0});
  CHECK(execute1(graph, {{.name = "x", .value = floats({2}, {1, 2})}}).f == std::vector<float>{1.5F, 4});

  ModelBuilder sparse;
  sparse.input("x", {1}).node("Constant", {}, {"k"}, {attr_string("value_string", "a")}).output("k");
  CHECK(load_refusal(sparse).code == RefusalCode::OnnxUnsupported);
}

// An input that also appears among the initializers is a weight.
TEST_CASE("import: an input that is also an initializer is a weight", "[lower][import]") {
  ModelBuilder m;
  m.input("w", {2}).input("x", {2}).weight("w", {2}, {5, 6}).node("Add", {"x", "w"}, {"y"}).output("y");
  const Graph graph = build(m);
  REQUIRE(graph.inputs.size() == 1);
  CHECK(graph.tensors[graph.inputs[0]].name == "x");
  CHECK(tensor_named(graph, "w").kind == TensorKind::Constant);
}

TEST_CASE("import: a shuffled file keeps the order of the repeated passes, in linear time",
          "[lower][import]") {
  // The order returned is that of the old sort (repeated passes in file order): pass 0 "a" and "d" (d follows
  // a in the file), pass 1 "b", pass 2 "c" then "y".
  ModelBuilder mixed;
  mixed.input("x", {3})
      .node("Relu", {"b"}, {"c"})
      .node("Sigmoid", {"a"}, {"b"})
      .node("Tanh", {"x"}, {"a"})
      .node("Relu", {"a"}, {"d"})
      .node("Add", {"c", "d"}, {"y"})
      .output("y");
  const Graph graph = build(mixed);
  REQUIRE(graph.nodes.size() == 5);
  std::vector<std::string> made;
  for (const Node& node : graph.nodes) made.push_back(graph.tensors[node.outputs[0]].name);
  CHECK(made == std::vector<std::string>{"a", "d", "b", "c", "y"});

  // 20,000 Relu in reverse order: the sort by passes made 20,000 of them, that is 200 million visits.
  constexpr int kCount = 20'000;
  ModelBuilder reversed;
  reversed.input("t0", {3});
  for (int n = kCount; n >= 1; --n)
    reversed.node("Relu", {std::format("t{}", n - 1)}, {std::format("t{}", n)});
  reversed.output(std::format("t{}", kCount));
  const auto started = std::chrono::steady_clock::now();
  const Graph chain = build(reversed);
  const auto spent = std::chrono::steady_clock::now() - started;
  REQUIRE(chain.nodes.size() == kCount);
  CHECK(chain.tensors[chain.nodes.front().outputs[0]].name == "t1");
  CHECK(chain.tensors[chain.nodes.back().outputs[0]].name == std::format("t{}", kCount));
  INFO("import: " << std::chrono::duration_cast<std::chrono::milliseconds>(spent).count() << " ms");
  CHECK(spent < std::chrono::seconds(20));
}

TEST_CASE("import: node order restored, cycles and missing references refused", "[lower][import]") {
  ModelBuilder reversed;
  reversed.input("x", {3}).node("Relu", {"a"}, {"y"}).node("Sigmoid", {"x"}, {"a"}).output("y");
  const Graph graph = build(reversed);
  REQUIRE(graph.nodes.size() == 2);
  CHECK(graph.nodes[0].op == OpKind::Sigmoid);
  CHECK(graph.nodes[1].op == OpKind::Relu);

  ModelBuilder cycle;
  cycle.input("x", {3}).node("Add", {"x", "b"}, {"a"}).node("Relu", {"a"}, {"b"}).output("b");
  CHECK(load_refusal(cycle).code == RefusalCode::GraphInvalid);

  ModelBuilder missing;
  missing.input("x", {3}).node("Add", {"x", "ghost"}, {"y"}).output("y");
  CHECK(load_refusal(missing).code == RefusalCode::GraphInvalid);

  ModelBuilder twice;
  twice.input("x", {3}).node("Relu", {"x"}, {"y"}).node("Tanh", {"x"}, {"y"}).output("y");
  CHECK(load_refusal(twice).code == RefusalCode::GraphInvalid);

  ModelBuilder no_output;
  no_output.input("x", {3}).node("Relu", {"x"}, {"y"});
  CHECK(load_refusal(no_output).code == RefusalCode::GraphInvalid);

  ModelBuilder arity;
  arity.input("x", {3}).node("Relu", {"x", "x"}, {"y"}).output("y");
  CHECK(load_refusal(arity).code == RefusalCode::GraphInvalid);
}

TEST_CASE("import: attributes of old opsets passed as inputs", "[lower][import]") {
  ModelBuilder unsqueeze(11);
  unsqueeze.input("x", {3}).node("Unsqueeze", {"x"}, {"y"}, {attr_ints("axes", {0, 2})}).output("y");
  const Graph graph = build(unsqueeze);
  REQUIRE(graph.nodes[0].inputs.size() == 2);
  CHECK(graph.tensors[graph.nodes[0].inputs[1]].value.i == std::vector<std::int64_t>{0, 2});
  CHECK(graph.tensors[graph.nodes[0].outputs[0]].dims == Dims{1, 3, 1});

  // In a recent opset, axes is an input: the attribute is refused.
  ModelBuilder modern(13);
  modern.input("x", {3}).node("Unsqueeze", {"x"}, {"y"}, {attr_ints("axes", {0})}).output("y");
  CHECK(load_refusal(modern).code == RefusalCode::GraphInvalid);
}

TEST_CASE("shapes: symbolic input to give, then checked", "[lower][shape]") {
  ModelBuilder m;
  m.input("x", {1, 3, -1, -1}).node("Relu", {"x"}, {"y"}).output("y");
  CHECK(refusal(m).code == RefusalCode::ShapeInvalid);
  CHECK(refusal(m, {{.name = "x", .dims = {1, 4, 8, 8}}}).code ==
        RefusalCode::ShapeInvalid);  // channel declared 3
  CHECK(refusal(m, {{.name = "x", .dims = {1, 3, 8}}}).code == RefusalCode::ShapeInvalid);     // rank
  CHECK(refusal(m, {{.name = "z", .dims = {1, 3, 8, 8}}}).code == RefusalCode::GraphInvalid);  // name
  CHECK(refusal(m, {{.name = "x", .dims = {1, 3, 1 << 25, 1}}}).code == RefusalCode::ShapeInvalid);
  CHECK(refusal(m, {{.name = "x", .dims = {1, 3, 1 << 20, 1 << 20}}}).code == RefusalCode::ShapeInvalid);
  const Graph graph = build(m, {{.name = "x", .dims = {1, 3, 8, 6}}});
  CHECK(tensor_named(graph, "y").dims == Dims{1, 3, 8, 6});
  CHECK(tensor_named(graph, "y").known);
}

TEST_CASE("shapes: Reshape and Resize whose parameters derive from Shape", "[lower][shape]") {
  // Output size computed in the graph: Shape -> Slice -> Mul -> Concat -> Resize.
  ModelBuilder m;
  m.input("x", {1, 3, -1, -1})
      .ints("s", {2})
      .ints("e", {4})
      .ints("two", {2})
      .ints("nc", {1, 3})
      .ints("flat", {0, 0, -1})
      .node("Shape", {"x"}, {"shape"})
      .node("Slice", {"shape", "s", "e"}, {"hw"})
      .node("Mul", {"hw", "two"}, {"hw2"})
      .node("Concat", {"nc", "hw2"}, {"sizes"}, {attr_int("axis", 0)})
      .node("Resize", {"x", "", "", "sizes"}, {"big"})
      .node("Reshape", {"big", "flat"}, {"y"})
      .output("y");
  const Graph graph = build(m, {{.name = "x", .dims = {1, 3, 5, 7}}});
  CHECK(tensor_named(graph, "sizes").dims == Dims{4});
  CHECK(tensor_named(graph, "big").dims == Dims{1, 3, 10, 14});
  CHECK(tensor_named(graph, "y").dims == Dims{1, 3, 140});
  // Shape values stay activations: only folding makes them constant.
  CHECK(tensor_named(graph, "sizes").kind == TensorKind::Activation);
  const Value y = execute1(graph, {{.name = "x", .value = random_floats({1, 3, 5, 7})}});
  CHECK(y.dims == Dims{1, 3, 140});
}

TEST_CASE("shapes: an impossible shape is refused at the faulty node", "[lower][shape]") {
  ModelBuilder m;
  m.input("x", {1, 3, 4, 4}).weight("w", {8, 2, 3, 3}, std::vector<float>(144, 0.0F));
  m.node("Conv", {"x", "w"}, {"y"}).output("y");
  const Refusal refused = refusal(m);
  CHECK(refused.code == RefusalCode::ShapeInvalid);
  CHECK(refused.detail.find("Conv") != std::string::npos);
}

TEST_CASE("shapes: LayerNormalization without a scale is refused, as ONNX requires", "[lower][import]") {
  // The scale is mandatory (opset 17): without it, the normalization would read an absent input.
  const auto inferred = [](const ModelBuilder& m) {
    auto graph = load_onnx(m.bytes());
    REQUIRE(graph);
    return infer_shapes(*graph).has_value();
  };
  ModelBuilder alone;
  alone.input("x", {1, 4, 8}).node("LayerNormalization", {"x"}, {"y"}, {attr_int("axis", -1)}).output("y");
  CHECK_FALSE(inferred(alone));

  ModelBuilder scaled;
  scaled.input("x", {1, 4, 8})
      .weight("scale", {8}, std::vector<float>(8, 1.F))
      .node("LayerNormalization", {"x", "scale"}, {"y"}, {attr_int("axis", -1)})
      .output("y");
  CHECK(inferred(scaled));

  // A scale of a size other than the normalized axes, or of a larger rank, would be read out of bounds.
  for (const std::vector<std::int64_t>& dims :
       {std::vector<std::int64_t>{4}, std::vector<std::int64_t>{2, 1, 8}, std::vector<std::int64_t>{4, 8}}) {
    std::int64_t count = 1;
    for (const std::int64_t d : dims) count *= d;
    ModelBuilder wrong;
    wrong.input("x", {1, 4, 8})
        .weight("scale", dims, std::vector<float>(static_cast<std::size_t>(count), 1.F))
        .node("LayerNormalization", {"x", "scale"}, {"y"}, {attr_int("axis", -1)})
        .output("y");
    CHECK_FALSE(inferred(wrong));
  }
  ModelBuilder spread;  // broadcast: a 1 on a normalized axis stays allowed
  spread.input("x", {1, 4, 8})
      .weight("scale", {1, 8}, std::vector<float>(8, 1.F))
      .node("LayerNormalization", {"x", "scale"}, {"y"}, {attr_int("axis", -2)})
      .output("y");
  CHECK(inferred(spread));
}

TEST_CASE("shapes: Softmax before opset 13 is taken on a single axis only", "[lower][import]") {
  // Before opset 13, Softmax normalizes x[axis:] as one block; the per-axis computation only holds if this
  // block is the axis itself.
  const auto inferred = [](std::int64_t opset, std::vector<std::int64_t> dims, std::int64_t axis) {
    ModelBuilder m(opset);
    m.input("x", std::move(dims)).node("Softmax", {"x"}, {"y"}, {attr_int("axis", axis)}).output("y");
    auto graph = load_onnx(m.bytes());
    REQUIRE(graph);
    return infer_shapes(*graph).has_value();
  };
  CHECK_FALSE(inferred(11, {1, 4, 8}, 1));  // [4, 8] as one block: refused
  CHECK(inferred(11, {1, 4, 8}, -1));       // the last axis: the same computation
  CHECK(inferred(11, {1, 4, 1}, 1));        // the following axes of size 1
  CHECK(inferred(13, {1, 4, 8}, 1));        // from opset 13: the axis alone
}
