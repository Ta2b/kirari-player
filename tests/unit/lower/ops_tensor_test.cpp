// Element-wise and shape operations: values computed by hand.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "kernels/ref/half.h"
#include "lower/passes.h"
#include "test_util.h"

using kirari::Refusal;
using kirari::RefusalCode;
using namespace kirari::lower;
using kirari::kernels::ref::round_to_half;
using namespace kirari::lower::test;

namespace {

constexpr std::int64_t kMin = std::numeric_limits<std::int64_t>::min();
constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();

Value ints(Dims dims, std::vector<std::int64_t> values) {
  return Value{.type = DataType::I64, .dims = std::move(dims), .i = std::move(values)};
}

// Single-node graph: x as input, the other operands as constants already set in m.
Value run_node(ModelBuilder& m, const Value& x, std::string_view op,
               std::initializer_list<std::string_view> inputs,
               std::initializer_list<ProtoWriter> attrs = {}) {
  m.input("x", x.dims, x.type == DataType::I64 ? onnx::kInt64 : onnx::kFloat)
      .node(op, inputs, {"y"}, attrs)
      .output("y");
  return execute1(build(m), {{.name = "x", .value = x}});
}

std::expected<std::vector<NamedValue>, kirari::Refusal> try_run(
    ModelBuilder& m, const Value& x, std::string_view op, std::initializer_list<std::string_view> inputs,
    std::initializer_list<ProtoWriter> attrs = {}) {
  m.input("x", x.dims, x.type == DataType::I64 ? onnx::kInt64 : onnx::kFloat)
      .node(op, inputs, {"y"}, attrs)
      .output("y");
  const Graph graph = build(m);
  return run(graph, std::vector<NamedValue>{{.name = "x", .value = x}});
}

}  // namespace

TEST_CASE("Add: broadcast of different ranks", "[lower][ops][elementwise]") {
  const Value a = floats({2, 3, 1}, {1, 2, 3, 4, 5, 6});
  ModelBuilder m;
  m.weight("b", {1, 4}, {10, 20, 30, 40});
  const Value y = run_node(m, a, "Add", {"x", "b"});
  REQUIRE(y.dims == Dims{2, 3, 4});
  for (std::size_t i = 0; i < 6; ++i) {
    for (std::size_t k = 0; k < 4; ++k)
      CHECK(y.f[(i * 4) + k] == a.f[i] + (10.0F * static_cast<float>(k + 1)));
  }
  ModelBuilder bad;
  bad.weight("b", {3}, {1, 2, 3});
  bad.input("x", {2, 2}).node("Add", {"x", "b"}, {"y"}).output("y");
  CHECK(refusal(bad).code == RefusalCode::ShapeInvalid);
}

TEST_CASE("Sub, Mul, Div by a scalar", "[lower][ops][elementwise]") {
  const Value x = floats({4}, {1, -2, 3, 8});
  for (const auto& [op, expected] : std::vector<std::pair<std::string_view, std::vector<float>>>{
           {"Sub", {-1, -4, 1, 6}}, {"Mul", {2, -4, 6, 16}}, {"Div", {0.5F, -1, 1.5F, 4}}}) {
    ModelBuilder m;
    m.weight("two", {}, {2});
    CHECK(run_node(m, x, op, {"x", "two"}).f == expected);
  }
}

TEST_CASE("Activations: Relu, LeakyRelu, PRelu, Sigmoid, Tanh, Clip", "[lower][ops][elementwise]") {
  const Value x = floats({1, 3, 1, 2}, {-2, 1, -0.5F, 0, 3, -4});
  ModelBuilder relu;
  CHECK(run_node(relu, x, "Relu", {"x"}).f == std::vector<float>{0, 1, 0, 0, 3, 0});
  ModelBuilder leaky;
  CHECK(run_node(leaky, x, "LeakyRelu", {"x"}, {attr_float("alpha", 0.25F)}).f ==
        std::vector<float>{-0.5F, 1, -0.125F, 0, 3, -1});
  ModelBuilder leaky_default;
  CHECK(run_node(leaky_default, x, "LeakyRelu", {"x"}).f[0] == -2 * 0.01F);
  ModelBuilder prelu;
  prelu.weight("slope", {3, 1, 1}, {0.5F, 2, -1});
  CHECK(run_node(prelu, x, "PRelu", {"x", "slope"}).f == std::vector<float>{-1, 1, -1, 0, 3, 4});
  ModelBuilder sigmoid;
  const Value s = run_node(sigmoid, x, "Sigmoid", {"x"});
  ModelBuilder tanh_model;
  const Value t = run_node(tanh_model, x, "Tanh", {"x"});
  for (std::size_t k = 0; k < x.f.size(); ++k) {
    CHECK(std::abs(s.f[k] - (1.0F / (1.0F + std::exp(-x.f[k])))) < 1e-7F);
    CHECK(std::abs(t.f[k] - std::tanh(x.f[k])) < 1e-7F);
  }
  ModelBuilder clip;
  clip.weight("lo", {}, {-1}).weight("hi", {}, {2});
  CHECK(run_node(clip, x, "Clip", {"x", "lo", "hi"}).f == std::vector<float>{-1, 1, -0.5F, 0, 2, -1});
  ModelBuilder clip_hi;
  clip_hi.weight("hi", {}, {0.5F});
  CHECK(run_node(clip_hi, x, "Clip", {"x", "", "hi"}).f == std::vector<float>{-2, 0.5F, -0.5F, 0, 0.5F, -4});
}

TEST_CASE("Cast: F16 rounds, integers truncated, non-finite refused", "[lower][ops][elementwise]") {
  const Value x = floats({3}, {1.0F + std::ldexp(1.0F, -12), 2.7F, -2.7F});
  ModelBuilder half;
  const Value h = run_node(half, x, "Cast", {"x"}, {attr_int("to", onnx::kFloat16)});
  CHECK(h.type == DataType::F16);
  CHECK(h.f == std::vector<float>{1.0F, round_to_half(2.7F), round_to_half(-2.7F)});
  ModelBuilder to_int;
  const Value i = run_node(to_int, x, "Cast", {"x"}, {attr_int("to", onnx::kInt64)});
  CHECK(i.i == std::vector<std::int64_t>{1, 2, -2});
  ModelBuilder nan;
  auto refused = try_run(nan, floats({1}, {std::numeric_limits<float>::infinity()}), "Cast", {"x"},
                         {attr_int("to", onnx::kInt64)});
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::GraphInvalid);
  ModelBuilder dbl;
  dbl.input("x", {1}).node("Cast", {"x"}, {"y"}, {attr_int("to", 11)}).output("y");
  CHECK(refusal(dbl).code == RefusalCode::OnnxUnsupported);
}

TEST_CASE("Cast to bool: non-zero is true, as ONNX says", "[lower][ops][elementwise]") {
  ModelBuilder m;
  m.input("x", {4})
      .node("Cast", {"x"}, {"b"}, {attr_int("to", onnx::kBool)})
      .node("Cast", {"b"}, {"y"}, {attr_int("to", onnx::kFloat)})
      .output("y");
  const Graph graph = build(m);
  const Value y = execute1(graph, {{.name = "x", .value = floats({4}, {0.5F, 2.0F, -0.3F, 0.0F})}});
  CHECK(y.f == std::vector<float>{1, 1, 1, 0});
}

TEST_CASE("Cast to bool: not removed as a no-op on integers that are not 0 or 1", "[lower][passes]") {
  ModelBuilder m;
  m.input("x", {3})
      .ints("n", {2, 0, -3})
      .node("Cast", {"n"}, {"b"}, {attr_int("to", onnx::kBool)})
      .node("Cast", {"b"}, {"bf"}, {attr_int("to", onnx::kFloat)})
      .node("Mul", {"x", "bf"}, {"y"})
      .output("y");
  Graph graph = build(m);
  REQUIRE(optimize(graph));
  const Value y = execute1(graph, {{.name = "x", .value = floats({3}, {5.0F, 5.0F, 5.0F})}});
  CHECK(y.f == std::vector<float>{5, 0, 5});
}

TEST_CASE("Integers: Div and Mod refuse division by zero and overflow", "[lower][ops][elementwise]") {
  ModelBuilder div;
  div.ints("d", {2, 0});
  auto by_zero = try_run(div, ints({2}, {7, 7}), "Div", {"x", "d"});
  REQUIRE_FALSE(by_zero);
  CHECK(by_zero.error().code == RefusalCode::GraphInvalid);
  ModelBuilder overflow;
  overflow.ints("d", {-1});
  CHECK_FALSE(try_run(overflow, ints({1}, {kMin}), "Div", {"x", "d"}));

  ModelBuilder floor_mod;
  floor_mod.ints("d", {3, -3, 3});
  CHECK(run_node(floor_mod, ints({3}, {-7, 7, 7}), "Mod", {"x", "d"}).i ==
        std::vector<std::int64_t>{2, -2, 1});
  ModelBuilder c_mod;
  c_mod.ints("d", {3, -3});
  CHECK(run_node(c_mod, ints({2}, {-7, 7}), "Mod", {"x", "d"}, {attr_int("fmod", 1)}).i ==
        std::vector<std::int64_t>{-1, 1});
}

TEST_CASE("Integers: Add, Sub and Mul refuse overflow instead of wrapping", "[lower][ops][elementwise]") {
  struct Case {
    std::string_view op;
    std::int64_t a;
    std::int64_t b;
    bool overflows;
  };
  const std::vector<Case> cases{
      {"Add", kMax, 1, true},
      {"Add", kMin, -1, true},
      {"Add", kMax, -1, false},
      {"Sub", kMin, 1, true},
      {"Sub", kMax, -1, true},
      {"Sub", -1, kMax, false},
      {"Mul", kMin, -1, true},
      {"Mul", -1, kMin, true},
      {"Mul", std::int64_t{1} << 32, std::int64_t{1} << 30, false},
      {"Mul", std::int64_t{1} << 32, std::int64_t{1} << 31, true},  // 2^63
      {"Mul", 3037000500, 3037000500, true},                        // just beyond the square root of 2^63
      {"Mul", -3037000499, 3037000499, false},
  };
  for (const Case& c : cases) {
    INFO(c.op << " " << c.a << " " << c.b);
    ModelBuilder m;
    m.ints("d", {c.b});
    auto out = try_run(m, ints({1}, {c.a}), c.op, {"x", "d"});
    CHECK(out.has_value() != c.overflows);
    if (!c.overflows && out) {
      const std::int64_t expected = c.op == "Add" ? c.a + c.b : c.op == "Sub" ? c.a - c.b : c.a * c.b;
      CHECK((*out)[0].value.i == std::vector<std::int64_t>{expected});
    }
  }
}

TEST_CASE("Integers: Neg refuses the value without an opposite", "[lower][ops][elementwise]") {
  ModelBuilder m;
  CHECK_FALSE(try_run(m, ints({2}, {1, kMin}), "Neg", {"x"}));
  ModelBuilder most;
  const auto out = try_run(most, ints({2}, {kMax, -kMax}), "Neg", {"x"});
  REQUIRE(out);
  CHECK((*out)[0].value.i == std::vector<std::int64_t>{-kMax, kMax});
}

TEST_CASE("Concat, Split and old split attributes", "[lower][ops][shape]") {
  const Value x = random_floats({1, 2, 2, 3}, 1);
  ModelBuilder concat;
  concat.weight("c", {1, 1, 2, 3}, {9, 9, 9, 9, 9, 9});
  const Value joined = run_node(concat, x, "Concat", {"x", "c", "x"}, {attr_int("axis", -3)});
  REQUIRE(joined.dims == Dims{1, 5, 2, 3});
  CHECK(std::vector<float>(joined.f.begin(), joined.f.begin() + 12) == x.f);
  CHECK(joined.f[12] == 9);

  ModelBuilder split(13);
  split.ints("sizes", {1, 2})
      .input("x", x.dims)
      .node("Split", {"x", "sizes"}, {"a", "b"}, {attr_int("axis", 3)});
  split.output("a").output("b");
  std::vector<NamedValue> parts = execute(build(split), {{.name = "x", .value = x}});
  REQUIRE(parts.size() == 2);
  CHECK(parts[0].value.dims == Dims{1, 2, 2, 1});
  CHECK(parts[1].value.dims == Dims{1, 2, 2, 2});
  CHECK(parts[0].value.f[1] == x.f[3]);
  CHECK(parts[1].value.f[0] == x.f[1]);

  // Opset 11: the split is an attribute, and the import turns it into an input.
  ModelBuilder old(11);
  old.input("x", x.dims).node("Split", {"x"}, {"a", "b"}, {attr_int("axis", 3), attr_ints("split", {2, 1})});
  old.output("a").output("b");
  parts = execute(build(old), {{.name = "x", .value = x}});
  CHECK(parts[0].value.dims == Dims{1, 2, 2, 2});

  // Opset 18: equal parts, the last one smaller.
  ModelBuilder equal(18);
  equal.input("x", {1, 7})
      .node("Split", {"x"}, {"a", "b"}, {attr_int("axis", 1), attr_int("num_outputs", 2)});
  equal.output("a").output("b");
  parts = execute(build(equal), {{.name = "x", .value = random_floats({1, 7})}});
  CHECK(parts[0].value.dims == Dims{1, 4});
  CHECK(parts[1].value.dims == Dims{1, 3});
}

TEST_CASE("Slice: negative step, extreme bounds, step of 2", "[lower][ops][shape]") {
  const Value x = floats({1, 1, 2, 5}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
  ModelBuilder reverse;
  reverse.ints("s", {-1}).ints("e", {kMin}).ints("a", {3}).ints("st", {-1});
  CHECK(run_node(reverse, x, "Slice", {"x", "s", "e", "a", "st"}).f ==
        std::vector<float>{4, 3, 2, 1, 0, 9, 8, 7, 6, 5});
  ModelBuilder stride;
  stride.ints("s", {1, 0}).ints("e", {kMax, kMax}).ints("a", {-2, -1}).ints("st", {1, 2});
  const Value strided = run_node(stride, x, "Slice", {"x", "s", "e", "a", "st"});
  CHECK(strided.dims == Dims{1, 1, 1, 3});
  CHECK(strided.f == std::vector<float>{5, 7, 9});
  ModelBuilder empty;
  empty.ints("s", {3}).ints("e", {1}).ints("a", {3});
  CHECK(run_node(empty, x, "Slice", {"x", "s", "e", "a"}).dims == Dims{1, 1, 2, 0});

  ModelBuilder zero_step;
  zero_step.ints("s", {0}).ints("e", {2}).ints("a", {3}).ints("st", {0});
  zero_step.input("x", x.dims).node("Slice", {"x", "s", "e", "a", "st"}, {"y"}).output("y");
  CHECK(refusal(zero_step).code == RefusalCode::GraphInvalid);
  ModelBuilder twice;
  twice.ints("s", {0, 0}).ints("e", {1, 1}).ints("a", {3, -1});
  twice.input("x", x.dims).node("Slice", {"x", "s", "e", "a"}, {"y"}).output("y");
  CHECK(refusal(twice).code == RefusalCode::GraphInvalid);
}

TEST_CASE("Pad: constant, reflect, edge and negative pads", "[lower][ops][shape]") {
  const Value x = floats({1, 1, 1, 3}, {1, 2, 3});
  ModelBuilder constant;
  constant.ints("p", {0, 0, 0, 2, 0, 0, 0, 1}).weight("v", {}, {-1});
  CHECK(run_node(constant, x, "Pad", {"x", "p", "v"}).f == std::vector<float>{-1, -1, 1, 2, 3, -1});
  ModelBuilder reflect;
  reflect.ints("p", {0, 0, 0, 2, 0, 0, 0, 2});
  CHECK(run_node(reflect, x, "Pad", {"x", "p"}, {attr_string("mode", "reflect")}).f ==
        std::vector<float>{3, 2, 1, 2, 3, 2, 1});
  ModelBuilder edge;
  edge.ints("p", {0, 0, 1, 1, 0, 0, 0, 0});
  const Value e = run_node(edge, x, "Pad", {"x", "p"}, {attr_string("mode", "edge")});
  CHECK(e.dims == Dims{1, 1, 2, 4});
  CHECK(e.f == std::vector<float>{1, 1, 2, 3, 1, 1, 2, 3});
  ModelBuilder crop;
  crop.ints("p", {0, 0, 0, -1, 0, 0, 0, 1});
  CHECK(run_node(crop, x, "Pad", {"x", "p"}).f == std::vector<float>{2, 3, 0});

  ModelBuilder too_far;
  too_far.ints("p", {0, 0, 0, 3, 0, 0, 0, 0});
  too_far.input("x", x.dims).node("Pad", {"x", "p"}, {"y"}, {attr_string("mode", "reflect")}).output("y");
  CHECK(refusal(too_far).code == RefusalCode::ShapeInvalid);
  ModelBuilder wrap(19);
  wrap.ints("p", {0, 0, 0, 1, 0, 0, 0, 1});
  wrap.input("x", x.dims).node("Pad", {"x", "p"}, {"y"}, {attr_string("mode", "wrap")}).output("y");
  CHECK(refusal(wrap).code == RefusalCode::OnnxUnsupported);
}

TEST_CASE("Reshape, Transpose, Squeeze, Unsqueeze, Gather, Shape", "[lower][ops][shape]") {
  const Value x = random_floats({2, 3, 4}, 2);
  ModelBuilder reshape;
  reshape.ints("shape", {0, -1, 2});
  CHECK(run_node(reshape, x, "Reshape", {"x", "shape"}).dims == Dims{2, 6, 2});
  ModelBuilder two_free;
  two_free.ints("shape", {-1, -1});
  two_free.input("x", x.dims).node("Reshape", {"x", "shape"}, {"y"}).output("y");
  CHECK(refusal(two_free).code == RefusalCode::ShapeInvalid);

  ModelBuilder transpose;
  const Value t = run_node(transpose, x, "Transpose", {"x"}, {attr_ints("perm", {2, 0, 1})});
  CHECK(t.dims == Dims{4, 2, 3});
  CHECK(t.f[1] == x.f[4]);  // t[0, 0, 1] = x[0, 1, 0]
  ModelBuilder reversed;
  CHECK(run_node(reversed, x, "Transpose", {"x"}).dims == Dims{4, 3, 2});

  ModelBuilder unsqueeze;
  unsqueeze.ints("axes", {0, -1});
  CHECK(run_node(unsqueeze, x, "Unsqueeze", {"x", "axes"}).dims == Dims{1, 2, 3, 4, 1});
  ModelBuilder squeeze(11);
  squeeze.input("x", {1, 3, 1}).node("Squeeze", {"x"}, {"y"}, {attr_ints("axes", {0})}).output("y");
  CHECK(execute1(build(squeeze), {{.name = "x", .value = random_floats({1, 3, 1})}}).dims == Dims{3, 1});
  // Empty axes (opset 13): every dimension of 1 goes, as without axes (ONNX Runtime).
  ModelBuilder squeeze_empty(13);
  squeeze_empty.ints("axes", {});
  squeeze_empty.input("x", {1, 3, 1}).node("Squeeze", {"x", "axes"}, {"y"}).output("y");
  CHECK(execute1(build(squeeze_empty), {{.name = "x", .value = random_floats({1, 3, 1})}}).dims == Dims{3});

  ModelBuilder gather;
  gather.ints("idx", {-1, 0});
  const Value g = run_node(gather, x, "Gather", {"x", "idx"}, {attr_int("axis", 1)});
  CHECK(g.dims == Dims{2, 2, 4});
  CHECK(g.f[0] == x.f[8]);
  ModelBuilder out_of_range;
  out_of_range.ints("idx", {3});
  out_of_range.input("x", x.dims).node("Gather", {"x", "idx"}, {"y"}, {attr_int("axis", 1)}).output("y");
  CHECK(refusal(out_of_range).code == RefusalCode::GraphInvalid);

  ModelBuilder shape(15);
  const Value s = run_node(shape, x, "Shape", {"x"}, {attr_int("start", -2)});
  CHECK(s.type == DataType::I64);
  CHECK(s.i == std::vector<std::int64_t>{3, 4});
}

TEST_CASE("ReduceMean: axes, keepdims and noop_with_empty_axes", "[lower][ops][shape]") {
  const Value x = floats({1, 2, 2, 2}, {1, 2, 3, 4, 10, 20, 30, 40});
  ModelBuilder spatial(18);
  spatial.ints("axes", {2, 3});
  const Value m = run_node(spatial, x, "ReduceMean", {"x", "axes"});
  CHECK(m.dims == Dims{1, 2, 1, 1});
  CHECK(m.f == std::vector<float>{2.5F, 25.0F});
  ModelBuilder flat(13);
  const Value all = run_node(flat, x, "ReduceMean", {"x"}, {attr_int("keepdims", 0)});
  CHECK(all.dims.empty());
  CHECK(all.f == std::vector<float>{13.75F});
  ModelBuilder old(13);
  CHECK(run_node(old, x, "ReduceMean", {"x"}, {attr_ints("axes", {1})}).f ==
        std::vector<float>{5.5F, 11, 16.5F, 22});
  ModelBuilder noop(18);
  CHECK(run_node(noop, x, "ReduceMean", {"x"}, {attr_int("noop_with_empty_axes", 1)}).f == x.f);
}

// --- TemporalFix operations ---

TEST_CASE("CumSum: direction and exclusion, like ONNX's example", "[lower][ops][temporal]") {
  const Value x = floats({1, 3}, {1, 2, 3});
  const auto cum = [&](std::int64_t exclusive, std::int64_t reverse) {
    ModelBuilder m;
    m.initializer(tensor_i64("axis", {}, std::vector<std::int64_t>{1}));
    return run_node(m, x, "CumSum", {"x", "axis"},
                    {attr_int("exclusive", exclusive), attr_int("reverse", reverse)})
        .f;
  };
  CHECK(cum(0, 0) == std::vector<float>{1, 3, 6});
  CHECK(cum(1, 0) == std::vector<float>{0, 1, 3});
  CHECK(cum(0, 1) == std::vector<float>{6, 5, 3});
  CHECK(cum(1, 1) == std::vector<float>{5, 3, 0});
}

TEST_CASE("ReduceSum and ReduceL2: axes as input or as attribute", "[lower][ops][temporal]") {
  const Value x = floats({1, 2, 2}, {3, 4, -6, 8});
  ModelBuilder sum;
  sum.ints("axes", {1});
  const Value s = run_node(sum, x, "ReduceSum", {"x", "axes"}, {attr_int("keepdims", 0)});
  CHECK(s.dims == Dims{1, 2});
  CHECK(s.f == std::vector<float>{-3, 12});
  ModelBuilder l2;
  const Value n = run_node(l2, x, "ReduceL2", {"x"}, {attr_ints("axes", {2}), attr_int("keepdims", 1)});
  CHECK(n.dims == Dims{1, 2, 1});
  CHECK(n.f == std::vector<float>{5, 10});
}

TEST_CASE("GMFSS's Neg and Tile", "[lower][ops][gmfss]") {
  ModelBuilder neg;
  CHECK(run_node(neg, floats({3}, {-1.5F, 0, 2}), "Neg", {"x"}).f == std::vector<float>{1.5F, -0.0F, -2});
  ModelBuilder neg_ints;
  neg_ints.node("Neg", {"x"}, {"y"}).output("y");
  neg_ints.input("x", {2}, onnx::kInt64);
  CHECK(execute1(build(neg_ints), {{.name = "x", .value = ints({2}, {3, -4})}}).i ==
        std::vector<std::int64_t>{-3, 4});
  ModelBuilder tile;
  tile.ints("repeats", {2, 3});
  const Value t = run_node(tile, floats({2, 2}, {1, 2, 3, 4}), "Tile", {"x", "repeats"});
  CHECK(t.dims == Dims{4, 6});
  CHECK(t.f == std::vector<float>{1, 2, 1, 2, 1, 2, 3, 4, 3, 4, 3, 4, 1, 2, 1, 2, 1, 2, 3, 4, 3, 4, 3, 4});
  // A repetition whose product overflows an int64 is refused, not wrapped.
  ModelBuilder huge;
  huge.ints("repeats", {std::int64_t{1} << 62, 1});
  huge.input("x", {4, 2}).node("Tile", {"x", "repeats"}, {"y"}).output("y");
  CHECK(refusal(huge).code == RefusalCode::ShapeInvalid);
}

TEST_CASE("Abs, Expand, Equal, Where, ConstantOfShape", "[lower][ops][temporal]") {
  ModelBuilder abs;
  CHECK(run_node(abs, floats({3}, {-1.5F, 0, 2}), "Abs", {"x"}).f == std::vector<float>{1.5F, 0, 2});
  ModelBuilder expand;
  expand.ints("shape", {2, 1, 3});
  const Value e = run_node(expand, floats({2, 1}, {1, 2}), "Expand", {"x", "shape"});
  CHECK(e.dims == Dims{2, 2, 3});
  CHECK(e.f == std::vector<float>{1, 1, 1, 2, 2, 2, 1, 1, 1, 2, 2, 2});
  // Equal in I64 (0 or 1) that Where reads: the shape of a Reshape -1 rewritten by PyTorch's export.
  ModelBuilder logic;
  logic.ints("minus", {-1, -1}).ints("fill", {4, 7});
  logic.node("Equal", {"x", "minus"}, {"c"}).node("Where", {"c", "fill", "x"}, {"y"}).output("y");
  logic.input("x", {2}, onnx::kInt64);
  const Value w = execute1(build(logic), {{.name = "x", .value = ints({2}, {-1, 9})}});
  CHECK(w.i == std::vector<std::int64_t>{4, 9});
  ModelBuilder fill;
  fill.ints("shape", {2, 3}).node("ConstantOfShape", {"shape"}, {"zeros"});  // 0.0 in float by default
  const Value z = run_node(fill, floats({3}, {1, 2, 3}), "Add", {"x", "zeros"});
  CHECK(z.dims == Dims{2, 3});
  CHECK(z.f == std::vector<float>{1, 2, 3, 1, 2, 3});
  // Too large to fold (full-size TemporalFix): the Expand of the value alone, same result.
  ModelBuilder big;
  big.ints("shape", {1, 3, 1200, 1200}).node("ConstantOfShape", {"shape"}, {"zeros"});
  big.node("Add", {"x", "zeros"}, {"y"}).output("y").input("x", {1});
  Graph graph = build(big);
  REQUIRE(fold_constants(graph));
  CHECK(std::ranges::none_of(graph.nodes, [](const Node& n) { return n.op == OpKind::ConstantOfShape; }));
  CHECK(std::ranges::any_of(graph.nodes, [](const Node& n) { return n.op == OpKind::Expand; }));
  const Value b = execute1(graph, {{.name = "x", .value = floats({1}, {2})}});
  CHECK(b.dims == Dims{1, 3, 1200, 1200});
  CHECK(std::ranges::all_of(b.f, [](float v) { return v == 2.F; }));
}
