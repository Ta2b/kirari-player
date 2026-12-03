// Opérations de GMFlow (graphe « paire » de GMFSS) : valeurs calculées à la main.
#include <cmath>
#include <cstdint>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "test_util.h"

using Catch::Approx;
using namespace kirari::lower;
using namespace kirari::lower::test;

namespace {

Value run_node(ModelBuilder& m, const Value& x, std::string_view op,
               std::initializer_list<std::string_view> inputs,
               std::initializer_list<ProtoWriter> attrs = {}) {
  m.input("x", x.dims, x.type == DataType::I64 ? onnx::kInt64 : onnx::kFloat)
      .node(op, inputs, {"y"}, attrs)
      .output("y");
  return execute1(build(m), {{.name = "x", .value = x}});
}

void check_near(const std::vector<float>& got, const std::vector<float>& want) {
  REQUIRE(got.size() == want.size());
  for (std::size_t k = 0; k < got.size(); ++k) CHECK(got[k] == Approx(want[k]).margin(1e-5));
}

}  // namespace

TEST_CASE("MatMul : lots diffusés", "[lower][ops][gmfss]") {
  ModelBuilder m;
  // b de forme [2, 2] diffusé sur les deux lots de x [2, 1, 2].
  m.weight("b", {2, 2}, {1, 2, 3, 4});
  const Value y = run_node(m, floats({2, 1, 2}, {1, 0, 1, 1}), "MatMul", {"x", "b"});
  CHECK(y.dims == Dims{2, 1, 2});
  CHECK(y.f == std::vector<float>{1, 2, 4, 6});
}

TEST_CASE("Softmax, LayerNormalization, InstanceNormalization", "[lower][ops][gmfss]") {
  ModelBuilder soft;
  const Value s = run_node(soft, floats({1, 3}, {0, 0, std::log(2.0F)}), "Softmax", {"x"});
  check_near(s.f, {0.25F, 0.25F, 0.5F});
  ModelBuilder layer;
  layer.weight("scale", {2}, {2, 1}).weight("bias", {2}, {0, 1});
  const Value l = run_node(layer, floats({2, 2}, {1, 3, 4, 6}), "LayerNormalization", {"x", "scale", "bias"},
                           {attr_float("epsilon", 0.0F)});
  check_near(l.f, {-2, 2, -2, 2});  // chaque ligne : (−1, 1) mis à l'échelle (2, 1) puis décalé (0, 1)
  ModelBuilder inst;
  inst.weight("scale", {2}, {1, 3}).weight("bias", {2}, {0, -1});
  const Value i = run_node(inst, floats({1, 2, 1, 2}, {0, 2, 3, 5}), "InstanceNormalization",
                           {"x", "scale", "bias"}, {attr_float("epsilon", 0.0F)});
  check_near(i.f, {-1, 1, -4, 2});
}

TEST_CASE("Pow, Sin, Cos, Erf, comparaisons, And et Not", "[lower][ops][gmfss]") {
  ModelBuilder pow;
  pow.weight("e", {1}, {2});
  CHECK(run_node(pow, floats({2}, {3, -2}), "Pow", {"x", "e"}).f == std::vector<float>{9, 4});
  for (const auto& [op, fn] : std::vector<std::pair<std::string_view, float (*)(float)>>{
           {"Sin", [](float v) { return std::sin(v); }},
           {"Cos", [](float v) { return std::cos(v); }},
           {"Erf", [](float v) { return std::erf(v); }}}) {
    ModelBuilder m;
    const Value y = run_node(m, floats({2}, {0.5F, -1.25F}), op, {"x"});
    check_near(y.f, {fn(0.5F), fn(-1.25F)});
  }
  ModelBuilder logic;
  logic.ints("two", {2, 2, 2});
  logic.node("Greater", {"x", "two"}, {"g"})
      .node("Less", {"x", "two"}, {"l"})
      .node("GreaterOrEqual", {"x", "two"}, {"ge"})
      .node("Not", {"l"}, {"nl"})
      .node("And", {"g", "ge"}, {"a"})
      .output("g", onnx::kInt64)
      .output("nl", onnx::kInt64)
      .output("a", onnx::kInt64);
  logic.input("x", {3}, onnx::kInt64);
  const auto out = execute(
      build(logic), {{.name = "x", .value = Value{.type = DataType::I64, .dims = {3}, .i = {1, 2, 3}}}});
  CHECK(out[0].value.i == std::vector<std::int64_t>{0, 0, 1});
  CHECK(out[1].value.i == std::vector<std::int64_t>{0, 1, 1});
  CHECK(out[2].value.i == std::vector<std::int64_t>{0, 0, 1});
}
