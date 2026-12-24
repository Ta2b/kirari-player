// Positions leave float16 (passes.h). promote_grid_chains: a GridSample's grid. DistilDRBA's FP16 graph, as
// shipped up to 0.12, computes base + flow × step there: at 1024 wide, the warp lands more than a tenth of a
// pixel away from the flow. promote_position_sums: the positions that GMFlow's softmaxes weigh, on the device
// in tests/unit/vk_backend/net_gmfss_test.cpp, since the interpreter only rounds at Casts.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/worse.h"
#include "kernels/ref/half.h"
#include "lower/interpreter.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "test_util.h"

using namespace kirari::lower;
using namespace kirari::lower::test;
using kirari::test::worse;

namespace {

constexpr int kWidth = 1024;
constexpr int kHeight = 2;
constexpr float kFlowX = 3.25F;  // exact in float16

// The warp of DistilDRBA's export as convert_rife_fp16.py left it: base (float, from the shapes) rounded by a
// Cast, float16 flow × rounded step, sum, Concat, Transpose, Cast to float16 (the export's
// grid.to(image.dtype)), then the Cast to float in front of GridSample. `grid_f32`: the same chain as the
// fixed converter leaves it, without any float16 between the base and GridSample.
ModelBuilder drba_warp(bool grid_f32) {
  std::vector<float> base_x(kWidth);
  for (int x = 0; x < kWidth; ++x)
    base_x[static_cast<std::size_t>(x)] = 2.0F * static_cast<float>(x) / (kWidth - 1) - 1.0F;
  const std::int64_t f16 = onnx::kFloat16;
  const std::int64_t chain = grid_f32 ? onnx::kFloat : onnx::kFloat16;
  ModelBuilder m(17);
  m.input("image", {1, 1, kHeight, kWidth})
      .input("flow", {1, 2, kHeight, kWidth}, onnx::kFloat16)
      .weight("base_x", {1, 1, 1, kWidth}, base_x)
      .weight("base_y", {1, 1, kHeight, 1}, {-1.0F, 1.0F})
      .weight("step_x", {}, {2.0F / (kWidth - 1)})
      .weight("step_y", {}, {2.0F / (kHeight - 1)})
      .ints("split", {1, 1});
  m.node("Split", {"flow", "split"}, {"fx", "fy"}, {attr_int("axis", 1)})
      .node("Cast", {"base_x"}, {"bx"}, {attr_int("to", chain)})
      .node("Cast", {"base_y"}, {"by"}, {attr_int("to", chain)})
      .node("Cast", {"step_x"}, {"sx"}, {attr_int("to", chain)})
      .node("Cast", {"step_y"}, {"sy"}, {attr_int("to", chain)});
  if (grid_f32) {
    m.node("Cast", {"fx"}, {"fx32"}, {attr_int("to", onnx::kFloat)})
        .node("Cast", {"fy"}, {"fy32"}, {attr_int("to", onnx::kFloat)});
  }
  m.node("Mul", {grid_f32 ? "fx32" : "fx", "sx"}, {"mx"})
      .node("Mul", {grid_f32 ? "fy32" : "fy", "sy"}, {"my"})
      .node("Add", {"bx", "mx"}, {"gx"})
      .node("Add", {"by", "my"}, {"gy"})
      .node("Concat", {"gx", "gy"}, {"g"}, {attr_int("axis", 1)})
      .node("Transpose", {"g"}, {"gt"}, {attr_ints("perm", {0, 2, 3, 1})})
      .node("Cast", {"gt"}, {"gc"}, {attr_int("to", grid_f32 ? onnx::kFloat : f16)})
      .node("Cast", {"gc"}, {"grid"}, {attr_int("to", onnx::kFloat)})
      .node("GridSample", {"image", "grid"}, {"out"},
            {attr_int("align_corners", 1), attr_string("padding_mode", "border")})
      .output("out");
  return m;
}

// A ramp: the warp's output, × (width − 1), is the sampled position. Returns the gap to the flow, in pixels,
// at the worst column.
float worst_position_error(const Graph& graph) {
  std::vector<float> ramp(static_cast<std::size_t>(kHeight) * kWidth);
  for (int y = 0; y < kHeight; ++y) {
    for (int x = 0; x < kWidth; ++x)
      ramp[static_cast<std::size_t>(y) * kWidth + static_cast<std::size_t>(x)] =
          static_cast<float>(x) / (kWidth - 1);
  }
  std::vector<float> flow(static_cast<std::size_t>(2) * kHeight * kWidth, 0.0F);
  std::fill_n(flow.begin(), static_cast<std::size_t>(kHeight) * kWidth, kFlowX);
  const Value out =
      execute1(graph, {{.name = "image", .value = floats({1, 1, kHeight, kWidth}, ramp)},
                       {.name = "flow", .value = floats({1, 2, kHeight, kWidth}, flow, DataType::F16)}});
  float worst = 0.0F;
  for (int y = 0; y < kHeight; ++y) {
    for (int x = 0; x < kWidth; ++x) {
      const float want = std::min(static_cast<float>(x) + kFlowX, static_cast<float>(kWidth - 1));
      const float got =
          out.f[static_cast<std::size_t>(y) * kWidth + static_cast<std::size_t>(x)] * (kWidth - 1);
      worst = worse(worst, std::abs(got - want));
    }
  }
  return worst;
}

DataType type_of(const Graph& graph, std::string_view name) {
  const auto id = find_tensor(graph, name);
  REQUIRE(id.has_value());
  return graph.tensors[*id].type;
}

}  // namespace

TEST_CASE("passes: the float16 grid of a GridSample goes to float", "[lower][passes][grid]") {
  Graph graph = build(drba_warp(false));
  // As is, the float16 sum lands the warp more than a tenth of a pixel away from the flow.
  CHECK(worst_position_error(graph) > 0.1F);
  CHECK(type_of(graph, "gx") == DataType::F16);

  CHECK(promote_grid_chains(graph) == 11);
  for (const char* name : {"bx", "by", "sx", "sy", "mx", "my", "gx", "gy", "g", "gt", "gc"})
    CHECK(type_of(graph, name) == DataType::F32);
  CHECK(type_of(graph, "fx") == DataType::F16);  // the flow stays float16 data
  CHECK(worst_position_error(graph) < 2e-3F);
  CHECK(promote_grid_chains(graph) == 0);  // nothing to redo

  // Before optimize: otherwise folding rounds the base through its Cast, and the pass comes too late.
  auto stats = optimize(graph);
  REQUIRE(stats.has_value());
  CHECK(worst_position_error(graph) < 2e-3F);
  // The chain's Casts, now from float to float, are removed; those of the flow remain, exact.
  CHECK(count_ops(graph, OpKind::Cast) == 2);
}

TEST_CASE("passes: a grid already in float is not touched", "[lower][passes][grid]") {
  Graph graph = build(drba_warp(true));
  const float before = worst_position_error(graph);
  CHECK(before < 2e-3F);
  CHECK(promote_grid_chains(graph) == 0);
  CHECK(worst_position_error(graph) == before);
}

TEST_CASE("passes: the grid takes neither the flow nor the frame to float", "[lower][passes][grid]") {
  // The flow comes from a float16 Mul (flow × scale): it is not the flow × step product of the sum, the pass
  // stops at it. GridSample's float16 image is not its grid.
  std::vector<float> base(static_cast<std::size_t>(4) * 4 * 2, 0.0F);
  ModelBuilder m(17);
  m.input("image", {1, 1, 4, 4}, onnx::kFloat16)
      .input("flow", {1, 4, 4, 2}, onnx::kFloat16)
      .initializer(tensor_f16("base", {1, 4, 4, 2}, base))
      .initializer(tensor_f16("two", {}, std::vector<float>{2.0F}))
      .initializer(tensor_f16("step", {}, std::vector<float>{0.5F}))
      .node("Mul", {"flow", "two"}, {"scaled"})
      .node("Mul", {"scaled", "step"}, {"moved"})
      .node("Add", {"base", "moved"}, {"grid16"})
      .node("Cast", {"grid16"}, {"grid"}, {attr_int("to", onnx::kFloat)})
      .node("Cast", {"image"}, {"image32"}, {attr_int("to", onnx::kFloat)})
      .node("GridSample", {"image32", "grid"}, {"out"}, {attr_int("align_corners", 1)})
      .output("out");
  Graph graph = build(m);
  CHECK(promote_grid_chains(graph) == 2);
  CHECK(type_of(graph, "grid16") == DataType::F32);
  CHECK(type_of(graph, "moved") == DataType::F32);
  CHECK(type_of(graph, "scaled") == DataType::F16);
  CHECK(type_of(graph, "image") == DataType::F16);
}

// The grid moved to float does not make the graph unexecutable (ONNX: image and grid each have their own
// type). The promoted graph passes shape inference and the interpreter.
TEST_CASE("passes: promote_grid_chains leaves a runnable graph", "[lower][passes][grid]") {
  ModelBuilder m;
  m.input("x", {1, 3, 6, 8}, onnx::kFloat16).input("flow", {1, 2, 6, 8}, onnx::kFloat16);
  m.weight("base32", {1, 2, 6, 8}, sequence(96, -1.0F, 1.0F, 1))
      .initializer(tensor_f16("step", {1, 2, 1, 1}, std::vector<float>{0.25F, 0.3333F}))
      .node("Cast", {"base32"}, {"base16"}, {attr_int("to", onnx::kFloat16)})
      .node("Mul", {"flow", "step"}, {"term"})
      .node("Add", {"base16", "term"}, {"sum"})
      .node("Transpose", {"sum"}, {"grid"}, {attr_ints("perm", {0, 2, 3, 1})})
      .node("GridSample", {"x", "grid"}, {"y"}, {attr_string("padding_mode", "border")})
      .output("y", onnx::kFloat16);
  Graph graph = build(m);
  REQUIRE(promote_grid_chains(graph) > 0);
  REQUIRE(optimize(graph));
  REQUIRE(infer_shapes(graph));  // a new call no longer refuses the float grid under a float16 image
  Value x = random_floats({1, 3, 6, 8}, 1);
  Value f = random_floats({1, 2, 6, 8}, 2);
  x.type = f.type = DataType::F16;
  for (float& v : x.f) v = kirari::kernels::ref::round_to_half(v);
  for (float& v : f.f) v = kirari::kernels::ref::round_to_half(v);
  CHECK(run(graph, std::vector<NamedValue>{{.name = "x", .value = x}, {.name = "flow", .value = f}}));
}

// A flow that comes out of a Cast (a float16 converter that blocks Resize frames the enlarged flow with
// Casts) feeds both the product of the grid and the Conv of the next block: it stays float16, the Conv keeps
// its float16 input, and the graph stays valid.
TEST_CASE("passes: a flow that comes out of a Cast and feeds a Conv stays float16", "[lower][passes][grid]") {
  ModelBuilder m;
  m.input("x", {1, 2, 6, 8}).input("image", {1, 3, 6, 8}, onnx::kFloat16);
  m.weight("base32", {1, 2, 6, 8}, sequence(96, -1.0F, 1.0F, 1))
      .weight("step32", {1, 2, 1, 1}, {0.25F, 0.3333F})
      .initializer(tensor_f16("w", {4, 2, 3, 3}, sequence(72, -0.5F, 0.5F, 2)))
      .node("Cast", {"x"}, {"flow"}, {attr_int("to", onnx::kFloat16)})
      .node("Conv", {"flow", "w"}, {"features"}, {attr_ints("pads", {1, 1, 1, 1})})
      .node("Cast", {"step32"}, {"step"}, {attr_int("to", onnx::kFloat16)})
      .node("Cast", {"base32"}, {"base"}, {attr_int("to", onnx::kFloat16)})
      .node("Mul", {"flow", "step"}, {"term"})
      .node("Add", {"base", "term"}, {"sum"})
      .node("Transpose", {"sum"}, {"grid"}, {attr_ints("perm", {0, 2, 3, 1})})
      .node("GridSample", {"image", "grid"}, {"y"}, {attr_string("padding_mode", "border")})
      .output("y", onnx::kFloat16)
      .output("features", onnx::kFloat16);
  Graph graph = build(m);
  CHECK(promote_grid_chains(graph) == 5);  // step, base, term, sum, grid
  CHECK(type_of(graph, "flow") == DataType::F16);
  CHECK(type_of(graph, "features") == DataType::F16);
  CHECK(type_of(graph, "sum") == DataType::F32);
  REQUIRE(infer_shapes(graph));
}

// A tensor of the chain that something else also reads (here the sum, also an output of the graph) keeps its
// float16 for that reader; the chain to GridSample reads a float copy.
TEST_CASE("passes: a chain tensor with another reader keeps its float16", "[lower][passes][grid]") {
  ModelBuilder m;
  m.input("flow", {1, 2, 6, 8}, onnx::kFloat16).input("image", {1, 3, 6, 8}, onnx::kFloat16);
  m.weight("base32", {1, 2, 6, 8}, sequence(96, -1.0F, 1.0F, 1))
      .weight("step32", {1, 2, 1, 1}, {0.25F, 0.3333F})
      .node("Cast", {"step32"}, {"step"}, {attr_int("to", onnx::kFloat16)})
      .node("Cast", {"base32"}, {"base"}, {attr_int("to", onnx::kFloat16)})
      .node("Mul", {"flow", "step"}, {"term"})
      .node("Add", {"base", "term"}, {"sum"})
      .node("Transpose", {"sum"}, {"grid"}, {attr_ints("perm", {0, 2, 3, 1})})
      .node("GridSample", {"image", "grid"}, {"y"}, {attr_string("padding_mode", "border")})
      .output("y", onnx::kFloat16)
      .output("sum", onnx::kFloat16);
  Graph graph = build(m);
  CHECK(promote_grid_chains(graph) == 5);
  CHECK(type_of(graph, "sum") == DataType::F16);
  CHECK(type_of(graph, "sum/grid32") == DataType::F32);
  CHECK(type_of(graph, "grid") == DataType::F32);
  REQUIRE(infer_shapes(graph));
  CHECK(promote_grid_chains(graph) == 0);
}

// The same with a Cast to float between the sum and the Transpose (DistilDRBA's first exports): the Cast is
// in the chain without being lifted, it must read the float twin, not the float16 sum.
TEST_CASE("passes: a chain Cast already to float reads the float twin of a shared sum",
          "[lower][passes][grid]") {
  ModelBuilder m;
  m.input("flow", {1, 2, 6, 8}, onnx::kFloat16).input("image", {1, 3, 6, 8});
  m.weight("base32", {1, 2, 6, 8}, sequence(96, -1.0F, 1.0F, 1))
      .weight("step32", {1, 2, 1, 1}, {0.25F, 0.3333F})
      .node("Cast", {"step32"}, {"step"}, {attr_int("to", onnx::kFloat16)})
      .node("Cast", {"base32"}, {"base"}, {attr_int("to", onnx::kFloat16)})
      .node("Mul", {"flow", "step"}, {"term"})
      .node("Add", {"base", "term"}, {"sum"})
      .node("Cast", {"sum"}, {"sum32"}, {attr_int("to", onnx::kFloat)})
      .node("Transpose", {"sum32"}, {"grid"}, {attr_ints("perm", {0, 2, 3, 1})})
      .node("GridSample", {"image", "grid"}, {"y"}, {attr_string("padding_mode", "border")})
      .output("y")
      .output("sum", onnx::kFloat16);
  Graph graph = build(m);
  REQUIRE(promote_grid_chains(graph) > 0);
  const auto twin = find_tensor(graph, "sum/grid32");
  REQUIRE(twin.has_value());
  CHECK(graph.tensors[*twin].type == DataType::F32);
  CHECK(type_of(graph, "sum") == DataType::F16);
  const auto cast = std::ranges::find_if(graph.nodes, [&](const Node& n) {
    return n.outputs.size() == 1 && graph.tensors[n.outputs[0]].name == "sum32";
  });
  REQUIRE(cast != graph.nodes.end());
  CHECK(cast->inputs[0] == *twin);
  REQUIRE(infer_shapes(graph));
  CHECK(eliminate_dead_code(graph) == 0);  // the twin is read: nothing dead
  CHECK(find_tensor(graph, "sum/grid32").has_value());
}

namespace {

// A flow as GMFlow computes it: the softmax of each token weighs `count` positions, minus the token's own.
// sum_f32: the weights leave the softmax in float16 for a sum in float (its local matching); otherwise
// everything is in float16 (its global one).
ModelBuilder weighed_positions(std::int64_t count, bool sum_f32) {
  constexpr std::int64_t kTokens = 6;
  const auto positions = sequence(static_cast<std::size_t>(count) * 2, 0.0F, 240.0F);
  const auto own = sequence(static_cast<std::size_t>(kTokens) * 2, 0.0F, 240.0F, 3);
  ModelBuilder m(17);
  m.input("x", {1, kTokens, count}, onnx::kFloat16)
      .initializer(sum_f32 ? tensor_f32("positions", {1, count, 2}, positions)
                           : tensor_f16("positions", {1, count, 2}, positions))
      .initializer(sum_f32 ? tensor_f32("own", {1, 2, 2, 3}, own) : tensor_f16("own", {1, 2, 2, 3}, own))
      .ints("shape", {1, 2, 3, 2})
      .node("Softmax", {"x"}, {"weights"}, {attr_int("axis", -1)});
  if (sum_f32) m.node("Cast", {"weights"}, {"weights32"}, {attr_int("to", onnx::kFloat)});
  m.node("MatMul", {sum_f32 ? "weights32" : "weights", "positions"}, {"sum"})
      .node("Reshape", {"sum", "shape"}, {"grid"})
      .node("Transpose", {"grid"}, {"planes"}, {attr_ints("perm", {0, 3, 1, 2})})
      .node("Sub", {"planes", "own"}, {sum_f32 ? "flow32" : "flow"});
  if (sum_f32) m.node("Cast", {"flow32"}, {"flow"}, {attr_int("to", onnx::kFloat16)});
  m.output("flow");
  return m;
}

}  // namespace

TEST_CASE("passes: the positions that a softmax weighs go to float", "[lower][passes][grid]") {
  // The sum and the difference, in float16 in the graph. The weights of a whole image stay: they are its
  // largest tensor.
  Graph global = build(weighed_positions(300, false));
  const Value x = floats({1, 6, 300}, sequence(1800, -4.0F, 4.0F), DataType::F16);
  const Value before = execute1(global, {{.name = "x", .value = x}});
  CHECK(promote_position_sums(global) == 4);
  for (const char* name : {"sum", "grid", "planes"}) CHECK(type_of(global, name) == DataType::F32);
  for (const char* name : {"weights", "flow"}) CHECK(type_of(global, name) == DataType::F16);
  REQUIRE(infer_shapes(global).has_value());
  CHECK(promote_position_sums(global) == 0);  // nothing to redo
  CHECK(max_abs_diff(execute1(global, {{.name = "x", .value = x}}).f, before.f) <= 0.0625F);

  // The weights of a neighbourhood, in front of a sum already in float.
  Graph local = build(weighed_positions(81, true));
  CHECK(promote_position_sums(local) == 1);
  CHECK(type_of(local, "weights") == DataType::F32);
  REQUIRE(infer_shapes(local).has_value());
  CHECK(promote_position_sums(local) == 0);
}

TEST_CASE("passes: an attention keeps its float16", "[lower][passes][grid]") {
  // Without the subtraction, no difference to lose.
  ModelBuilder m(17);
  m.input("x", {1, 4, 8}, onnx::kFloat16)
      .input("v", {1, 8, 3}, onnx::kFloat16)
      .node("Softmax", {"x"}, {"weights"}, {attr_int("axis", -1)})
      .node("MatMul", {"weights", "v"}, {"y"})
      .output("y");
  Graph graph = build(m);
  CHECK(promote_position_sums(graph) == 0);
}
