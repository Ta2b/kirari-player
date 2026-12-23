// Each operation without settings of the network engine against lower's FP32 CPU interpreter: element by
// element (broadcasting included), strided copies, pixels, sampling, reductions. Each case runs alone (Nchw
// tensors) then surrounded by LeakyRelu, which stores its internal tensors in Nhwc16 when the operation
// allows it.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/net/engine.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/compute/buffer.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/ops.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::lower::test::attr_float;
using kirari::lower::test::attr_int;
using kirari::lower::test::attr_ints;
using kirari::lower::test::attr_string;
using kirari::lower::test::ModelBuilder;
using kirari::lower::test::tensor_f32;
using kirari::lower::test::tensor_i64;

namespace {

kirari::lower::Graph build(const ModelBuilder& model, bool passes = true) {
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(model.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  if (passes) (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

std::size_t nhwc_count(const kirari::lower::Graph& graph) {
  return static_cast<std::size_t>(
      std::ranges::count(graph.tensors, kirari::lower::Layout::Nhwc16, &kirari::lower::Tensor::layout));
}

// The single-operation model op(x, constants...) -> y, then the same surrounded by LeakyRelu.
struct OpCase {
  std::string op;
  std::vector<std::int64_t> x;
  std::vector<std::string> extra_inputs;  // initializer names already set by setup
  std::vector<kirari::lower::test::ProtoWriter> attrs;
  std::function<void(ModelBuilder&)> setup;
  float lo = -1.0F;  // range of the input
  float hi = 1.0F;
};

ModelBuilder single(const OpCase& c, bool wrapped) {
  ModelBuilder m;
  m.input("x", c.x);
  if (c.setup) c.setup(m);
  std::vector<std::string_view> inputs{wrapped ? "wrap_in" : "x"};
  for (const std::string& name : c.extra_inputs) inputs.emplace_back(name);
  if (wrapped) m.node("LeakyRelu", {"x"}, {"wrap_in"}, {attr_float("alpha", 0.5F)});
  kirari::lower::test::ProtoWriter node;
  for (const std::string_view in : inputs) node.bytes(1, in);
  node.bytes(2, wrapped ? "wrap_out" : "y");
  node.bytes(3, c.op + "_case");
  node.bytes(4, c.op);
  for (const auto& a : c.attrs) node.message(5, a);
  m.graph().message(1, node);
  if (wrapped) m.node("LeakyRelu", {"wrap_out"}, {"y"}, {attr_float("alpha", 0.5F)});
  m.output("y");
  return m;
}

void check_op(const OpCase& c, kirari::lower::DataType type = kirari::lower::DataType::F32) {
  NetRig rig = make_net_rig();
  for (const bool wrapped : {false, true}) {
    const kirari::lower::Graph graph = build(single(c, wrapped));
    INFO(c.op << (wrapped ? " wrapped" : " alone") << ", Nhwc16 tensors: " << nhwc_count(graph));
    const std::vector<kirari::lower::NamedValue> inputs{{"x", test_values(type, c.x, 1, c.lo, c.hi)}};
    check_graph(rig, graph, inputs, kFp32);
  }
}

}  // namespace

TEST_CASE("Network: element-wise operations and broadcast", "[vk_backend][net]") {
  check_op({.op = "Relu", .x = {1, 3, 7, 9}});
  check_op({.op = "Sigmoid", .x = {1, 4, 5, 6}});
  check_op({.op = "Tanh", .x = {2, 3, 4, 5}});
  // Far from zero, where exp overflows without the kernels' bounds (ggml tries its unary operations on [-150,
  // 150]).
  check_op({.op = "Tanh", .x = {2, 3, 4, 5}, .lo = -60.0F, .hi = 60.0F});
  check_op({.op = "Sigmoid", .x = {1, 4, 5, 6}, .lo = -150.0F, .hi = 150.0F});
  check_op({.op = "LeakyRelu", .x = {1, 3, 5, 5}, .attrs = {}});
  check_op({.op = "Clip", .x = {1, 3, 6, 6}, .extra_inputs = {"lo", "hi"}, .setup = [](ModelBuilder& m) {
              m.initializer(tensor_f32("lo", {}, std::vector<float>{-0.25F}));
              m.initializer(tensor_f32("hi", {}, std::vector<float>{0.5F}));
            }});
  check_op({.op = "Add", .x = {1, 3, 8, 8}, .extra_inputs = {"b"}, .setup = [](ModelBuilder& m) {
              m.weight("b", {1, 3, 1, 1}, {0.5F, -1.0F, 2.0F});
            }});
  check_op({.op = "Mul", .x = {2, 3, 4, 5}, .extra_inputs = {"s"}, .setup = [](ModelBuilder& m) {
              m.weight("s", {5}, {1.0F, -2.0F, 0.5F, 3.0F, -0.25F});
            }});
  check_op({.op = "Sub", .x = {1, 2, 3, 4}, .extra_inputs = {"s"}, .setup = [](ModelBuilder& m) {
              m.weight("s", {}, {0.75F});
            }});
  check_op({.op = "Div", .x = {1, 2, 3, 4}, .extra_inputs = {"d"}, .setup = [](ModelBuilder& m) {
              m.weight("d", {1, 2, 1, 1}, {4.0F, -0.5F});
            }});
  check_op({.op = "PRelu", .x = {1, 3, 4, 4}, .extra_inputs = {"p"}, .setup = [](ModelBuilder& m) {
              m.weight("p", {3, 1, 1}, {0.1F, 0.2F, -0.3F});
            }});
}

// Float Mod (fmod = 1) near the multiples of its divisor, where a / b rounds across an integer: the remainder
// keeps the sign of a and stays below |b|, as std::fmod (a - b × trunc(a / b) was off by up to b there).
TEST_CASE("Network: float Mod near the multiples of the divisor", "[vk_backend][net]") {
  NetRig rig = make_net_rig();
  constexpr std::int64_t kCount = 512;
  ModelBuilder m;
  m.input("x", {1, 1, 1, kCount});
  m.initializer(tensor_f32("d", {}, std::vector<float>{0.1F}));
  m.node("Mod", {"x", "d"}, {"y"}, {attr_int("fmod", 1)}).output("y");
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  kirari::lower::Value x = kirari::lower::make_value(kirari::lower::DataType::F32, {1, 1, 1, kCount});
  for (std::int64_t k = 0; k < kCount; ++k) {
    const float multiple = static_cast<float>(k / 2 - kCount / 4) * 0.1F;
    x.f[static_cast<std::size_t>(k)] = k % 2 == 0 ? multiple : std::nextafter(multiple, 0.0F);
  }
  const std::vector<kirari::lower::NamedValue> inputs{{"x", std::move(x)}};
  check_graph(rig, graph, inputs, kFp32);
}

TEST_CASE("Network: two inputs of the same shape", "[vk_backend][net]") {
  NetRig rig = make_net_rig();
  ModelBuilder m;
  m.input("x", {1, 4, 6, 5}).input("z", {1, 4, 6, 5});
  m.node("Mul", {"x", "z"}, {"p"}).node("Sub", {"p", "x"}, {"q"}).node("Add", {"q", "z"}, {"y"}).output("y");
  const kirari::lower::Graph graph = build(m);
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F32, {1, 4, 6, 5}, 2)},
      {"z", test_values(kirari::lower::DataType::F32, {1, 4, 6, 5}, 3)}};
  check_graph(rig, graph, inputs, kFp32);
}

TEST_CASE("Network: strided copies (Concat, Split, Slice, Transpose, Reshape)", "[vk_backend][net]") {
  check_op({.op = "Concat",
            .x = {1, 3, 5, 6},
            .extra_inputs = {"c"},
            .attrs = {attr_int("axis", 1)},
            .setup = [](ModelBuilder& m) { m.weight("c", {1, 2, 5, 6}, std::vector<float>(60, 0.25F)); }});
  check_op({.op = "Concat",
            .x = {2, 3, 4, 5},
            .extra_inputs = {"c"},
            .attrs = {attr_int("axis", -1)},
            .setup = [](ModelBuilder& m) { m.weight("c", {2, 3, 4, 2}, std::vector<float>(48, -1.5F)); }});
  check_op({.op = "Slice",
            .x = {1, 4, 9, 10},
            .extra_inputs = {"starts", "ends", "axes", "steps"},
            .setup = [](ModelBuilder& m) {
              m.ints("starts", {1, 8, 1})
                  .ints("ends", {4, 0, 9})
                  .ints("axes", {1, 3, 2})
                  .ints("steps", {1, -2, 3});
            }});
  check_op({.op = "Transpose", .x = {2, 3, 4, 5}, .attrs = {attr_ints("perm", {0, 2, 3, 1})}});
  check_op({.op = "Reshape", .x = {2, 4, 3, 5}, .extra_inputs = {"shape"}, .setup = [](ModelBuilder& m) {
              m.ints("shape", {1, 8, 3, 5});
            }});

  NetRig rig = make_net_rig();
  ModelBuilder m;
  m.input("x", {1, 7, 4, 6}).ints("split", {2, 4, 1});
  m.node("Split", {"x", "split"}, {"a", "b", "c"}, {attr_int("axis", 1)}).output("a").output("b").output("c");
  const kirari::lower::Graph graph = build(m);
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F32, {1, 7, 4, 6}, 4)}};
  check_graph(rig, graph, inputs, kFp32);
}

// A TemporalFix Concat in small, in float16: the output of a Conv (in place in its slice), then slices of 3,
// 4 and 1 channels from other operations, read by a Conv (Nhwc16): a single pass (net_concat.comp), which
// leaves the in-place slice intact.
TEST_CASE("Network: Concat in one pass, in-place input included", "[vk_backend][net]") {
  NetRig rig = make_net_rig();
  if (!rig.target.f16_storage) SKIP("no 16-bit storage: the float16 Concat is not run here");
  ModelBuilder m;
  m.input("x", {2, 4, 9, 14}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w1", {16, 4, 3, 3}, true, 81);
  add_weight(m, "w2", {8, 24, 3, 3}, true, 82, 0.2F);
  add_weight(m, "b2", {8}, true, 83);
  const auto same = attr_ints("pads", {1, 1, 1, 1});
  m.node("Conv", {"x", "w1"}, {"c"}, {same});
  m.ints("starts", {0}).ints("ends", {3}).ints("axes", {1});
  m.node("Slice", {"x", "starts", "ends", "axes"}, {"x3"});
  m.node("Abs", {"x3"}, {"a"}).node("Neg", {"x"}, {"b"}).node("Sigmoid", {"x3"}, {"s3"});
  m.ints("one_start", {0}).ints("one_end", {1});
  m.node("Slice", {"s3", "one_start", "one_end", "axes"}, {"d"});
  m.node("Concat", {"c", "a", "b", "d"}, {"cat"}, {attr_int("axis", 1)});
  m.node("Conv", {"cat", "w2", "b2"}, {"y"}, {same}).output("y", kirari::lower::onnx::kFloat16);
  const kirari::lower::Graph graph = build(m);
  const auto choices = require_value(vk::net::default_choices(graph, rig.target));
  const auto program = require_value(vk::net::lower(graph, choices, rig.target));
  CHECK(std::ranges::count_if(program.dispatches, [](const vk::net::Dispatch& d) {
          return d.shader.starts_with("net_concat");
        }) == 1);
  check_graph(rig, graph,
              std::vector<kirari::lower::NamedValue>{
                  {"x", test_values(kirari::lower::DataType::F16, {2, 4, 9, 14}, 84)}},
              kFp16, choices);
}

// Eleven inputs of one channel (like TemporalFix's 25-channel Concat): two passes, packs of 8 and 3 inputs,
// each only writing its slices.
TEST_CASE("Network: Concat of more than 8 inputs in packets", "[vk_backend][net]") {
  NetRig rig = make_net_rig();
  ModelBuilder m;
  m.input("x", {2, 11, 5, 7}).ints("ones", std::vector<std::int64_t>(11, 1));
  m.node("Split", {"x", "ones"}, {"p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10"},
         {attr_int("axis", 1)});
  for (const char* k : {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"})
    m.node("Abs", {std::string("p") + k}, {std::string("a") + k});
  m.node("Concat", {"a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8", "a9", "a10"}, {"y"},
         {attr_int("axis", 1)})
      .output("y");
  const kirari::lower::Graph graph = build(m);
  const auto choices = require_value(vk::net::default_choices(graph, rig.target));
  const auto program = require_value(vk::net::lower(graph, choices, rig.target));
  CHECK(std::ranges::count_if(program.dispatches, [](const vk::net::Dispatch& d) {
          return d.shader.starts_with("net_concat");
        }) == 2);
  check_graph(rig, graph,
              std::vector<kirari::lower::NamedValue>{
                  {"x", test_values(kirari::lower::DataType::F32, {2, 11, 5, 7}, 85)}},
              kFp32, choices);
}

TEST_CASE("Network: pixels (DepthToSpace, SpaceToDepth, Pad)", "[vk_backend][net]") {
  check_op({.op = "DepthToSpace",
            .x = {1, 8, 3, 4},
            .attrs = {attr_int("blocksize", 2), attr_string("mode", "DCR")}});
  check_op({.op = "DepthToSpace",
            .x = {2, 12, 3, 4},
            .attrs = {attr_int("blocksize", 2), attr_string("mode", "CRD")}});
  check_op({.op = "SpaceToDepth", .x = {1, 3, 6, 8}, .attrs = {attr_int("blocksize", 2)}});
  for (const char* mode : {"constant", "reflect", "edge"}) {
    check_op({.op = "Pad",
              .x = {1, 3, 6, 7},
              .extra_inputs = {"pads", "value"},
              .attrs = {attr_string("mode", mode)},
              .setup = [](ModelBuilder& m) {
                m.ints("pads", {0, 0, 2, 1, 0, 1, 3, -1});
                m.initializer(tensor_f32("value", {}, std::vector<float>{0.5F}));
              }});
  }
}

TEST_CASE("Network: SpaceToDepth CRD (pixel_unshuffle)", "[vk_backend][net]") {
  NetRig rig = make_net_rig();
  ModelBuilder m;
  m.input("x", {1, 3, 6, 8}).node("SpaceToDepth", {"x"}, {"y"}, {attr_int("blocksize", 2)}).output("y");
  kirari::lower::Graph graph = build(m, false);
  std::get<kirari::lower::BlockAttrs>(graph.nodes[0].attrs).mode = kirari::lower::BlockMode::Crd;
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F32, {1, 3, 6, 8}, 5)}};
  check_graph(rig, graph, inputs, kFp32);
}

TEST_CASE("Network: sampling (Resize, GridSample)", "[vk_backend][net]") {
  const auto resize = [](const char* mode, const char* coord, const char* nearest,
                         std::vector<float> scales) {
    return OpCase{.op = "Resize",
                  .x = {1, 3, 6, 10},
                  .extra_inputs = {"", "scales"},
                  .attrs = {attr_string("mode", mode), attr_string("coordinate_transformation_mode", coord),
                            attr_string("nearest_mode", nearest)},
                  .setup = [scales](ModelBuilder& m) { m.weight("scales", {4}, scales); }};
  };
  check_op(resize("nearest", "asymmetric", "floor", {1.0F, 1.0F, 2.0F, 2.0F}));
  check_op(resize("nearest", "half_pixel", "round_prefer_floor", {1.0F, 1.0F, 1.5F, 0.5F}));
  check_op(resize("linear", "half_pixel", "round_prefer_floor", {1.0F, 1.0F, 0.5F, 0.5F}));
  check_op(resize("linear", "align_corners", "round_prefer_floor", {1.0F, 1.0F, 2.0F, 1.5F}));
  check_op(resize("linear", "pytorch_half_pixel", "round_prefer_floor", {1.0F, 1.0F, 0.25F, 0.5F}));

  NetRig rig = make_net_rig();
  for (const char* padding : {"border", "zeros"}) {
    for (const std::int64_t align : {0, 1}) {
      for (const char* mode : {"bilinear", "nearest"}) {
        ModelBuilder m(16);
        m.input("x", {2, 3, 7, 9}).input("g", {2, 5, 6, 2});
        m.node("GridSample", {"x", "g"}, {"y"},
               {attr_string("mode", mode), attr_string("padding_mode", padding),
                attr_int("align_corners", align)});
        m.output("y");
        const kirari::lower::Graph graph = build(m);
        INFO(mode << " " << padding << " align " << align);
        const std::vector<kirari::lower::NamedValue> inputs{
            {"x", test_values(kirari::lower::DataType::F32, {2, 3, 7, 9}, 6)},
            {"g", test_values(kirari::lower::DataType::F32, {2, 5, 6, 2}, 7, -1.2F, 1.2F)}};
        check_graph(rig, graph, inputs, kFp32);
      }
    }
  }
}

TEST_CASE("Network: reductions (ReduceMean, AveragePool)", "[vk_backend][net]") {
  check_op(
      {.op = "ReduceMean", .x = {1, 3, 6, 5}, .attrs = {attr_ints("axes", {2, 3}), attr_int("keepdims", 1)}});
  check_op(
      {.op = "ReduceMean", .x = {2, 4, 3, 5}, .attrs = {attr_ints("axes", {1}), attr_int("keepdims", 0)}});
  // Enough elements per output for a group of 256 threads per output (net_reduce.comp, GROUP 1).
  check_op({.op = "ReduceMean",
            .x = {2, 3, 40, 48},
            .attrs = {attr_ints("axes", {1, 2, 3}), attr_int("keepdims", 1)}});
  // Two outputs of 76,800 elements: in two stages, 18 pieces per output (net_reduce.comp, GROUP 2 and 3).
  for (const char* op : {"ReduceMean", "ReduceL2"}) {
    check_op(
        {.op = op, .x = {2, 3, 160, 160}, .attrs = {attr_ints("axes", {1, 2, 3}), attr_int("keepdims", 1)}});
  }
  check_op({.op = "AveragePool",
            .x = {1, 3, 8, 6},
            .attrs = {attr_ints("kernel_shape", {2, 2}), attr_ints("strides", {2, 2})}});
  for (const std::int64_t include : {0, 1}) {
    check_op({.op = "AveragePool",
              .x = {1, 2, 7, 5},
              .attrs = {attr_ints("kernel_shape", {3, 3}), attr_ints("pads", {1, 1, 1, 1}),
                        attr_int("count_include_pad", include)}});
  }
}

// The TemporalFix operations (docs/temporalfix.md): its per-support weightings and its grids.
TEST_CASE("Network: ReduceSum, ReduceL2, CumSum, Expand, Abs", "[vk_backend][net]") {
  check_op({.op = "Abs", .x = {1, 3, 5, 6}});
  check_op({.op = "Neg", .x = {1, 3, 5, 6}});
  // GMFSS's time extended to a plane: a Tile of 1 axes, rewritten as Expand (tiles_as_expands).
  check_op({.op = "Tile", .x = {1, 1, 1, 1}, .extra_inputs = {"repeats"}, .setup = [](ModelBuilder& m) {
              m.ints("repeats", {1, 1, 4, 5});
            }});
  for (const std::int64_t keep : {0, 1}) {
    check_op({.op = "ReduceSum",
              .x = {2, 3, 4, 5},
              .extra_inputs = {"axes"},
              .attrs = {attr_int("keepdims", keep)},
              .setup = [](ModelBuilder& m) { m.ints("axes", {0}); }});
  }
  check_op({.op = "ReduceSum", .x = {1, 3, 4, 7}, .extra_inputs = {"axes"}, .setup = [](ModelBuilder& m) {
              m.ints("axes", {3});
            }});
  check_op({.op = "ReduceL2", .x = {1, 2, 5, 6}, .attrs = {attr_ints("axes", {1}), attr_int("keepdims", 1)}});
  for (const std::int64_t axis : {2, 3}) {
    for (const std::int64_t exclusive : {0, 1}) {
      for (const std::int64_t reverse : {0, 1}) {
        check_op({.op = "CumSum",
                  .x = {2, 3, 5, 6},
                  .extra_inputs = {"axis"},
                  .attrs = {attr_int("exclusive", exclusive), attr_int("reverse", reverse)},
                  .setup = [axis](ModelBuilder& m) {
                    m.initializer(tensor_i64("axis", {}, std::vector<std::int64_t>{axis}));
                  }});
      }
    }
  }
  check_op({.op = "Expand", .x = {1, 1, 4, 5}, .extra_inputs = {"shape"}, .setup = [](ModelBuilder& m) {
              m.ints("shape", {3, 2, 1, 5});
            }});
}

// TemporalFix stores its images as 1 × 7 × C × H × W and takes supports from them through Gather: the graph
// brought down to rank 4 (lower/pass_rank.cpp) runs on the device as in the interpreter.
TEST_CASE("Network: Gather of taps on a rank-5 tensor brought back to rank 4", "[vk_backend][net]") {
  NetRig rig = make_net_rig();
  ModelBuilder m;
  m.input("x", {1, 12, 4, 5});
  m.ints("five", {1, 4, 3, 4, 5}).ints("picks", {0, 1, 3}).ints("axes", {1});
  m.initializer(tensor_i64("centre", {}, std::vector<std::int64_t>{2}));
  m.node("Reshape", {"x", "five"}, {"r"});
  m.node("Gather", {"r", "picks"}, {"s"}, {attr_int("axis", 1)});   // 1 × 3 × 3 × 4 × 5
  m.node("Gather", {"r", "centre"}, {"c"}, {attr_int("axis", 1)});  // 1 × 3 × 4 × 5
  m.node("Unsqueeze", {"c", "axes"}, {"cu"});                       // 1 × 1 × 3 × 4 × 5
  m.node("Sub", {"s", "cu"}, {"d"});
  m.node("Abs", {"d"}, {"a"});
  m.node("ReduceSum", {"a", "axes"}, {"y"}, {attr_int("keepdims", 0)});  // 1 × 3 × 4 × 5
  m.output("y");
  const kirari::lower::Graph graph = build(m);
  CHECK(
      std::ranges::none_of(graph.tensors, [](const kirari::lower::Tensor& t) { return t.dims.size() > 4; }));
  CHECK(std::ranges::none_of(
      graph.nodes, [](const kirari::lower::Node& n) { return n.op == kirari::lower::OpKind::Gather; }));
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F32, {1, 12, 4, 5}, 5)}};
  check_graph(rig, graph, inputs, kFp32);
}

TEST_CASE("Network: Cast to float16 and computation in float16", "[vk_backend][net]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  ModelBuilder m;
  m.input("x", {1, 3, 5, 7});
  m.node("Cast", {"x"}, {"h"}, {attr_int("to", kirari::lower::onnx::kFloat16)});
  m.node("Sigmoid", {"h"}, {"s"});
  m.node("Cast", {"s"}, {"y"}, {attr_int("to", kirari::lower::onnx::kFloat)});
  m.output("y");
  const kirari::lower::Graph graph = build(m);
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F32, {1, 3, 5, 7}, 8, -4.0F, 4.0F)}};
  check_graph(rig, graph, inputs, kFp16);
}

TEST_CASE("Network: a float16 tensor that overflows saturates instead of becoming infinite",
          "[vk_backend][net]") {
  // float16_t(80000.0) is +Inf, which the following layers propagate as NaN; the storage clamps to ±65,504,
  // the largest finite float16.
  NetRig rig = make_net_rig();
  require_f16(rig);
  ModelBuilder m;
  m.input("x", {1, 2, 2, 2});
  m.node("Cast", {"x"}, {"h"}, {attr_int("to", kirari::lower::onnx::kFloat16)});
  m.node("Add", {"h", "h"}, {"s"});
  m.node("Cast", {"s"}, {"y"}, {attr_int("to", kirari::lower::onnx::kFloat)});
  m.output("y");
  const kirari::lower::Graph graph = build(m);
  kirari::lower::Value x{.type = kirari::lower::DataType::F32, .dims = {1, 2, 2, 2}};
  x.f = {40000.0F, -40000.0F, 1.0F, -2.0F, 32000.0F, 0.0F, 60000.0F, -60000.0F};
  const std::vector<kirari::lower::NamedValue> inputs{{"x", x}};
  const auto got = run_on_device(rig, graph, inputs);
  REQUIRE(got.size() == 1);
  REQUIRE(got[0].f.size() == x.f.size());
  for (std::size_t i = 0; i < x.f.size(); ++i) {
    INFO("element " << i << ": " << got[0].f[i]);
    CHECK(std::isfinite(got[0].f[i]));
    CHECK(got[0].f[i] == std::clamp(2.0F * x.f[i], -65504.0F, 65504.0F));
  }
}

TEST_CASE("Network: operator without a kernel refused at lowering", "[vk_backend][net][no_device]") {
  ModelBuilder m;
  m.input("x", {1, 3, 4, 4}).node("Shape", {"x"}, {"y"}).output("y", kirari::lower::onnx::kInt64);
  const kirari::lower::Graph graph = build(m, false);
  const auto refused = vk::net::candidates(graph, 0, {});
  require_refusal(refused, kirari::RefusalCode::OperatorUnknown);
}

TEST_CASE("Network: the nodes that depend on no input run once, at load time", "[vk_backend][net]") {
  NetRig rig = make_net_rig();
  ModelBuilder m;
  m.input("x", {1, 3, 8, 8}).weight("w", {1, 3, 8, 8}, weights(192, 41));
  m.node("Sigmoid", {"w"}, {"half"}).node("Tanh", {"half"}, {"kept"});
  // More tensors of the same size than the arena has places: they pass over any place left free.
  m.node("Mul", {"x", "kept"}, {"a"}).node("Tanh", {"a"}, {"b"}).node("Add", {"b", "x"}, {"c"});
  m.node("Sigmoid", {"c"}, {"d"}).node("Mul", {"d", "a"}, {"y"}).output("y");
  const kirari::lower::Graph graph = build(m, false);
  const std::vector<vk::net::KernelChoice> choices =
      require_value(vk::net::default_choices(graph, rig.target));
  vk::net::Program program = require_value(vk::net::lower(graph, choices, rig.target));
  auto engine = require_value(
      vk::net::NetEngine::create(*rig.context, *rig.memory, *rig.pipelines, graph, std::move(program)));
  CHECK(engine->constant_dispatches() == 2);
  const vk::Buffer in = require_value(
      vk::Buffer::create(*rig.context, *rig.memory, engine->input_bytes(0), vk::MemoryUse::Device));
  const vk::Buffer out = require_value(
      vk::Buffer::create(*rig.context, *rig.memory, engine->output_bytes(0), vk::MemoryUse::Device));
  // Two images through the same engine, by the recording then by slices: each reads what the load computed.
  for (const std::size_t seed : {std::size_t{7}, std::size_t{8}, std::size_t{9}}) {
    INFO(seed);
    const kirari::lower::Value x = test_values(kirari::lower::DataType::F32, {1, 3, 8, 8}, seed);
    require_ok(vk::upload(*rig.context, *rig.memory, in, 0, std::as_bytes(std::span(x.f))));
    if (seed == 9) {
      require_ok(engine->run_stepwise({{in.view()}}, {{out.view()}}));
    } else {
      vk::Recording* recording = require_value(engine->recording({{in.view()}}, {{out.view()}}));
      require_ok(rig.context->submit(*recording));
      require_ok(rig.context->wait_on_host(recording->last_run()));
    }
    kirari::lower::Value got{.type = kirari::lower::DataType::F32, .dims = x.dims};
    got.f.resize(x.f.size());
    require_ok(vk::download(*rig.context, *rig.memory, out, 0, std::as_writable_bytes(std::span(got.f))));
    const std::vector<kirari::lower::NamedValue> inputs{{"x", x}};
    require_close(got, run_reference(graph, inputs)[0], kFp32, "y");
  }
}

TEST_CASE("Network: a constant dispatch that writes for a later node stays in every run",
          "[vk_backend][net]") {
  // The comparison writes straight into the output of the Cast that alone reads it (Lowerer::compare): here
  // the output of the graph, which only the caller's buffer holds.
  NetRig rig = make_net_rig();
  ModelBuilder m;
  m.input("x", {2, 3}).weight("w", {2, 3}, weights(6, 42)).weight("zero", {1}, {0.0F});
  m.node("Greater", {"w", "zero"}, {"above"});
  m.node("Cast", {"above"}, {"mask"}, {attr_int("to", kirari::lower::onnx::kFloat)}).output("mask");
  m.node("Relu", {"x"}, {"y"}).output("y");
  const kirari::lower::Graph graph = build(m, false);
  CHECK(kirari::lower::constant_prefix(graph) == 1);
  const kirari::lower::Value x = test_values(kirari::lower::DataType::F32, {2, 3}, 11);
  const std::vector<kirari::lower::NamedValue> inputs{{"x", x}};
  check_graph(rig, graph, inputs, kFp32);
}

TEST_CASE("Network: a destroyed buffer makes its set forgotten", "[vk_backend][net]") {
  // A handle value is reused after destruction: a set that bound the old buffer is no longer replayed, its
  // descriptors carrying the address of returned memory; the new one is recorded again on the buffer of the
  // same shape.
  NetRig rig = make_net_rig();
  ModelBuilder m;
  m.input("x", {1, 3, 8, 8});
  m.node("LeakyRelu", {"x"}, {"y"}, {attr_float("alpha", 0.5F)});
  m.output("y");
  const kirari::lower::Graph graph = build(m);
  const std::vector<vk::net::KernelChoice> choices =
      require_value(vk::net::default_choices(graph, rig.target));
  vk::net::Program program = require_value(vk::net::lower(graph, choices, rig.target));
  auto engine = require_value(
      vk::net::NetEngine::create(*rig.context, *rig.memory, *rig.pipelines, graph, std::move(program)));
  const auto buffer = [&](std::uint64_t bytes) {
    return require_value(vk::Buffer::create(*rig.context, *rig.memory, bytes, vk::MemoryUse::Device));
  };
  const vk::Buffer in = buffer(engine->input_bytes(0));
  const vk::Buffer kept = buffer(engine->output_bytes(0));
  std::optional<vk::Buffer> dropped = buffer(engine->output_bytes(0));
  const auto run = [&](const vk::Buffer& out) {
    vk::Recording* recording = require_value(engine->recording({{in.view()}}, {{out.view()}}));
    require_ok(rig.context->submit(*recording));
    require_ok(rig.context->wait_on_host(recording->last_run()));
  };
  run(kept);
  run(*dropped);
  CHECK(engine->recordings() == 2);
  dropped.reset();
  const vk::Buffer again = buffer(engine->output_bytes(0));
  run(kept);
  CHECK(engine->recordings() == 1);
  run(again);
  CHECK(engine->recordings() == 2);
  // The set redone on the new buffer computes correctly: again, prefilled with a sentinel, receives the
  // computation of the uploaded input (check_graph used to create a new engine and did not read again).
  const kirari::lower::Value x = test_values(kirari::lower::DataType::F32, {1, 3, 8, 8}, 7);
  std::vector<std::byte> bytes(x.f.size() * sizeof(float));
  std::memcpy(bytes.data(), x.f.data(), bytes.size());
  require_ok(vk::upload(*rig.context, *rig.memory, in, 0, bytes));
  require_ok(vk::upload(*rig.context, *rig.memory, again, 0,
                        std::vector<std::byte>(engine->output_bytes(0), std::byte{0x7F})));
  run(again);
  CHECK(engine->recordings() == 2);
  std::vector<std::byte> read(engine->output_bytes(0));
  require_ok(vk::download(*rig.context, *rig.memory, again, 0, read));
  kirari::lower::Value got{.type = kirari::lower::DataType::F32, .dims = x.dims};
  got.f.resize(x.f.size());
  std::memcpy(got.f.data(), read.data(), read.size());
  const std::vector<kirari::lower::NamedValue> inputs{{"x", x}};
  require_close(got, run_reference(graph, inputs).at(0), kFp32, "again");
}
