// Chaque opération sans réglage du moteur de réseaux contre l'interpréteur CPU FP32 de lower :
// élément par élément (diffusion comprise), copies à pas, pixels, échantillonnage, réductions.
// Chaque cas tourne seul (tenseurs Nchw) puis entouré de LeakyRelu, ce qui range ses tenseurs
// internes en Nhwc16 quand l'opération le permet.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/net/engine.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/compute/buffer.h"
#include "lower/graph.h"
#include "lower/import.h"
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

// Le modèle à une opération op(x, constantes...) -> y, puis la même entourée de LeakyRelu.
struct OpCase {
  std::string op;
  std::vector<std::int64_t> x;
  std::vector<std::string> extra_inputs;  // noms d'initialiseurs déjà posés par setup
  std::vector<kirari::lower::test::ProtoWriter> attrs;
  std::function<void(ModelBuilder&)> setup;
  float lo = -1.0F;  // plage de l'entrée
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
    INFO(c.op << (wrapped ? " entouré" : " seul") << ", tenseurs Nhwc16 : " << nhwc_count(graph));
    const std::vector<kirari::lower::NamedValue> inputs{{"x", test_values(type, c.x, 1, c.lo, c.hi)}};
    check_graph(rig, graph, inputs, kFp32);
  }
}

}  // namespace

TEST_CASE("Réseau : opérations élément par élément et diffusion", "[vk_backend][net]") {
  check_op({.op = "Relu", .x = {1, 3, 7, 9}});
  check_op({.op = "Sigmoid", .x = {1, 4, 5, 6}});
  check_op({.op = "Tanh", .x = {2, 3, 4, 5}});
  // Loin de zéro, là où exp déborde sans les bornes des noyaux (S3-09 ; ggml essaie ses unaires sur
  // [-150, 150]).
  check_op({.op = "Tanh", .x = {2, 3, 4, 5}, .lo = -60.0F, .hi = 60.0F});
  check_op({.op = "Sigmoid", .x = {1, 4, 5, 6}, .lo = -150.0F, .hi = 150.0F});
  // Paire Q/DQ INT8 fusionnée : arrondi entier à l'échelle posée, saturé à [-128, 127] × s.
  check_op({.op = "FakeQuantInt8", .x = {1, 3, 7, 9}, .extra_inputs = {"s"}, .setup = [](ModelBuilder& m) {
              m.initializer(tensor_f32("s", {}, std::vector<float>{0.004F}));
            }});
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

TEST_CASE("Réseau : deux entrées de même forme", "[vk_backend][net]") {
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

TEST_CASE("Réseau : copies à pas (Concat, Split, Slice, Transpose, Reshape)", "[vk_backend][net]") {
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

// Un Concat de TemporalFix en petit, en float16 : la sortie d'une Conv (en place dans sa tranche), puis des
// tranches de 3, 4 et 1 canaux d'autres opérations, lu par une Conv (Nhwc16) : une seule passe
// (net_concat.comp), qui laisse la tranche en place intacte.
TEST_CASE("Réseau : Concat en une passe, entrée en place comprise", "[vk_backend][net]") {
  NetRig rig = make_net_rig();
  if (!rig.target.f16_storage) {
    WARN("pas de stockage 16 bits : le Concat float16 n'est pas exécuté ici");
    return;
  }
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

// Onze entrées d'un canal (comme la Concat de 25 canaux de TemporalFix) : deux passes, des paquets de 8 et de
// 3 entrées, chacune n'écrivant que ses tranches.
TEST_CASE("Réseau : Concat de plus de 8 entrées en paquets", "[vk_backend][net]") {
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

TEST_CASE("Réseau : pixels (DepthToSpace, SpaceToDepth, Pad)", "[vk_backend][net]") {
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

TEST_CASE("Réseau : SpaceToDepth CRD (pixel_unshuffle)", "[vk_backend][net]") {
  NetRig rig = make_net_rig();
  ModelBuilder m;
  m.input("x", {1, 3, 6, 8}).node("SpaceToDepth", {"x"}, {"y"}, {attr_int("blocksize", 2)}).output("y");
  kirari::lower::Graph graph = build(m, false);
  std::get<kirari::lower::BlockAttrs>(graph.nodes[0].attrs).mode = kirari::lower::BlockMode::Crd;
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F32, {1, 3, 6, 8}, 5)}};
  check_graph(rig, graph, inputs, kFp32);
}

TEST_CASE("Réseau : échantillonnage (Resize, GridSample)", "[vk_backend][net]") {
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

TEST_CASE("Réseau : réductions (ReduceMean, AveragePool)", "[vk_backend][net]") {
  check_op(
      {.op = "ReduceMean", .x = {1, 3, 6, 5}, .attrs = {attr_ints("axes", {2, 3}), attr_int("keepdims", 1)}});
  check_op(
      {.op = "ReduceMean", .x = {2, 4, 3, 5}, .attrs = {attr_ints("axes", {1}), attr_int("keepdims", 0)}});
  // Assez d'éléments par sortie pour un groupe de 256 fils par sortie (net_reduce.comp, GROUP 1).
  check_op({.op = "ReduceMean",
            .x = {2, 3, 40, 48},
            .attrs = {attr_ints("axes", {1, 2, 3}), attr_int("keepdims", 1)}});
  // Deux sorties de 76 800 éléments : en deux étages, 18 morceaux par sortie (net_reduce.comp, GROUP 2 et 3).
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

// Les opérations de TemporalFix (docs/temporalfix.md) : ses pondérations par appui et ses grilles.
TEST_CASE("Réseau : ReduceSum, ReduceL2, CumSum, Expand, Abs", "[vk_backend][net]") {
  check_op({.op = "Abs", .x = {1, 3, 5, 6}});
  check_op({.op = "Neg", .x = {1, 3, 5, 6}});
  // Le temps de GMFSS étendu à un plan : un Tile d'axes 1, réécrit en Expand (tiles_as_expands).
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

// TemporalFix range ses images en 1 × 7 × C × H × W et en tire des appuis par Gather : le graphe ramené au
// rang 4 (lower/pass_rank.cpp) tourne sur l'appareil comme dans l'interpréteur.
TEST_CASE("Réseau : Gather d'appuis sur un tenseur de rang 5 ramené au rang 4", "[vk_backend][net]") {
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

TEST_CASE("Réseau : Cast vers float16 et calcul en float16", "[vk_backend][net]") {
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

TEST_CASE("Réseau : un tenseur float16 qui déborde se plafonne au lieu de devenir infini",
          "[vk_backend][net]") {
  // B49-02 : float16_t(80000.0) vaut +Inf, que les couches suivantes propagent en NaN ; le rangement plafonne
  // à ±65 504, le plus grand float16 fini.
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
    INFO("élément " << i << " : " << got[0].f[i]);
    CHECK(std::isfinite(got[0].f[i]));
    CHECK(got[0].f[i] == std::clamp(2.0F * x.f[i], -65504.0F, 65504.0F));
  }
}

TEST_CASE("Réseau : opérateur sans noyau refusé à l'abaissement", "[vk_backend][net]") {
  ModelBuilder m;
  m.input("x", {1, 3, 4, 4}).node("Shape", {"x"}, {"y"}).output("y", kirari::lower::onnx::kInt64);
  const kirari::lower::Graph graph = build(m, false);
  const auto refused = vk::net::candidates(graph, 0, {});
  require_refusal(refused, kirari::RefusalCode::OperatorUnknown);
}

TEST_CASE("Réseau : un tampon détruit fait oublier son jeu", "[vk_backend][net]") {
  // Une valeur de poignée se réutilise après destruction : un jeu qui liait l'ancien tampon ne se
  // rejoue plus, ses descripteurs portant l'adresse d'une mémoire rendue ; le nouveau se
  // réenregistre sur le tampon de même forme.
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
  // Le jeu refait sur le nouveau tampon calcule juste : again, prérempli d'une sentinelle, reçoit le
  // calcul de l'entrée envoyée (S3-08 ; check_graph créait un moteur neuf et ne relisait pas again).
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
