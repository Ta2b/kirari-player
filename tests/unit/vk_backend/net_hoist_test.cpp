// Resize qui réduit remonté devant Concat, Reshape et Split (net_hoist.h) : le graphe réécrit rend
// les mêmes valeurs que l'original à l'interpréteur, bit à bit, et l'appareil rend les mêmes
// valeurs que l'interpréteur sur le graphe réécrit ; les cas où rien ne se gagne restent intacts.
#include "gpu/vulkan/backend/net_hoist.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::lower::test::attr_int;
using kirari::lower::test::attr_string;
using kirari::lower::test::ModelBuilder;

namespace {

enum class Form { Scales, Sizes };

// x [2,7,H,W] → Split (3, 4) → Reshape [1,6] et [1,8] ; y [1,9] → Relu et Sigmoid ; Concat → Resize.
// extra : le Concat est aussi lu par un Relu (sa sortie pleine taille existe de toute façon) ;
// upscale : le Resize agrandit ; all_in_place : le Concat ne reçoit que les sorties de Relu et de Sigmoid.
ModelBuilder warped(Form form, bool extra, bool upscale, bool all_in_place = false) {
  ModelBuilder m;
  const std::int64_t h = upscale ? 4 : 16;
  const std::int64_t out = 8;
  m.input("x", {2, 7, h, h}).input("y", {1, 9, h, h});
  m.ints("split", {3, 4}).ints("shape_a", {1, 6, h, h}).ints("shape_b", {1, 8, h, h});
  m.node("Split", {"x", "split"}, {"s1", "s2"}, {attr_int("axis", 1)});
  m.node("Reshape", {"s1", "shape_a"}, {"a"}).node("Reshape", {"s2", "shape_b"}, {"b"});
  m.node("Relu", {"y"}, {"r"}).node("Sigmoid", {"y"}, {"q"});
  std::int64_t channels = 6 + 8 + 9 + 9;
  if (all_in_place) {
    m.node("Concat", {"r", "q"}, {"cat"}, {attr_int("axis", 1)});
    channels = 18;
  } else {
    m.node("Concat", {"a", "b", "r", "q"}, {"cat"}, {attr_int("axis", 1)});
  }
  if (form == Form::Scales) {
    const float scale = upscale ? 2.0F : 0.5F;
    m.weight("scales", {4}, {1.0F, 1.0F, scale, scale});
    m.node("Resize", {"cat", "", "scales"}, {"z"}, {attr_string("mode", "linear")});
  } else {
    m.ints("sizes", {1, channels, out, out});
    m.node("Resize", {"cat", "", "", "sizes"}, {"z"}, {attr_string("mode", "nearest")});
  }
  m.output("z");
  if (extra) {
    m.node("Relu", {"cat"}, {"w"});
    m.output("w");
  }
  return m;
}

kirari::lower::Graph build(const ModelBuilder& model) {
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(model.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

std::vector<kirari::lower::NamedValue> inputs_for(const kirari::lower::Graph& graph) {
  std::vector<kirari::lower::NamedValue> in;
  std::size_t seed = 3;
  for (const kirari::lower::TensorId id : graph.inputs) {
    const kirari::lower::Tensor& t = graph.tensors[id];
    in.push_back({t.name, test_values(kirari::lower::DataType::F32, t.dims, seed++, -2.0F, 2.0F)});
  }
  return in;
}

std::size_t count_op(const kirari::lower::Graph& graph, kirari::lower::OpKind op) {
  return static_cast<std::size_t>(
      std::ranges::count_if(graph.nodes, [&](const kirari::lower::Node& n) { return n.op == op; }));
}

// Plus grand nombre d'éléments écrit par un Concat, un Split ou un Reshape.
std::size_t largest_moved(const kirari::lower::Graph& graph) {
  std::size_t most = 0;
  for (const kirari::lower::Node& n : graph.nodes) {
    if (n.op != kirari::lower::OpKind::Concat && n.op != kirari::lower::OpKind::Split &&
        n.op != kirari::lower::OpKind::Reshape)
      continue;
    for (const kirari::lower::TensorId id : n.outputs)
      most = std::max(most, kirari::lower::element_count(graph.tensors[id].dims));
  }
  return most;
}

void check_hoisted(Form form) {
  NetRig rig = make_net_rig();
  const kirari::lower::Graph before = build(warped(form, false, false));
  kirari::lower::Graph after = before;
  CHECK(vk::net::hoist_downscales(after) == 4);  // Concat, deux Reshape, puis le Split
  (void)kirari::lower::eliminate_dead_code(after);
  require_ok(kirari::lower::validate(after));
  // Plus de Concat, de Split ni de Reshape à la taille d'origine : tout est à celle de la sortie.
  CHECK(largest_moved(before) == 32U * 16 * 16);
  CHECK(largest_moved(after) == 32U * 8 * 8);
  CHECK(count_op(after, kirari::lower::OpKind::Resize) == 3);
  const std::vector<kirari::lower::NamedValue> inputs = inputs_for(before);
  const std::vector<kirari::lower::Value> want = run_reference(before, inputs);
  const std::vector<kirari::lower::Value> got = run_reference(after, inputs);
  REQUIRE(got.size() == want.size());
  CHECK(got[0].dims == want[0].dims);
  CHECK(got[0].f == want[0].f);  // identiques bit à bit
  const std::vector<kirari::lower::Value> device = run_on_device(rig, after, inputs);
  REQUIRE(device.size() == want.size());
  require_close(device[0], want[0], kFp32, "z");
}

}  // namespace

TEST_CASE("Réseau : Resize remonté devant Concat, Reshape et Split (échelles)", "[vk_backend][net][hoist]") {
  check_hoisted(Form::Scales);
}

TEST_CASE("Réseau : Resize remonté devant Concat, Reshape et Split (tailles)", "[vk_backend][net][hoist]") {
  check_hoisted(Form::Sizes);
}

TEST_CASE("Réseau : Resize remonté, cas laissés intacts", "[vk_backend][net][hoist]") {
  for (const Form form : {Form::Scales, Form::Sizes}) {
    // Le Concat est aussi lu ailleurs : sa sortie pleine taille existe de toute façon.
    kirari::lower::Graph shared = build(warped(form, true, false));
    CHECK(vk::net::hoist_downscales(shared) == 0);
    // Un Resize qui agrandit : le remonter ferait copier davantage.
    kirari::lower::Graph bigger = build(warped(form, false, true));
    CHECK(vk::net::hoist_downscales(bigger) == 0);
    // Toutes les entrées écrites en place par leur producteur : le Concat ne copie rien.
    kirari::lower::Graph in_place = build(warped(form, false, false, true));
    CHECK(vk::net::hoist_downscales(in_place) == 0);
  }
}
