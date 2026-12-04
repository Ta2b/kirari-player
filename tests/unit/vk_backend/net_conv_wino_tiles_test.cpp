// Variante winograd_tiles (net/conv_wino_tiles.h) contre l'interpréteur, et au bit près contre winograd aux
// mêmes quads : largeurs qui ne tombent pas sur un multiple de 2 × WT, canaux d'entrée impairs (le dernier
// canal seul), activation et DepthToSpace fondus, en sommes float et en fp16 empaqueté. Cible sans matrices
// coopératives, celle où Winograd est proposé.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/net/conv_wino_tiles.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

namespace kirari::gpu::vk::test {
namespace {

namespace lw = kirari::lower;
using lw::test::attr_int;
using lw::test::attr_ints;
using lw::test::ModelBuilder;

// 1 × 1 vers cin canaux (l'entrée de la 3 × 3 devient une activation en Nhwc16), 3 × 3 vers cout et Relu,
// DepthToSpace 2 fondu.
lw::Graph wino_graph(std::int64_t cin, std::int64_t cout, std::int64_t w) {
  ModelBuilder m;
  m.input("x", {1, 3, 7, w}, lw::onnx::kFloat16);
  add_weight(m, "w0", {cin, 3, 1, 1}, true, 81);
  add_weight(m, "b0", {cin}, true, 82);
  add_weight(m, "w1", {cout, cin, 3, 3}, true, 83, 0.2F);
  add_weight(m, "b1", {cout}, true, 84);
  m.node("Conv", {"x", "w0", "b0"}, {"c0"});
  m.node("Conv", {"c0", "w1", "b1"}, {"c1"}, {attr_ints("pads", {1, 1, 1, 1})}).node("Relu", {"c1"}, {"r1"});
  m.node("DepthToSpace", {"r1"}, {"y"}, {attr_int("blocksize", 2)}).output("y", lw::onnx::kFloat16);
  lw::Graph graph = require_value(lw::load_onnx(m.bytes()));
  require_ok(lw::infer_shapes(graph));
  (void)require_value(lw::optimize(graph));
  return graph;
}

std::size_t winograd_node(const lw::Graph& graph) {
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const lw::Node& n = graph.nodes[k];
    if (n.op == lw::OpKind::Conv && graph.tensors[n.inputs[1]].dims[2] == 3) return k;
  }
  FAIL("pas de Conv 3 × 3");
  return 0;
}

}  // namespace

TEST_CASE("Réseau : Winograd à plusieurs tuiles par invocation", "[vk_backend][net][conv][winograd]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  rig.target.matrix_units = false;
  rig.target.matrix_first = false;
  struct Case {
    std::int64_t cin, cout, w;
  };
  for (const Case c : {Case{8, 8, 13}, Case{13, 12, 16}, Case{32, 20, 11}}) {
    INFO("cin " << c.cin << ", cout " << c.cout << ", largeur " << c.w);
    const lw::Graph graph = wino_graph(c.cin, c.cout, c.w);
    const std::size_t node = winograd_node(graph);
    const auto options = require_value(net::candidates(graph, node, rig.target));
    const std::vector<lw::NamedValue> inputs{{"x", test_values(lw::DataType::F16, {1, 3, 7, c.w}, 85)}};
    std::vector<net::KernelChoice> choices = require_value(net::default_choices(graph, rig.target));
    std::vector<net::KernelChoice> tiles;
    for (const net::KernelChoice& o : options) {
      if (net::detail::wino_tiles_base(o.variant)) tiles.push_back(o);
    }
    // Proposés : WT 2 à un quad, en float et en fp16 empaqueté.
    CHECK(tiles.size() >= 2);
    // Hors des candidats mais permis : WT 4, et deux quads à WT 2.
    tiles.push_back({.variant = "winograd_tiles", .tuning = {1, 64, 4}});
    tiles.push_back({.variant = "winograd_tiles_f16p", .tuning = {2, 64, 2}});
    for (const net::KernelChoice& tiled : tiles) {
      const auto base = net::detail::wino_tiles_base(tiled.variant);
      INFO(tiled.variant << " " << tiled.tuning[0] << "," << tiled.tuning[1] << "," << tiled.tuning[2]);
      choices[node] = tiled;
      check_graph(rig, graph, inputs, kFp16, choices);
      const auto got = run_on_device(rig, graph, inputs, choices);
      choices[node] = {.variant = std::string(*base), .tuning = {tiled.tuning[0], tiled.tuning[1]}};
      REQUIRE(std::ranges::find(options, choices[node]) != options.end());
      const auto want = run_on_device(rig, graph, inputs, choices);
      // Même ordre des sommes, mais le pilote peut contracter autrement (FMA) : au bit près sous lavapipe,
      // à deux unités de float16 près sur NVIDIA.
      REQUIRE(got[0].f.size() == want[0].f.size());
      std::size_t apart = 0;
      for (std::size_t i = 0; i < want[0].f.size(); ++i) {
        if (std::abs(got[0].f[i] - want[0].f[i]) > 2.0F / 1024.0F * std::max(1.0F, std::abs(want[0].f[i])))
          ++apart;
      }
      CHECK(apart == 0);
    }
  }
}

TEST_CASE("Réseau : winograd_tiles refuse un réglage hors de ses bornes",
          "[vk_backend][net][conv][winograd]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  rig.target.matrix_units = false;
  const lw::Graph graph = wino_graph(8, 8, 13);
  const std::size_t node = winograd_node(graph);
  for (const net::KernelChoice& bad :
       {net::KernelChoice{.variant = "winograd_tiles", .tuning = {1, 64}},
        net::KernelChoice{.variant = "winograd_tiles", .tuning = {2, 64, 4}},
        net::KernelChoice{.variant = "winograd_tiles_f16p", .tuning = {1, 64, 1}}}) {
    net::Lowerer lowerer(graph, rig.target);
    for (std::size_t k = 0; k < node; ++k) {
      const auto first = require_value(net::candidates(graph, k, rig.target)).front();
      require_ok(lowerer.node(k, first));
    }
    require_refusal(lowerer.node(node, bad), RefusalCode::InputMismatch);
  }
}

}  // namespace kirari::gpu::vk::test
