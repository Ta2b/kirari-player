// La Conv par tuiles en mémoire partagée (net_conv.glsl, KIRARI_CONV_TILED) : proposée sur une entrée float16
// en Nhwc16 seulement, derrière le direct ; chacun de ses réglages (tranches de K comprises) redonne
// l'interpréteur, canaux qui ne remplissent pas un paquet, résiduel, pas de 2 et sortie de canaux non
// multiples de 16 compris.
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::lower::test::attr_ints;
using kirari::lower::test::ModelBuilder;

namespace {

// 1 × 1 de 24 à 40 (entrée du graphe en Nchw : pas de tuiles), 3 × 3 de 40 à 40 avec résiduel, 3 × 3 de pas 2
// de 40 à 52, 3 × 3 de 52 à 16 en sortie.
kirari::lower::Graph tiled_graph() {
  ModelBuilder m;
  m.input("x", {1, 24, 9, 13}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w1", {40, 24, 1, 1}, true, 81, 0.2F);
  add_weight(m, "b1", {40}, true, 82);
  add_weight(m, "w2", {40, 40, 3, 3}, true, 83, 0.1F);
  add_weight(m, "b2", {40}, true, 84);
  add_weight(m, "w3", {52, 40, 3, 3}, true, 85, 0.1F);
  add_weight(m, "w4", {16, 52, 3, 3}, true, 86, 0.1F);
  const auto same = attr_ints("pads", {1, 1, 1, 1});
  m.node("Conv", {"x", "w1", "b1"}, {"c1"}).node("Relu", {"c1"}, {"r1"});
  m.node("Conv", {"r1", "w2", "b2"}, {"c2"}, {same}).node("Add", {"c2", "r1"}, {"s2"});
  m.node("Relu", {"s2"}, {"r2"});
  m.node("Conv", {"r2", "w3"}, {"c3"}, {same, attr_ints("strides", {2, 2})}).node("Relu", {"c3"}, {"r3"});
  m.node("Conv", {"r3", "w4"}, {"y"}, {same}).output("y", kirari::lower::onnx::kFloat16);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

}  // namespace

TEST_CASE("Conv par tuiles : chaque réglage redonne l'interpréteur", "[vk_backend][net][conv][tiled]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const kirari::lower::Graph graph = tiled_graph();
  const std::vector<vk::net::KernelChoice> defaults =
      require_value(vk::net::default_choices(graph, rig.target));
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F16, {1, 24, 9, 13}, 87)}};
  std::size_t checked = 0;
  std::size_t nodes = 0;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto candidates = require_value(vk::net::candidates(graph, k, rig.target));
    if (std::ranges::none_of(candidates, [](const auto& c) { return c.variant == "tiled"; })) continue;
    ++nodes;
    CHECK(candidates.front().variant != "tiled");  // derrière le direct, sa référence
    for (const vk::net::KernelChoice& c : candidates) {
      if (c.variant != "tiled") continue;
      std::vector<vk::net::KernelChoice> choices = defaults;
      choices[k] = c;
      std::string tuning;
      for (const std::uint32_t t : c.tuning) tuning += " " + std::to_string(t);
      INFO("nœud " << k << " : tiled" << tuning);
      check_graph(rig, graph, inputs, kFp16, choices);
      ++checked;
    }
  }
  CHECK(nodes == 3);  // les trois 3 × 3 ; la 1 × 1 lit l'entrée du graphe en Nchw
  CHECK(checked >= 3 * 13);
}
