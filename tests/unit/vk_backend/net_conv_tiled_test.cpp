// La Conv par tuiles en mémoire partagée (net_conv.glsl, KIRARI_CONV_TILED) : proposée sur une entrée float16
// en Nhwc16 seulement, derrière le direct ; chacun de ses réglages (tranches de K comprises) redonne
// l'interpréteur, canaux qui ne remplissent pas un paquet, résiduel, pas de 2, 1 × 1 et sortie de canaux non
// multiples de 16 compris. Sa variante en produits float16 par paires (KIRARI_CONV_DOT2, Target::f16_dot2) de
// même : écrite en GLSL ordinaire partout où le fp16 existe, par VK_VALVE_shader_mixed_float_dot_product là
// où le pilote l'expose (RADV seul en Mesa 26.3.1). Sans matrices, des blocs de 12 quads pour 48 et 96
// canaux.
#include <algorithm>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "kirari_vk_backend_spirv.h"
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

// 1 × 1 de 24 à 40 (entrée en Nchw), 3 × 3 de 40 à 48, 3 × 3 de pas 2 de 48 à 96, 3 × 3 de 96 à 16 en sortie
// : deux sorties que 12 quads couvrent sans perte et 16 non.
kirari::lower::Graph quads12_graph() {
  ModelBuilder m;
  m.input("x", {1, 24, 9, 13}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w1", {40, 24, 1, 1}, true, 91, 0.2F);
  add_weight(m, "w2", {48, 40, 3, 3}, true, 92, 0.1F);
  add_weight(m, "b2", {48}, true, 93);
  add_weight(m, "w3", {96, 48, 3, 3}, true, 94, 0.1F);
  add_weight(m, "w4", {16, 96, 3, 3}, true, 95, 0.1F);
  const auto same = attr_ints("pads", {1, 1, 1, 1});
  m.node("Conv", {"x", "w1"}, {"c1"}).node("Relu", {"c1"}, {"r1"});
  m.node("Conv", {"r1", "w2", "b2"}, {"c2"}, {same}).node("Relu", {"c2"}, {"r2"});
  m.node("Conv", {"r2", "w3"}, {"c3"}, {same, attr_ints("strides", {2, 2})}).node("Relu", {"c3"}, {"r3"});
  m.node("Conv", {"r3", "w4"}, {"y"}, {same}).output("y", kirari::lower::onnx::kFloat16);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

// 3 × 3 de 24 à 40 (entrée en Nchw), puis deux 1 × 1 sur Nhwc16 : de 40 à 48 avec biais, de 48 à 36 en
// sortie. Le choix déduit les prend aux tuiles sans matrices (tune/deduced.h).
kirari::lower::Graph pointwise_graph() {
  ModelBuilder m;
  m.input("x", {1, 24, 9, 13}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w1", {40, 24, 3, 3}, true, 101, 0.1F);
  add_weight(m, "w2", {48, 40, 1, 1}, true, 102, 0.2F);
  add_weight(m, "b2", {48}, true, 103);
  add_weight(m, "w3", {36, 48, 1, 1}, true, 104, 0.2F);
  m.node("Conv", {"x", "w1"}, {"c1"}, {attr_ints("pads", {1, 1, 1, 1})}).node("Relu", {"c1"}, {"r1"});
  m.node("Conv", {"r1", "w2", "b2"}, {"c2"}).node("Relu", {"c2"}, {"r2"});
  m.node("Conv", {"r2", "w3"}, {"y"}).output("y", kirari::lower::onnx::kFloat16);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

bool quads12(const vk::net::KernelChoice& c) {
  return c.variant == "tiled" && !c.tuning.empty() && c.tuning[0] == 12;
}

// Chaque réglage par tuiles de chaque nœud qui en a, comparé à l'interpréteur ; le nombre de nœuds et de
// réglages vérifiés.
std::pair<std::size_t, std::size_t> check_tiled(NetRig& rig, const kirari::lower::Graph& graph) {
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
    release_pipelines(rig);
  }
  return {nodes, checked};
}

// OpCapability DotProductFloat16AccFloat32VALVE (6912) dans un module : instruction 17, deux mots.
bool declares_capability(std::span<const std::uint32_t> words, std::uint32_t capability) {
  for (std::size_t i = 5; i < words.size();) {
    const std::uint32_t count = words[i] >> 16U;
    if ((words[i] & 0xFFFFU) == 17U && count == 2 && i + 1 < words.size() && words[i + 1] == capability)
      return true;
    i += count == 0 ? 1 : count;
  }
  return false;
}

}  // namespace

TEST_CASE("Conv par tuiles : chaque réglage redonne l'interpréteur", "[vk_backend][net][conv][tiled]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const auto [nodes, checked] = check_tiled(rig, tiled_graph());
  CHECK(nodes == 3);  // les trois 3 × 3 ; la 1 × 1 lit l'entrée du graphe en Nchw
  CHECK(checked >= 3 * 13);
}

TEST_CASE("Conv par tuiles : les 1 × 1 sur Nhwc16, chaque réglage redonne l'interpréteur",
          "[vk_backend][net][conv][tiled]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const kirari::lower::Graph graph = pointwise_graph();
  const auto [nodes, checked] = check_tiled(rig, graph);
  CHECK(nodes == 2);  // les deux 1 × 1 ; la 3 × 3 lit l'entrée du graphe en Nchw
  CHECK(checked >= 2 * 13);
  rig.target.f16_dot2 = true;
  rig.target.f16_dot2_glsl = true;
  const auto [dot2_nodes, dot2_checked] = check_tiled(rig, graph);
  CHECK(dot2_nodes == 2);
  CHECK(dot2_checked == checked);
}

TEST_CASE("Conv par tuiles : Target::f16_dot2 prend le module en produits float16 par paires",
          "[vk_backend][net][conv][tiled]") {
  const kirari::lower::Graph graph = tiled_graph();
  vk::net::Target target{
      .f16_storage = true, .f16_math = true, .max_shared_memory = 65536, .max_workgroup_invocations = 1024};
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, target));
  std::size_t tiled = 0;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    for (const vk::net::KernelChoice& c : require_value(vk::net::candidates(graph, k, target))) {
      if (c.variant != "tiled") continue;
      choices[k] = c;
      ++tiled;
      break;
    }
  }
  REQUIRE(tiled == 3);
  const auto modules = [&](const vk::net::Target& t) {
    std::vector<std::string> out;
    for (const vk::net::Dispatch& d : require_value(vk::net::lower(graph, choices, t)).dispatches)
      if (d.shader.starts_with("net_conv_tiled")) out.push_back(d.shader);
    return out;
  };
  CHECK(modules(target) == std::vector<std::string>(3, "net_conv_tiled_f16"));
  target.f16_dot2 = true;
  CHECK(modules(target) == std::vector<std::string>(3, "net_conv_tiled_dot2_f16"));
  target.f16_dot2_glsl = true;
  CHECK(modules(target) == std::vector<std::string>(3, "net_conv_tiled_dot2g_f16"));
  // Seul le module de l'extension demande la capacité de VK_VALVE_shader_mixed_float_dot_product.
  CHECK(declares_capability(vk::net::spirv::words("net_conv_tiled_dot2_f16"), 6912));
  CHECK_FALSE(declares_capability(vk::net::spirv::words("net_conv_tiled_dot2g_f16"), 6912));
  CHECK_FALSE(declares_capability(vk::net::spirv::words("net_conv_tiled_f16"), 6912));
}

// Le rangement par paires (x, poids en float16, bourrage) partout où le fp16 existe : le module en GLSL
// ordinaire ne diffère de celui de l'extension que par l'instruction.
TEST_CASE(
    "Conv par tuiles en produits float16 par paires écrits en GLSL : chaque réglage redonne l'interpréteur",
    "[vk_backend][net][conv][tiled]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  rig.target.f16_dot2 = true;
  rig.target.f16_dot2_glsl = true;
  const auto [nodes, checked] = check_tiled(rig, tiled_graph());
  CHECK(nodes == 3);
  CHECK(checked >= 3 * 13);
}

TEST_CASE("Conv par tuiles en produits float16 par paires : chaque réglage redonne l'interpréteur",
          "[vk_backend][net][conv][tiled]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  if (!rig.context->caps().enabled.mixed_float_dot)
    SKIP("VK_VALVE_shader_mixed_float_dot_product absente (RADV sur RDNA 2 et suivantes)");
  rig.target.f16_dot2 = true;
  const auto [nodes, checked] = check_tiled(rig, tiled_graph());
  CHECK(nodes == 3);
  CHECK(checked >= 3 * 13);
}

TEST_CASE("Conv par tuiles : blocs de 12 quads sans matrices, pour 48 et 96 canaux seulement",
          "[vk_backend][net][conv][tiled]") {
  const kirari::lower::Graph graph = quads12_graph();
  vk::net::Target target{
      .f16_storage = true, .f16_math = true, .max_shared_memory = 65536, .max_workgroup_invocations = 1024};
  std::vector<std::size_t> nodes;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto candidates = require_value(vk::net::candidates(graph, k, target));
    if (std::ranges::any_of(candidates, quads12)) nodes.push_back(k);
  }
  CHECK(nodes.size() == 2);  // 48 et 96 canaux ; ni la 1 × 1 (entrée en Nchw), ni la sortie de 16
  CHECK(vk::net::candidate_set(target).ends_with("q12"));
  // Avec matrices, la liste ne change pas : les tables relevées sous « c13 » restent les leurs.
  target.matrix_units = true;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k)
    CHECK(std::ranges::none_of(require_value(vk::net::candidates(graph, k, target)), quads12));
  CHECK_FALSE(vk::net::candidate_set(target).ends_with("q12"));
  target.matrix_units = false;  // tuiles 8 × 16 × 16 : des matrices aussi
  target.matrix_m8 = true;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k)
    CHECK(std::ranges::none_of(require_value(vk::net::candidates(graph, k, target)), quads12));
  CHECK_FALSE(vk::net::candidate_set(target).ends_with("q12"));
}

TEST_CASE(
    "Conv par tuiles de 12 quads : chaque réglage redonne l'interpréteur, en sommes float et par paires",
    "[vk_backend][net][conv][tiled]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  rig.target.matrix_units = false;
  const kirari::lower::Graph graph = quads12_graph();
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F16, {1, 24, 9, 13}, 96)}};
  for (const bool pairs : {false, true}) {
    rig.target.f16_dot2 = pairs;
    rig.target.f16_dot2_glsl = pairs;
    const std::vector<vk::net::KernelChoice> defaults =
        require_value(vk::net::default_choices(graph, rig.target));
    std::size_t checked = 0;
    for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
      for (const vk::net::KernelChoice& c : require_value(vk::net::candidates(graph, k, rig.target))) {
        if (!quads12(c)) continue;
        std::vector<vk::net::KernelChoice> choices = defaults;
        choices[k] = c;
        std::string tuning;
        for (const std::uint32_t t : c.tuning) tuning += " " + std::to_string(t);
        INFO("paires " << pairs << ", nœud " << k << " : tiled" << tuning);
        check_graph(rig, graph, inputs, kFp16, choices);
        ++checked;
      }
      release_pipelines(rig);
    }
    CHECK(checked >= 2 * 2);  // deux réglages de 12 quads sur chacune des deux Conv, tranches de K en plus
  }
}
