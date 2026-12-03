// La variante c64_wino (Winograd F(2,3) vertical des 3 × 3 de 64 canaux, net/conv_c64_wino.h) : proposée
// seulement pour ses Conv et là où les tuiles à sommes float16 existent ; mémoire partagée comptée par l'hôte
// égale à celle du module SPIR-V ; sur un appareil qui a ces tuiles, ses sorties contre l'interpréteur
// (résiduel, porte de SPAN, bords de l'image incomplets).
#include <algorithm>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/net/conv_c64_wino.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "kirari_vk_backend_spirv.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "spirv_shared.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::lower::test::attr_ints;
using kirari::lower::test::ModelBuilder;

namespace {

kirari::lower::Graph build(const ModelBuilder& model) {
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(model.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

// Conv 3 × 3 16 → c + Relu, Conv 3 × 3 c → c + Relu, Conv 3 × 3 c → c + résiduel, puis la porte de SPAN
// ((c3 + r1) × (sigmoïde(c3) − 0,5)) : les deux dernières lisent du Nhwc16.
ModelBuilder body_model(std::int64_t c, std::int64_t h, std::int64_t w) {
  ModelBuilder m;
  m.input("x", {1, 16, h, w}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w1", {c, 16, 3, 3}, true, 31);
  add_weight(m, "b1", {c}, true, 32);
  add_weight(m, "w2", {c, c, 3, 3}, true, 33, 0.1F);
  add_weight(m, "b2", {c}, true, 34);
  add_weight(m, "w3", {c, c, 3, 3}, true, 35, 0.1F);
  add_weight(m, "b3", {c}, true, 36);
  const auto same = attr_ints("pads", {1, 1, 1, 1});
  m.node("Conv", {"x", "w1", "b1"}, {"c1"}, {same}).node("Relu", {"c1"}, {"r1"});
  m.node("Conv", {"r1", "w2", "b2"}, {"c2"}, {same}).node("Relu", {"c2"}, {"r2"});
  m.node("Conv", {"r2", "w3", "b3"}, {"c3"}, {same}).node("Add", {"c3", "r2"}, {"s3"});
  m.node("Sigmoid", {"s3"}, {"g"}).output("s3", kirari::lower::onnx::kFloat16);
  m.output("g", kirari::lower::onnx::kFloat16);
  return m;
}

// La fin de bloc de SPAN : c3 = Conv 3 × 3, puis (c3 + r2) × sigmoïde(Conv 1 × 1 (c3)), que l'optimiseur
// range en une Conv 1 × 1 à porte ; une 3 × 3 relit la sortie de la porte (le plan mémoire ne doit pas la
// ranger sur r2).
ModelBuilder gate_model(std::int64_t h, std::int64_t w) {
  ModelBuilder m;
  m.input("x", {1, 16, h, w}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w1", {64, 16, 3, 3}, true, 51);
  add_weight(m, "b1", {64}, true, 52);
  add_weight(m, "w2", {64, 64, 3, 3}, true, 53, 0.1F);
  add_weight(m, "b2", {64}, true, 54);
  add_weight(m, "w3", {64, 64, 3, 3}, true, 55, 0.1F);
  add_weight(m, "b3", {64}, true, 56);
  add_weight(m, "w4", {64, 64, 1, 1}, true, 57, 0.2F);
  add_weight(m, "b4", {64}, true, 58);
  add_weight(m, "w5", {64, 64, 3, 3}, true, 59, 0.1F);
  add_weight(m, "b5", {64}, true, 60);
  const auto same = attr_ints("pads", {1, 1, 1, 1});
  m.node("Conv", {"x", "w1", "b1"}, {"c1"}, {same}).node("Relu", {"c1"}, {"r1"});
  m.node("Conv", {"r1", "w2", "b2"}, {"c2"}, {same}).node("Relu", {"c2"}, {"r2"});
  m.node("Conv", {"r2", "w3", "b3"}, {"c3"}, {same});
  m.node("Conv", {"c3", "w4", "b4"}, {"c4"}).node("Sigmoid", {"c4"}, {"a"});
  m.node("Add", {"c3", "r2"}, {"s"}).node("Mul", {"s", "a"}, {"g"});
  m.node("Conv", {"g", "w5", "b5"}, {"c5"}, {same}).node("Relu", {"c5"}, {"y"});
  m.output("y", kirari::lower::onnx::kFloat16);
  return m;
}

vk::net::Target rtx_target() {
  return {.f16_storage = true,
          .f16_math = true,
          .matrix_units = true,
          .matrix_f16_acc = true,
          .subgroup_size = 32,
          .subgroup_min = 32,
          .subgroup_max = 32,
          .max_shared_memory = 49152,
          .max_workgroup_invocations = 1024};
}

bool is_wino(const vk::net::KernelChoice& c) {
  return c.variant == vk::net::detail::kC64Wino;
}

std::size_t wino_layers(const kirari::lower::Graph& graph, const vk::net::Target& target) {
  std::size_t count = 0;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k)
    count += std::ranges::any_of(require_value(vk::net::candidates(graph, k, target)), is_wino) ? 1U : 0U;
  return count;
}

}  // namespace

TEST_CASE("Réseau : c64_wino proposée pour les 3 × 3 de 64 canaux seulement", "[vk_backend][conv][wino64]") {
  const vk::net::Target target = rtx_target();
  // La première Conv lit l'entrée du graphe (16 canaux) : seules les deux suivantes.
  CHECK(wino_layers(build(body_model(64, 13, 37)), target) == 2);
  CHECK(wino_layers(build(body_model(48, 13, 37)), target) == 0);
  vk::net::Target f32_sums = target;
  f32_sums.matrix_f16_acc = false;
  CHECK(wino_layers(build(body_model(64, 13, 37)), f32_sums) == 0);
  vk::net::Target wave64 = target;
  wave64.subgroup_size = wave64.subgroup_min = wave64.subgroup_max = 64;
  CHECK(wino_layers(build(body_model(64, 13, 37)), wave64) == 0);
}

TEST_CASE("Réseau : mémoire partagée de c64_wino égale à celle de son module SPIR-V",
          "[vk_backend][conv][wino64]") {
  const std::span<const std::uint32_t> words = vk::net::spirv::words(vk::net::detail::kC64WinoShader);
  REQUIRE_FALSE(words.empty());
  for (const std::uint32_t pairs : {1U, 2U}) {
    INFO(pairs << " paires");
    const std::map<std::uint32_t, std::uint32_t> c{{30, pairs}, {31, pairs * 64}, {32, 2}};
    CHECK(spirv_shared_bytes(words, c).value_or(0) == vk::net::detail::c64_wino_shared_bytes(pairs));
  }
  CHECK(vk::net::detail::c64_wino_shared_bytes(2) <= rtx_target().max_shared_memory);
}

TEST_CASE("Réseau : la porte de SPAN fondue dans la 3 × 3 c64_wino qui la précède",
          "[vk_backend][conv][wino64]") {
  const kirari::lower::Graph graph = build(gate_model(13, 37));
  const vk::net::Target target = rtx_target();
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, target));
  std::size_t wino = 0;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto options = require_value(vk::net::candidates(graph, k, target));
    const auto found = std::ranges::find_if(options, is_wino);
    if (found == options.end()) continue;
    choices[k] = *found;
    ++wino;
  }
  REQUIRE(wino == 3);  // c2, c3 et c5
  const vk::net::Program program = require_value(vk::net::lower(graph, choices, target));
  // Une Conv de moins à émettre : la porte, calculée par c3 (constante 35 à 1).
  CHECK(program.dispatches.size() + 1 == graph.nodes.size());
  const auto fused = std::ranges::count_if(program.dispatches, [](const vk::net::Dispatch& d) {
    return d.shader == vk::net::detail::kC64WinoShader && d.constants.size() == 40 && d.constants[35] == 1U;
  });
  CHECK(fused == 1);
}

// Sommes en float16 : l'écart de coopmat_acc16, plus large que kFp16.
TEST_CASE("Réseau : c64_wino contre l'interpréteur sur l'appareil", "[vk_backend][net][conv][wino64]") {
  NetRig rig = make_net_rig();
  if (!rig.target.matrix_f16_acc) {
    WARN("pas de tuiles à sommes float16 sur " << rig.context->caps().device_name
                                               << " : la variante c64_wino n'est pas exécutée ici");
    return;
  }
  constexpr Tolerance kSums16{.rtol = 2e-2F, .atol = 1e-2F};
  for (const auto& [h, w, gated] : {std::tuple<std::int64_t, std::int64_t, bool>{13, 37, false},
                                    {8, 64, false},
                                    {5, 3, false},
                                    {13, 37, true},
                                    {6, 32, true}}) {
    INFO(h << " × " << w << (gated ? ", porte" : ""));
    const kirari::lower::Graph graph = build(gated ? gate_model(h, w) : body_model(64, h, w));
    const std::vector<kirari::lower::NamedValue> inputs{
        {"x", test_values(kirari::lower::DataType::F16, {1, 16, h, w}, 41)}};
    const auto defaults = require_value(vk::net::default_choices(graph, rig.target));
    for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
      for (const vk::net::KernelChoice& option : require_value(vk::net::candidates(graph, k, rig.target))) {
        if (!is_wino(option)) continue;
        std::vector<vk::net::KernelChoice> choices = defaults;
        choices[k] = option;
        INFO("nœud " << k << " : " << option.tuning[0] << " paires, " << option.tuning[1] << " parts");
        check_graph(rig, graph, inputs, kSums16, choices);
      }
    }
    // Toutes les couches éligibles à la fois : la porte fondue entre deux c64_wino.
    std::vector<vk::net::KernelChoice> all = defaults;
    for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
      const auto options = require_value(vk::net::candidates(graph, k, rig.target));
      if (const auto found = std::ranges::find_if(options, is_wino); found != options.end()) all[k] = *found;
    }
    check_graph(rig, graph, inputs, kSums16, all);
  }
}
