// La variante c64_wino (Winograd F(2,3) vertical des 3 × 3 de 64 canaux, net/conv_c64_wino.h) : proposée
// seulement pour ses Conv et là où les tuiles à sommes float16 existent ; mémoire partagée comptée par l'hôte
// égale à celle du module SPIR-V ; sur un appareil qui a ces tuiles, ses sorties contre l'interpréteur
// (résiduel, porte de SPAN, bords de l'image incomplets).
#include <algorithm>
#include <cstdint>
#include <map>
#include <span>
#include <string>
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

// Sommes en float16 : l'écart de coopmat_acc16, plus large que kFp16.
TEST_CASE("Réseau : c64_wino contre l'interpréteur sur l'appareil", "[vk_backend][net][conv][wino64]") {
  NetRig rig = make_net_rig();
  if (!rig.target.matrix_f16_acc) {
    WARN("pas de tuiles à sommes float16 sur " << rig.context->caps().device_name
                                               << " : la variante c64_wino n'est pas exécutée ici");
    return;
  }
  constexpr Tolerance kSums16{.rtol = 2e-2F, .atol = 1e-2F};
  for (const auto& [h, w] : {std::pair<std::int64_t, std::int64_t>{13, 37}, {8, 64}, {5, 3}}) {
    INFO(h << " × " << w);
    const kirari::lower::Graph graph = build(body_model(64, h, w));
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
  }
}
