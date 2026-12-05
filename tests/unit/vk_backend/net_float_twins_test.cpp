// Les jumeaux en sommes float des réglages du fp16 empaqueté (net/conv_float_twins.h, --vk-float-twins) :
// absents sans l'essai, proposés avec lui sur une carte qui calcule en fp16 (RDNA 2 : sous-groupes de 32 ou
// 64), tous aux sommes float, donc gardés par la porte stricte ; sur l'appareil du système, chacun redonne
// l'interpréteur.
#include <algorithm>
#include <cstdint>
#include <ranges>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/autotune.h"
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

// Conv 3 × 3 de 48 à 16 canaux en float16 sur une petite image (découpe de K proposée), puis une 3 × 3 de 16
// à 16 en Nhwc16 (Winograd proposé).
kirari::lower::Graph twin_graph() {
  ModelBuilder m;
  m.input("x", {1, 48, 6, 10}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w1", {16, 48, 3, 3}, true, 71, 0.1F);
  add_weight(m, "b1", {16}, true, 72);
  add_weight(m, "w2", {16, 16, 3, 3}, true, 73, 0.1F);
  add_weight(m, "b2", {16}, true, 74);
  const auto same = attr_ints("pads", {1, 1, 1, 1});
  m.node("Conv", {"x", "w1", "b1"}, {"c1"}, {same}).node("Relu", {"c1"}, {"r1"});
  m.node("Conv", {"r1", "w2", "b2"}, {"y"}, {same}).output("y", kirari::lower::onnx::kFloat16);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

// Une RX 6500 sous RADV : fp16 de calcul, pas de matrices, sous-groupes de 32 ou 64.
vk::net::Target rdna2_target(bool twins) {
  return {.f16_storage = true,
          .f16_math = true,
          .float_twins = twins,
          .subgroup_size = 64,
          .subgroup_min = 32,
          .subgroup_max = 64,
          .max_workgroup_invocations = 1024};
}

// Un réglage que seul le fp16 empaqueté proposait : plusieurs pixels, sous-groupe exigé ou découpe de K.
bool blocked(const vk::net::KernelChoice& c) {
  return (c.variant == "direct" && c.tuning.size() > 2) || (c.variant == "winograd" && c.tuning.size() == 4);
}

}  // namespace

TEST_CASE("Jumeaux float : proposés sur essai seulement, gardés par la porte stricte",
          "[vk_backend][conv][twins]") {
  const kirari::lower::Graph graph = twin_graph();
  std::size_t twins = 0;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    if (graph.nodes[k].op != kirari::lower::OpKind::Conv) continue;
    const auto before = require_value(vk::net::candidates(graph, k, rdna2_target(false)));
    const auto after = require_value(vk::net::candidates(graph, k, rdna2_target(true)));
    INFO("nœud " << k << " : " << before.size() << " candidats, " << after.size() << " avec l'essai");
    CHECK(std::ranges::none_of(before, blocked));
    // Les candidats d'avant restent, dans leur ordre : le choix par défaut ne change pas.
    REQUIRE(after.size() > before.size());
    CHECK(std::ranges::equal(before, after | std::views::take(before.size())));
    for (const vk::net::KernelChoice& c : after) {
      if (!c.variant.ends_with("_f16p") || c.tuning.size() <= 2) continue;
      if (c.variant == "winograd_f16p" && c.tuning.size() != 4) continue;
      std::string base = c.variant.substr(0, c.variant.size() - 5);
      const vk::net::KernelChoice twin{.variant = base, .tuning = c.tuning};
      INFO(c.variant << " à " << c.tuning.size() << " réglages");
      CHECK(std::ranges::contains(after, twin));
      CHECK_FALSE(vk::net::low_precision(twin));
    }
    twins += static_cast<std::size_t>(std::ranges::count_if(after, blocked));
  }
  CHECK(twins >= 6);  // pixels 2 et 4, sous-groupe de 32, découpes de K, Winograd en wave32
}

TEST_CASE("Jumeaux float : chacun redonne l'interpréteur", "[vk_backend][net][conv][twins]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  rig.target.float_twins = true;
  const kirari::lower::Graph graph = twin_graph();
  const std::vector<vk::net::KernelChoice> defaults =
      require_value(vk::net::default_choices(graph, rig.target));
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F16, {1, 48, 6, 10}, 75)}};
  std::size_t checked = 0;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    for (const vk::net::KernelChoice& c : require_value(vk::net::candidates(graph, k, rig.target))) {
      if (!blocked(c)) continue;
      std::vector<vk::net::KernelChoice> choices = defaults;
      choices[k] = c;
      std::string tuning;
      for (const std::uint32_t t : c.tuning) tuning += " " + std::to_string(t);
      INFO("nœud " << k << " : " << c.variant << tuning);
      check_graph(rig, graph, inputs, kFp16, choices);
      ++checked;
    }
  }
  if (checked == 0) SKIP("pas de fp16 de calcul : aucun jumeau sur " << rig.context->caps().device_name);
}
