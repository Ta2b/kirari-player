// Écritures larges de la Conv directe (net_conv.glsl) : sortie float16 en Nhwc16, quatre canaux par écriture
// de 8 octets, huit par écriture de 16. Chaque variante directe contre l'interpréteur, puis contre la même
// variante à un quad et un pixel par invocation : chaque canal somme dans le même ordre quels que soient les
// quads et les pixels, seule la largeur des écritures change (au bit près sous lavapipe ; le pilote NVIDIA
// contracte autrement). Cout 16 (16 octets en fp16 empaqueté), 12 (une paire de quads incomplète : 8
// octets) et 10 (le dernier quad incomplet : 2).
// Banc caché, « kirari_vk_backend_tests "[.conv_ecritures_banc]" » : médiane de l'autotuner et empreinte de
// la sortie de chaque candidat direct, à comparer d'une version des shaders à l'autre.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <iostream>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

namespace kirari::gpu::vk::test {
namespace {

namespace lw = kirari::lower;
using lw::test::attr_ints;
using lw::test::ModelBuilder;

// 1 × 1 vers cin canaux (l'entrée de la 3 × 3 devient une activation en Nhwc16), 3 × 3 vers cout et Relu,
// 1 × 1 vers 3 canaux : la sortie de la 3 × 3, lue par une Conv, est rangée en Nhwc16.
lw::Graph store_graph(std::int64_t cin, std::int64_t cout, std::int64_t h, std::int64_t w) {
  ModelBuilder m;
  m.input("x", {1, 3, h, w}, lw::onnx::kFloat16);
  add_weight(m, "w0", {cin, 3, 1, 1}, true, 101);
  add_weight(m, "b0", {cin}, true, 102);
  add_weight(m, "w1", {cout, cin, 3, 3}, true, 103, 0.05F);
  add_weight(m, "b1", {cout}, true, 104);
  add_weight(m, "w2", {3, cout, 1, 1}, true, 105);
  m.node("Conv", {"x", "w0", "b0"}, {"c0"});
  m.node("Conv", {"c0", "w1", "b1"}, {"c1"}, {attr_ints("pads", {1, 1, 1, 1})}).node("Relu", {"c1"}, {"r1"});
  m.node("Conv", {"r1", "w2"}, {"y"}).output("y", lw::onnx::kFloat16);
  lw::Graph graph = require_value(lw::load_onnx(m.bytes()));
  require_ok(lw::infer_shapes(graph));
  (void)require_value(lw::optimize(graph));
  return graph;
}

std::size_t square_node(const lw::Graph& graph) {
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const lw::Node& n = graph.nodes[k];
    if (n.op == lw::OpKind::Conv && graph.tensors[n.inputs[1]].dims[2] == 3) return k;
  }
  FAIL("pas de Conv 3 × 3");
  return 0;
}

bool direct(const net::KernelChoice& c) {
  return c.variant == "direct" || c.variant == "direct_f16p";
}

}  // namespace

TEST_CASE("Réseau : écritures larges de la Conv directe, même ordre des sommes", "[vk_backend][net][conv]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  rig.target.matrix_units = false;
  rig.target.matrix_first = false;
  for (const std::int64_t cout : {16, 12, 10}) {
    INFO("cout " << cout);
    const lw::Graph graph = store_graph(24, cout, 5, 11);
    const std::size_t node = square_node(graph);
    REQUIRE(graph.tensors[graph.nodes[node].outputs[0]].layout == lw::Layout::Nhwc16);
    const std::vector<lw::NamedValue> inputs{{"x", test_values(lw::DataType::F16, {1, 3, 5, 11}, 105)}};
    std::vector<net::KernelChoice> choices = require_value(net::default_choices(graph, rig.target));
    std::vector<net::KernelChoice> tried;
    for (const net::KernelChoice& o : require_value(net::candidates(graph, node, rig.target))) {
      if (direct(o)) tried.push_back(o);
    }
    // Hors des candidats mais permis : quatre quads à deux pixels, deux quads à quatre.
    tried.push_back({.variant = "direct", .tuning = {4, 64, 2}});
    tried.push_back({.variant = "direct", .tuning = {2, 64, 4}});
    for (const net::KernelChoice& c : tried) {
      std::string tuning;
      for (const std::uint32_t t : c.tuning) tuning += std::format("{},", t);
      INFO(c.variant << " " << tuning);
      choices[node] = c;
      check_graph(rig, graph, inputs, kFp16, choices);
      // La découpe de K somme ses tranches à part : un autre ordre.
      if (c.tuning.size() == 5) continue;
      const auto got = run_on_device(rig, graph, inputs, choices);
      choices[node] = {.variant = c.variant, .tuning = {1, 64}};
      const auto want = run_on_device(rig, graph, inputs, choices);
      // Même ordre des sommes, mais le pilote peut contracter autrement (FMA) : au bit près sous lavapipe,
      // à deux unités de float16 près sur NVIDIA (Ada, pilote 620.85).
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

// Chaque candidat direct d'une 3 × 3 C → C après une 1 × 1 : médiane de l'autotuner, nœud seul, et
// l'empreinte de sa sortie (identique d'une version à l'autre quand seule la largeur des écritures change).
TEST_CASE("Banc : écritures larges de la Conv directe", "[.conv_ecritures_banc]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  rig.target.matrix_units = false;
  rig.target.matrix_first = false;
  DeviceProfile profile = profile_device(*rig.context);
  profile.target = rig.target;
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {},
                       {.warmup = 2, .passes = 7, .repeats = 1}, {});
  struct Square {
    std::int64_t c, h, w;
  };
  for (const Square s : {Square{64, 34, 60}, Square{128, 17, 30}}) {
    const lw::Graph graph = store_graph(s.c, s.c, s.h, s.w);
    const std::size_t node = square_node(graph);
    std::cout << std::format("\n== 3 × 3 {} → {}, {} × {}, {} ==\n", s.c, s.c, s.h, s.w,
                             rig.context->caps().device_name);
    for (const net::KernelChoice& c : require_value(net::candidates(graph, node, rig.target))) {
      if (!direct(c) || c.tuning.size() > 3) continue;
      const net::Measured m = require_value(tuner.measure(graph, node, c));
      std::string tuning;
      for (const std::uint32_t t : c.tuning) tuning += std::format("{},", t);
      std::cout << std::format("{:<12} {:<10} {:>10.1f} ± {:.1f} µs  {:016x}\n", c.variant, tuning,
                               m.median_us, m.spread_us, fingerprint(m.output));
    }
  }
}

}  // namespace kirari::gpu::vk::test
