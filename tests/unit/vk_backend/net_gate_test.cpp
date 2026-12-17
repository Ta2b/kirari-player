// La porte de bout en bout de l'autotuner (V9, tune/gate.h) : le réseau aux choix de l'autotuner rejoué
// contre son jumeau en float. Des variantes justes passent la porte ; une perte de plus de kGateLossDb sous
// les noyaux de référence ne passe pas, sauf au-dessus de kGateInvisibleDb, où elle ne se voit pas.
#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>
#include <stop_token>
#include <string>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/backend/tune/gate.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;

namespace {

kirari::lower::Graph build(bool half) {
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(span_like(half).bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

}  // namespace

TEST_CASE("Porte de bout en bout : les noyaux de référence n'ont aucun écart, des variantes justes passent",
          "[vk_backend][net][gate]") {
  NetRig rig = make_net_rig();
  const bool half = rig.target.f16_storage;
  const kirari::lower::Graph graph = build(half);
  const auto reference = require_value(vk::net::reference_choices(graph, rig.target));
  REQUIRE(reference.size() == graph.nodes.size());
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto options = require_value(vk::net::candidates(graph, k, rig.target));
    CHECK(std::ranges::find(options, reference[k]) != options.end());
  }
  CHECK(require_value(vk::net::network_drift(*rig.context, *rig.memory, *rig.pipelines, graph, reference,
                                             reference, rig.target)) == 0.0);
  // La dernière candidate de chaque couche à sommes float (Winograd, autre tuile…) : juste, donc dans la
  // porte, et gardée telle quelle. Les variantes à précision réduite ne passent plus que sous 0,5 dB de perte
  // (B45-01) : elles ont leur propre cas plus bas.
  std::vector<vk::net::KernelChoice> other;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto options = require_value(vk::net::candidates(graph, k, rig.target));
    const auto exact =
        std::ranges::find_if(options.rbegin(), options.rend(),
                             [](const vk::net::KernelChoice& c) { return !vk::net::low_precision(c); });
    other.push_back(exact != options.rend() ? *exact : options.back());
  }
  const double drift = require_value(
      vk::net::network_drift(*rig.context, *rig.memory, *rig.pipelines, graph, other, reference, rig.target));
  INFO("écart " << drift);
  CHECK(drift < vk::net::kNetworkDrift);
  const auto gated = require_value(
      vk::net::gate_network(*rig.context, *rig.memory, *rig.pipelines, graph, other, rig.target));
  CHECK(gated.fallback.empty());
  CHECK(gated.verdict == vk::net::GateVerdict::Keep);
  CHECK(gated.choices == other);
}

TEST_CASE("Porte de bout en bout : le verdict suit la perte sous les noyaux de référence",
          "[vk_backend][net][gate]") {
  using vk::net::gate_verdict;
  using vk::net::GateVerdict;
  // SPAN b5f48 sur lavapipe (docs/engines.md) : 81,6 dB aux noyaux de référence, 74,3 dB en sommes float16.
  CHECK(gate_verdict(81.6, 81.6, std::nullopt) == GateVerdict::Keep);
  CHECK(gate_verdict(81.6, 81.2, std::nullopt) == GateVerdict::Keep);
  // Au-dessus de kGateInvisibleDb, la perte ne se voit pas : SPAN b5f48 en sommes float16 (74,3 dB ici, 70 dB
  // sur une image réelle) garde ses choix, et sa vitesse sur une GeForce Ada (comme la 0.10.3).
  CHECK(gate_verdict(81.6, 74.3, std::nullopt) == GateVerdict::Keep);
  CHECK(gate_verdict(75.2, 70.3, 75.0) == GateVerdict::Keep);
  CHECK(gate_verdict(81.6, 78.7, std::nullopt) == GateVerdict::Keep);
  // Sous ce seuil, la qualité d'abord (B45-01) : plus de 0,5 dB sous le plancher ne passe pas ; la précision
  // pleine reprend la place si elle tient, sinon les noyaux de référence.
  CHECK(vk::net::kGateLossDb <= 0.5);
  CHECK(vk::net::kGateInvisibleDb >= 60.0);
  CHECK(gate_verdict(58.0, 57.9, std::nullopt) == GateVerdict::Keep);
  CHECK(gate_verdict(58.0, 55.0, std::nullopt) == GateVerdict::Reference);
  CHECK(gate_verdict(58.0, 55.0, 57.8) == GateVerdict::FullPrecision);
  CHECK(gate_verdict(81.6, 50.0, 70.0) == GateVerdict::FullPrecision);
  CHECK(gate_verdict(81.6, 50.0, 52.0) == GateVerdict::Reference);
  // « Vitesse avant précision » décochée : la seule règle des 0,5 dB, comme avant le seuil invisible.
  CHECK(gate_verdict(81.6, 74.3, std::nullopt, true) == GateVerdict::Reference);
  CHECK(gate_verdict(81.6, 74.3, 81.4, true) == GateVerdict::FullPrecision);
  CHECK(gate_verdict(81.6, 81.2, std::nullopt, true) == GateVerdict::Keep);
  // RIFE 4.25 : 77,9 contre 77,8 dB, gardé.
  CHECK(gate_verdict(77.9, 77.8, 77.9) == GateVerdict::Keep);
  // Une valeur non finie dans la sortie : jamais gardée.
  const double broken = -std::numeric_limits<double>::infinity();
  CHECK(gate_verdict(81.6, broken, 81.6) == GateVerdict::FullPrecision);
  CHECK(gate_verdict(81.6, broken, broken) == GateVerdict::Reference);
}

TEST_CASE("Porte de bout en bout : le jumeau en float et la fidélité des noyaux de référence",
          "[vk_backend][net][gate]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const kirari::lower::Graph graph = build(true);
  const kirari::lower::Graph twin = vk::net::float_twin(graph);
  REQUIRE(twin.tensors.size() == graph.tensors.size());
  for (const kirari::lower::Tensor& t : twin.tensors) {
    CHECK(t.type != kirari::lower::DataType::F16);
    CHECK(t.value.type != kirari::lower::DataType::F16);
  }
  const auto reference = require_value(vk::net::reference_choices(graph, rig.target));
  std::vector<vk::net::KernelChoice> low = reference;
  bool any_low = false;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto options = require_value(vk::net::candidates(graph, k, rig.target));
    const auto found = std::ranges::find_if(options, vk::net::low_precision);
    if (found == options.end()) continue;
    low[k] = *found;
    any_low = true;
  }
  const std::vector<std::vector<vk::net::KernelChoice>> sets{reference, low};
  const auto fidelity = require_value(
      vk::net::network_fidelity(*rig.context, *rig.memory, *rig.pipelines, graph, sets, rig.target));
  REQUIRE(fidelity.db.size() == 2);
  INFO("référence " << fidelity.db[0] << " dB, précision réduite " << fidelity.db[1] << " dB");
  // Rangement en float16, sommes en float : loin au-dessus de ce qui se voit, mais pas exact.
  CHECK(fidelity.db[0] > 55.0);
  CHECK(fidelity.db[0] < 200.0);
  CHECK(fidelity.db[1] > 40.0);
  // Les choix sans précision réduite reviennent aux noyaux de référence ou aux sommes en float.
  const auto wider = vk::net::full_precision(low, reference);
  CHECK(std::ranges::none_of(wider, vk::net::low_precision));
  if (!any_low) CHECK(wider == reference);
  // La porte entière : ce qu'elle garde ne perd pas plus que la marge sous le plancher.
  const auto gated =
      require_value(vk::net::gate_network(*rig.context, *rig.memory, *rig.pipelines, graph, low, rig.target));
  // Le verdict suit ce que les choix sont devenus : la construction garde le meilleur de deux (backend.cpp).
  CHECK(gated.fallback.empty() == (gated.verdict == vk::net::GateVerdict::Keep));
  if (any_low) {
    CHECK(gated.against_float);
    const std::vector<std::vector<vk::net::KernelChoice>> kept{gated.choices};
    const auto after = require_value(
        vk::net::network_fidelity(*rig.context, *rig.memory, *rig.pipelines, graph, kept, rig.target));
    CHECK((after.db[0] >= fidelity.db[0] - vk::net::kGateLossDb || after.db[0] >= vk::net::kGateInvisibleDb));
  }
}

// Une entrée écrite en Nhwc16 par l'appelant (les têtes des blocs 1 et 2 de DistilDRBA) : le réseau en
// float16 et son jumeau en float lisent le même dessin, rangé pixel par pixel. Avant, le motif de repli, dont
// la période dépend du type, leur donnait deux entrées différentes au-delà de 16 381 éléments : la porte
// jugeait les noyaux de référence à 27 dB.
TEST_CASE("Porte de bout en bout : une entrée en Nhwc16 se juge sur le même dessin",
          "[vk_backend][net][gate]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  kirari::lower::test::ModelBuilder m;
  m.input("x", {1, 72, 16, 20}, kirari::lower::onnx::kFloat16);  // 23 040 éléments, cp 80 : bourrage
  add_weight(m, "w", {16, 72, 3, 3}, true, 97, 0.05F);
  m.node("Conv", {"x", "w"}, {"y"}, {kirari::lower::test::attr_ints("pads", {1, 1, 1, 1})});
  m.output("y", kirari::lower::onnx::kFloat16);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(
      graph, {.input_nhwc = true, .input_nhwc_min_channels = 64, .input_nhwc_external = true}));
  REQUIRE(graph.tensors[graph.inputs[0]].layout == kirari::lower::Layout::Nhwc16);
  const auto reference = require_value(vk::net::reference_choices(graph, rig.target));
  const std::vector<std::vector<vk::net::KernelChoice>> sets{reference};
  const auto fidelity = require_value(
      vk::net::network_fidelity(*rig.context, *rig.memory, *rig.pipelines, graph, sets, rig.target));
  INFO("référence " << fidelity.db[0] << " dB");
  CHECK(fidelity.db[0] > 55.0);
}

TEST_CASE("Porte de bout en bout : une précision réduite gardée s'annonce avec sa perte et son gain",
          "[vk_backend][net][gate]") {
  using vk::net::KernelChoice;
  using vk::net::ReducedChoice;
  const std::vector<KernelChoice> choices{{.variant = "direct"}, {.variant = "coopmat_acc16"}};
  vk::net::Gated gated{.choices = choices, .against_float = true, .db = 80.9, .floor_db = 81.6};
  // Aucune couche à précision réduite : rien à dire.
  CHECK(vk::net::reduced_precision_notice("m", std::vector<KernelChoice>{{.variant = "direct"}}, gated, {})
            .empty());
  // Gain mesuré : 100 µs en précision réduite contre 150 µs en sommes float, soit +50 %.
  const std::vector<ReducedChoice> measured{
      {.node = 1, .variant = "coopmat_acc16", .chosen_us = 100.0, .full_precision_us = 150.0}};
  const std::string notice = vk::net::reduced_precision_notice("span", choices, gated, measured);
  CHECK(notice.contains("précision réduite"));
  CHECK(notice.contains("+50 %"));
  CHECK(notice.contains("-0.70 dB"));
  // Choix repris du cache : le gain n'est pas mesuré, et l'avis le dit.
  const std::vector<ReducedChoice> cached{{.node = 1, .variant = "coopmat_acc16"}};
  CHECK(vk::net::reduced_precision_notice("span", choices, gated, cached).contains("non mesuré"));
  // Un relevé d'une autre variante au même nœud (reprise par la porte) ne chiffre rien.
  const std::vector<ReducedChoice> stale{
      {.node = 1, .variant = "direct_f16p", .chosen_us = 10.0, .full_precision_us = 100.0}};
  CHECK(vk::net::reduced_precision_notice("span", choices, gated, stale).contains("non mesuré"));
  // Porte jugée sans le jumeau en float : la perte n'est pas chiffrée, elle est dite non mesurée.
  gated.against_float = false;
  CHECK(vk::net::reduced_precision_notice("span", choices, gated, measured).contains("perte non mesurée"));
}

TEST_CASE("Porte de bout en bout : l'avis chiffré pour l'écran suit le journal", "[vk_backend][net][gate]") {
  using vk::net::KernelChoice;
  using vk::net::ReducedChoice;
  const std::vector<KernelChoice> choices{{.variant = "direct"}, {.variant = "coopmat_acc16"}};
  vk::net::Gated gated{.choices = choices, .against_float = true, .db = 80.9, .floor_db = 81.6};
  CHECK(vk::net::precision_notice(std::vector<KernelChoice>{{.variant = "direct"}}, gated, {}).layers == 0);
  const std::vector<ReducedChoice> measured{
      {.node = 1, .variant = "coopmat_acc16", .chosen_us = 100.0, .full_precision_us = 150.0}};
  const PrecisionNotice notice = vk::net::precision_notice(choices, gated, measured);
  CHECK(notice.layers == 1);
  CHECK(notice.loss_measured);
  CHECK(notice.loss_db == Catch::Approx(80.9F));
  CHECK(notice.gain_measured);
  CHECK(notice.gain_percent == Catch::Approx(50.0F));
  // Choix repris du cache, et porte jugée sans le jumeau en float : ni gain ni perte chiffrés, et l'écran le
  // dit.
  gated.against_float = false;
  const PrecisionNotice unmeasured = vk::net::precision_notice(
      choices, gated, std::vector<ReducedChoice>{{.node = 1, .variant = "coopmat_acc16"}});
  CHECK(unmeasured.layers == 1);
  CHECK_FALSE(unmeasured.loss_measured);
  CHECK_FALSE(unmeasured.gain_measured);
}

// C45-04 (b) : des noyaux de référence exacts (200 dB) ne rejettent pas une variante juste mais pas
// identique.
TEST_CASE("Porte de bout en bout : un plancher exact ne rejette pas une variante à l'arrondi près",
          "[vk_backend][net][gate]") {
  using vk::net::gate_verdict;
  using vk::net::GateVerdict;
  CHECK(gate_verdict(vk::net::kGateExactDb, 100.0, std::nullopt) == GateVerdict::Keep);
  CHECK(gate_verdict(vk::net::kGateExactDb, 140.0, std::nullopt) == GateVerdict::Keep);
  // Une vraie perte reste rejetée sous un plancher exact (graphe en float32), même au-dessus de
  // kGateInvisibleDb : la précision y est voulue.
  CHECK(gate_verdict(vk::net::kGateExactDb, 70.0, std::nullopt) == GateVerdict::Reference);
  CHECK(gate_verdict(vk::net::kGateExactDb, 70.0, 100.0) == GateVerdict::FullPrecision);
  // Un plancher mesuré (float16) garde sa règle : le plafond ne l'atteint pas.
  CHECK(vk::net::kGateExactFloorDb > 82.0);
  CHECK(gate_verdict(81.6, 81.2, std::nullopt) == GateVerdict::Keep);
  CHECK(gate_verdict(58.0, 56.5, std::nullopt) == GateVerdict::Reference);
}

namespace {

// Un Conv 3×3 en float dont les poids débordent le float32 : sa sortie est infinie, jumeau et référence
// compris.
kirari::lower::Graph overflowing_graph() {
  using namespace kirari::lower::test;
  ModelBuilder m;
  m.input("x", {1, 4, 8, 8})
      .weight("w", {4, 4, 3, 3}, std::vector<float>(4 * 4 * 3 * 3, 3.0e38F))
      .node("Conv", {"x", "w"}, {"y"}, {attr_ints("pads", {1, 1, 1, 1})})
      .output("y");
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

}  // namespace

// C45-04 (a) : un réseau dont le calcul de référence n'est pas fini est refusé, pas gardé faute de juge.
TEST_CASE("Porte de bout en bout : un calcul de référence non fini refuse la construction",
          "[vk_backend][net][gate]") {
  NetRig rig = make_net_rig();
  const kirari::lower::Graph graph = overflowing_graph();
  std::vector<vk::net::KernelChoice> other;
  bool differs = false;
  const auto reference = require_value(vk::net::reference_choices(graph, rig.target));
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto options = require_value(vk::net::candidates(graph, k, rig.target));
    const auto exact =
        std::ranges::find_if(options.rbegin(), options.rend(),
                             [](const vk::net::KernelChoice& c) { return !vk::net::low_precision(c); });
    other.push_back(exact != options.rend() ? *exact : options.back());
    differs = differs || other.back() != reference[k];
  }
  if (!differs) SKIP("une seule variante pour ce nœud : la porte rend les choix sans juger");
  const auto gated =
      vk::net::gate_network(*rig.context, *rig.memory, *rig.pipelines, graph, other, rig.target);
  REQUIRE_FALSE(gated.has_value());
  CHECK(gated.error().code == kirari::RefusalCode::GraphInvalid);
}

// C45-02 : un arrêt demandé traverse la porte, et la progression avance avec les rejeux.
TEST_CASE("Porte de bout en bout : l'arrêt est lu entre deux rejeux, la progression avance",
          "[vk_backend][net][gate]") {
  NetRig rig = make_net_rig();
  const bool half = rig.target.f16_storage;
  const kirari::lower::Graph graph = build(half);
  std::vector<vk::net::KernelChoice> other;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto options = require_value(vk::net::candidates(graph, k, rig.target));
    const auto exact =
        std::ranges::find_if(options.rbegin(), options.rend(),
                             [](const vk::net::KernelChoice& c) { return !vk::net::low_precision(c); });
    other.push_back(exact != options.rend() ? *exact : options.back());
  }
  const auto reference = require_value(vk::net::reference_choices(graph, rig.target));
  if (other == reference) SKIP("aucune variante autre que la référence");

  std::vector<float> fractions;
  const vk::net::GateWatch watching{
      .report = [&](float fraction, const std::string&) { fractions.push_back(fraction); },
      .from = 0.5F,
      .to = 1.0F};
  require_value(
      vk::net::gate_network(*rig.context, *rig.memory, *rig.pipelines, graph, other, rig.target, watching));
  REQUIRE_FALSE(fractions.empty());
  CHECK(std::ranges::is_sorted(fractions));
  CHECK(fractions.front() > 0.5F);
  CHECK(fractions.back() <= 1.0F);

  std::stop_source source;
  source.request_stop();
  const vk::net::GateWatch stopped{.stop = source.get_token()};
  const auto cancelled =
      vk::net::gate_network(*rig.context, *rig.memory, *rig.pipelines, graph, other, rig.target, stopped);
  REQUIRE_FALSE(cancelled.has_value());
  CHECK(cancelled.error().code == kirari::RefusalCode::Cancelled);
}
