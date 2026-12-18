// The autotuner's end-to-end gate (tune/gate.h): the network with the autotuner's choices replayed against
// its float twin. Correct variants pass the gate; a loss of more than kGateLossDb below the reference kernels
// does not pass, except above kGateInvisibleDb, where it cannot be seen.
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
  // The last candidate of each layer with float sums (Winograd, another tile…): correct, hence within the
  // gate, and kept as is. The reduced precision variants now only pass under 0.5 dB of loss: they have their
  // own case below.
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
  // SPAN b5f48 on lavapipe (docs/engines.md): 81.6 dB with reference kernels, 74.3 dB in float16 sums.
  CHECK(gate_verdict(81.6, 81.6, std::nullopt) == GateVerdict::Keep);
  CHECK(gate_verdict(81.6, 81.2, std::nullopt) == GateVerdict::Keep);
  // Above kGateInvisibleDb, the loss cannot be seen: SPAN b5f48 in float16 sums (74.3 dB here, 70 dB on a
  // real image) keeps its choices, and its speed on an Ada GeForce (like 0.10.3).
  CHECK(gate_verdict(81.6, 74.3, std::nullopt) == GateVerdict::Keep);
  CHECK(gate_verdict(75.2, 70.3, 75.0) == GateVerdict::Keep);
  CHECK(gate_verdict(81.6, 78.7, std::nullopt) == GateVerdict::Keep);
  // Under this threshold, quality first: more than 0.5 dB below the floor does not pass; full precision takes
  // its place back if it holds, otherwise the reference kernels.
  CHECK(vk::net::kGateLossDb <= 0.5);
  CHECK(vk::net::kGateInvisibleDb >= 60.0);
  CHECK(gate_verdict(58.0, 57.9, std::nullopt) == GateVerdict::Keep);
  CHECK(gate_verdict(58.0, 55.0, std::nullopt) == GateVerdict::Reference);
  CHECK(gate_verdict(58.0, 55.0, 57.8) == GateVerdict::FullPrecision);
  CHECK(gate_verdict(81.6, 50.0, 70.0) == GateVerdict::FullPrecision);
  CHECK(gate_verdict(81.6, 50.0, 52.0) == GateVerdict::Reference);
  // "Speed over precision" unchecked: only the 0.5 dB rule, as before the invisible threshold.
  CHECK(gate_verdict(81.6, 74.3, std::nullopt, true) == GateVerdict::Reference);
  CHECK(gate_verdict(81.6, 74.3, 81.4, true) == GateVerdict::FullPrecision);
  CHECK(gate_verdict(81.6, 81.2, std::nullopt, true) == GateVerdict::Keep);
  // RIFE 4.25: 77.9 against 77.8 dB, kept.
  CHECK(gate_verdict(77.9, 77.8, 77.9) == GateVerdict::Keep);
  // A non-finite value in the output: never kept.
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
  // float16 storage, float sums: far above what can be seen, but not exact.
  CHECK(fidelity.db[0] > 55.0);
  CHECK(fidelity.db[0] < 200.0);
  CHECK(fidelity.db[1] > 40.0);
  // The choices without reduced precision go back to the reference kernels or to float sums.
  const auto wider = vk::net::full_precision(low, reference);
  CHECK(std::ranges::none_of(wider, vk::net::low_precision));
  if (!any_low) CHECK(wider == reference);
  // The whole gate: what it keeps does not lose more than the margin below the floor.
  const auto gated =
      require_value(vk::net::gate_network(*rig.context, *rig.memory, *rig.pipelines, graph, low, rig.target));
  // The verdict follows what the choices became: the build keeps the best of two (backend.cpp).
  CHECK(gated.fallback.empty() == (gated.verdict == vk::net::GateVerdict::Keep));
  if (any_low) {
    CHECK(gated.against_float);
    const std::vector<std::vector<vk::net::KernelChoice>> kept{gated.choices};
    const auto after = require_value(
        vk::net::network_fidelity(*rig.context, *rig.memory, *rig.pipelines, graph, kept, rig.target));
    CHECK((after.db[0] >= fidelity.db[0] - vk::net::kGateLossDb || after.db[0] >= vk::net::kGateInvisibleDb));
  }
}

// An input written in Nhwc16 by the caller (the heads of blocks 1 and 2 of DistilDRBA): the float16 network
// and its float twin read the same drawing, stored pixel by pixel. Before, the fallback pattern, whose period
// depends on the type, gave them two different inputs beyond 16,381 elements: the gate judged the reference
// kernels at 27 dB.
TEST_CASE("Porte de bout en bout : une entrée en Nhwc16 se juge sur le même dessin",
          "[vk_backend][net][gate]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  kirari::lower::test::ModelBuilder m;
  m.input("x", {1, 72, 16, 20}, kirari::lower::onnx::kFloat16);  // 23,040 elements, cp 80: padding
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
  // No reduced precision layer: nothing to say.
  CHECK(vk::net::reduced_precision_notice("m", std::vector<KernelChoice>{{.variant = "direct"}}, gated, {})
            .empty());
  // Measured gain: 100 µs at reduced precision against 150 µs in float sums, that is +50 %.
  const std::vector<ReducedChoice> measured{
      {.node = 1, .variant = "coopmat_acc16", .chosen_us = 100.0, .full_precision_us = 150.0}};
  const std::string notice = vk::net::reduced_precision_notice("span", choices, gated, measured);
  CHECK(notice.contains("reduced precision"));
  CHECK(notice.contains("+50 %"));
  CHECK(notice.contains("-0.70 dB"));
  // Choice taken from the cache: the gain is not measured, and the notice says so.
  const std::vector<ReducedChoice> cached{{.node = 1, .variant = "coopmat_acc16"}};
  CHECK(vk::net::reduced_precision_notice("span", choices, gated, cached).contains("not measured"));
  // A record of another variant at the same node (taken back by the gate) quantifies nothing.
  const std::vector<ReducedChoice> stale{
      {.node = 1, .variant = "direct_f16p", .chosen_us = 10.0, .full_precision_us = 100.0}};
  CHECK(vk::net::reduced_precision_notice("span", choices, gated, stale).contains("not measured"));
  // Gate judged without the float twin: the loss is not quantified, it is reported as not measured.
  gated.against_float = false;
  CHECK(vk::net::reduced_precision_notice("span", choices, gated, measured).contains("loss not measured"));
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
  // Choice taken from the cache, and gate judged without the float twin: neither gain nor loss quantified,
  // and the screen says so.
  gated.against_float = false;
  const PrecisionNotice unmeasured = vk::net::precision_notice(
      choices, gated, std::vector<ReducedChoice>{{.node = 1, .variant = "coopmat_acc16"}});
  CHECK(unmeasured.layers == 1);
  CHECK_FALSE(unmeasured.loss_measured);
  CHECK_FALSE(unmeasured.gain_measured);
}

// Exact reference kernels (200 dB) do not reject a variant that is correct but not identical.
TEST_CASE("Porte de bout en bout : un plancher exact ne rejette pas une variante à l'arrondi près",
          "[vk_backend][net][gate]") {
  using vk::net::gate_verdict;
  using vk::net::GateVerdict;
  CHECK(gate_verdict(vk::net::kGateExactDb, 100.0, std::nullopt) == GateVerdict::Keep);
  CHECK(gate_verdict(vk::net::kGateExactDb, 140.0, std::nullopt) == GateVerdict::Keep);
  // A real loss stays rejected under an exact floor (float32 graph), even above kGateInvisibleDb: precision
  // is wanted there.
  CHECK(gate_verdict(vk::net::kGateExactDb, 70.0, std::nullopt) == GateVerdict::Reference);
  CHECK(gate_verdict(vk::net::kGateExactDb, 70.0, 100.0) == GateVerdict::FullPrecision);
  // A measured floor (float16) keeps its rule: the ceiling does not reach it.
  CHECK(vk::net::kGateExactFloorDb > 82.0);
  CHECK(gate_verdict(81.6, 81.2, std::nullopt) == GateVerdict::Keep);
  CHECK(gate_verdict(58.0, 56.5, std::nullopt) == GateVerdict::Reference);
}

namespace {

// A float 3×3 Conv whose weights overflow float32: its output is infinite, twin and reference included.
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

// A network whose reference computation is not finite is refused, not kept for lack of a judge.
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

// A requested stop goes through the gate, and the progress advances with the replays.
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
