// The autotuner's end-to-end gate (tune/gate.h): the network with the autotuner's choices replayed against
// its float twin. Correct variants pass the gate; a loss of more than kGateLossDb below the reference kernels
// does not pass, except above kGateInvisibleDb, where it cannot be seen. What does not pass is taken back a
// little at a time, the layers won by untried kernels first.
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
#include "lower/graph.h"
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

TEST_CASE("End-to-end gate: the reference kernels have no gap, correct variants pass",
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
  INFO("gap " << drift);
  CHECK(drift < vk::net::kNetworkDrift);
  const auto gated = require_value(
      vk::net::gate_network(*rig.context, *rig.memory, *rig.pipelines, graph, other, rig.target));
  CHECK(gated.fallback.empty());
  CHECK(gated.verdict == vk::net::GateVerdict::Keep);
  CHECK(gated.choices == other);
}

TEST_CASE("End-to-end gate: the verdict follows the loss under the reference kernels",
          "[vk_backend][net][gate][no_device]") {
  using vk::net::passes_gate;
  // SPAN b5f48 on lavapipe (docs/engines.md): 81.6 dB with reference kernels, 74.3 dB in float16 sums.
  CHECK(passes_gate(81.6, 81.6));
  CHECK(passes_gate(81.6, 81.2));
  // Above kGateInvisibleDb, the loss cannot be seen: SPAN b5f48 in float16 sums (74.3 dB here, 70 dB on a
  // real image) keeps its choices, and its speed on an Ada GeForce (like 0.10.3).
  CHECK(passes_gate(81.6, 74.3));
  CHECK(passes_gate(75.2, 70.3));
  CHECK(passes_gate(81.6, 78.7));
  // Under this threshold, quality first: more than 0.5 dB below the floor does not pass.
  CHECK(vk::net::kGateLossDb <= 0.5);
  CHECK(vk::net::kGateInvisibleDb >= 60.0);
  CHECK(passes_gate(70.0, 69.6));
  CHECK_FALSE(passes_gate(70.0, 58.5));
  CHECK_FALSE(passes_gate(81.6, 52.0));
  // An upscaler feeds no other network: SPAN Sharp1 Performance in waves, 70 to 80 dB on drawings.
  CHECK(vk::net::kGateUpscalerDb >= 55.0);
  CHECK_FALSE(passes_gate(69.6, 55.4));
  CHECK(passes_gate(69.6, 55.4, false, vk::net::kGateUpscalerDb));
  CHECK_FALSE(passes_gate(69.6, 54.5, false, vk::net::kGateUpscalerDb));
  CHECK_FALSE(passes_gate(81.6, 55.4, true, vk::net::kGateUpscalerDb));
  // "Speed over precision" unchecked: the 0.5 dB rule, and a threshold far above the other one. RIFE 4.22
  // lite, block 1: 92.7 against 93.7 dB; TemporalFix's encoder with float16 products: 78.9 against 86.1.
  CHECK_FALSE(passes_gate(81.6, 74.3, true));
  CHECK(passes_gate(81.6, 81.4, true));
  CHECK(passes_gate(78.0, 77.6, true));
  CHECK(passes_gate(93.7, 92.7, true));
  CHECK_FALSE(passes_gate(86.1, 78.9, true));
  // Under the threshold, what the choices add counts, not what the reference kernels lose already: GMFSS's
  // IFNet on a T4, 56.4 against 57.5 dB.
  CHECK(vk::net::added_error_db(57.5, 56.4) > 62.8);
  CHECK(vk::net::added_error_db(57.5, 57.6) == vk::net::kGateExactDb);
  CHECK(passes_gate(57.5, 56.4));
  // The strict threshold is for a network whose reference kernels lose less than it asks.
  CHECK(passes_gate(57.5, 56.4, true));
  CHECK_FALSE(passes_gate(61.0, 60.0, true));
  // Choices may add up to four times what the reference kernels lose: the same IFNet on an L4, for films of
  // 720 and 540 lines, with its float sums. Its float16 sums leave 42.7 dB.
  CHECK(passes_gate(56.7, 52.9));
  CHECK(passes_gate(58.7, 54.0, true));
  CHECK_FALSE(passes_gate(57.5, 49.0));
  CHECK_FALSE(passes_gate(57.5, 42.7, true));
  // RIFE 4.25: 77.9 against 77.8 dB, kept.
  CHECK(passes_gate(77.9, 77.8));
  // A non-finite value in the output: never kept.
  CHECK_FALSE(passes_gate(81.6, -std::numeric_limits<double>::infinity()));
}

TEST_CASE("End-to-end gate: the layers of untried kernels are given back a quarter at a time",
          "[vk_backend][net][gate][no_device]") {
  using vk::net::GateSet;
  using vk::net::GateVerdict;
  using vk::net::KernelChoice;
  const KernelChoice direct{.variant = "direct"};
  const KernelChoice low{.variant = "tiled_f16p"};
  const KernelChoice untried{.variant = "lane_wino_f16p", .tuning = {2, 32, 16, 1}};
  // A network of eight layers, the second and the last of which no untried kernel takes.
  const std::vector<KernelChoice> reference(8, direct);
  std::vector<KernelChoice> known(8, low);
  known[1] = direct;
  std::vector<KernelChoice> tuned(8, untried);
  tuned[1] = known[1];
  tuned[7] = known[7];
  const auto given_back = [&](std::size_t layers) {
    std::vector<KernelChoice> choices = tuned;
    std::copy_n(known.begin(), layers, choices.begin());
    return choices;
  };
  const std::vector<GateSet> order = vk::net::gate_order(tuned, known, reference);
  REQUIRE(order.size() == 6U);
  CHECK(order[0].choices == tuned);
  CHECK(order[0].verdict == GateVerdict::Keep);
  // Six layers to give back: two, three, five, six of them, that is up to the third, the fourth…
  for (const auto& [set, upto] :
       {std::pair{1U, 3U}, std::pair{2U, 4U}, std::pair{3U, 6U}, std::pair{4U, 7U}}) {
    INFO("set " << set);
    CHECK(order[set].choices == given_back(upto));
    CHECK(order[set].verdict == GateVerdict::GivenBack);
  }
  CHECK(order[4].choices == known);
  CHECK(order[5].choices == reference);
  CHECK(order[5].verdict == GateVerdict::FullPrecision);
  // The first set that passes is kept, with its own figure; the reference kernels if none does.
  const vk::net::Gated half = vk::net::settle_gate(order, reference, std::vector{75.0, 53.7, 56.0, 62.1});
  CHECK(half.verdict == GateVerdict::GivenBack);
  CHECK(half.choices == order[2].choices);
  CHECK(half.db == Catch::Approx(62.1));
  CHECK(half.fallback.contains("3 layers back"));
  const vk::net::Gated none =
      vk::net::settle_gate(order, reference, std::vector{75.0, 53.7, 56.0, 57.0, 58.0, 59.0, 59.0});
  CHECK(none.verdict == GateVerdict::Reference);
  CHECK(none.choices == reference);
  CHECK(none.db == Catch::Approx(53.7));
  // One layer: a single step. No untried kernel, or none known: the choices, then their float sums.
  std::vector<KernelChoice> one = known;
  one[4] = untried;
  CHECK(vk::net::gate_order(one, known, reference).size() == 3U);
  CHECK(vk::net::gate_order(known, known, reference).size() == 2U);
  CHECK(vk::net::gate_order(known, {}, reference).size() == 2U);
  CHECK(vk::net::gate_order(reference, reference, reference).size() == 1U);
  CHECK(GateVerdict::Keep < GateVerdict::GivenBack);
  CHECK(GateVerdict::GivenBack < GateVerdict::FullPrecision);
  CHECK(GateVerdict::FullPrecision < GateVerdict::Reference);
}

TEST_CASE("End-to-end gate: the matrix Winograd turns to float sums before any layer is given back",
          "[vk_backend][net][gate][no_device]") {
  using vk::net::GateVerdict;
  using vk::net::KernelChoice;
  const KernelChoice halves{.variant = "matrix_wino_acc16", .tuning = {4, 1, 1}};
  const KernelChoice floats{.variant = "matrix_wino", .tuning = {4, 1, 1}};
  const KernelChoice known{.variant = "coopmat"};
  const std::vector<KernelChoice> tuned(4, halves);
  const std::vector<vk::net::GateSet> order =
      vk::net::gate_order(tuned, std::vector(4, known), std::vector(4, KernelChoice{.variant = "direct"}));
  REQUIRE(order.size() == 7U);
  CHECK(order[0].choices == tuned);
  CHECK(order[1].choices == std::vector{floats, floats, halves, halves});
  CHECK(order[1].verdict == GateVerdict::GivenBack);
  CHECK(order[2].choices == std::vector(4, floats));
  CHECK(order[3].choices == std::vector{known, floats, floats, floats});
  CHECK(order[6].choices == std::vector(4, known));
}

// The same with a network: the strict gate takes back what float16 sums lose, up to the known choices, and no
// further.
TEST_CASE("End-to-end gate: refused choices end on the known ones, not on the reference kernels",
          "[vk_backend][net][gate]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const kirari::lower::Graph graph = build(true);
  const auto reference = require_value(vk::net::reference_choices(graph, rig.target));
  std::vector<vk::net::KernelChoice> tuned = reference;
  std::vector<vk::net::KernelChoice> known = reference;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto options = require_value(vk::net::candidates(graph, k, rig.target));
    const auto low = std::ranges::find_if(options, vk::net::low_precision);
    if (low != options.end()) tuned[k] = *low;
    // Another kernel than the reference, that the gate lets through.
    const auto exact = std::ranges::find_if(options, [&](const vk::net::KernelChoice& c) {
      return !vk::net::low_precision(c) && c != reference[k];
    });
    if (exact != options.end()) known[k] = *exact;
  }
  if (tuned == reference) SKIP("no reduced precision on " << rig.context->caps().device_name);
  const std::vector<std::vector<vk::net::KernelChoice>> sets{reference, tuned, known};
  const auto played = require_value(
      vk::net::network_fidelity(*rig.context, *rig.memory, *rig.pipelines, graph, sets, rig.target));
  INFO("reference " << played.db[0] << " dB, tuned " << played.db[1] << " dB, known " << played.db[2]
                    << " dB");
  REQUIRE(vk::net::passes_gate(played.db[0], played.db[2], true));
  const auto gated = require_value(vk::net::gate_network(*rig.context, *rig.memory, *rig.pipelines, graph,
                                                         tuned, rig.target, {}, true, known));
  INFO(gated.fallback);
  CHECK(vk::net::passes_gate(played.db[0], gated.db, true));
  if (vk::net::passes_gate(played.db[0], played.db[1], true)) {
    CHECK(gated.verdict == vk::net::GateVerdict::Keep);
  } else {
    CHECK(gated.verdict == vk::net::GateVerdict::GivenBack);
  }
  for (std::size_t k = 0; k < graph.nodes.size(); ++k)
    CHECK((gated.choices[k] == tuned[k] || gated.choices[k] == known[k]));
}

TEST_CASE("End-to-end gate: the float twin and the fidelity of the reference kernels",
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
  INFO("reference " << fidelity.db[0] << " dB, reduced precision " << fidelity.db[1] << " dB");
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
TEST_CASE("End-to-end gate: an Nhwc16 input is judged on the same drawing", "[vk_backend][net][gate]") {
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
  INFO("reference " << fidelity.db[0] << " dB");
  CHECK(fidelity.db[0] > 55.0);
}

// GMFSS's encoder gives three levels of features, each computed from the output before it. Here the first
// output holds an odd number of halves, that the gate's fill rounds up to whole words.
TEST_CASE("End-to-end gate: a network that reads its own outputs again", "[vk_backend][net][gate]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  kirari::lower::test::ModelBuilder m;
  m.input("x", {1, 3, 17, 19}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w1", {3, 3, 3, 3}, true, 11, 0.2F);
  add_weight(m, "w2", {16, 3, 3, 3}, true, 12, 0.2F);
  m.node("Conv", {"x", "w1"}, {"first"}, {kirari::lower::test::attr_ints("pads", {1, 1, 1, 1})});
  m.node("Conv", {"first", "w2"}, {"second"},
         {kirari::lower::test::attr_ints("pads", {1, 1, 1, 1}),
          kirari::lower::test::attr_ints("strides", {2, 2})});
  m.output("first", kirari::lower::onnx::kFloat16);
  m.output("second", kirari::lower::onnx::kFloat16);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  REQUIRE(graph.outputs.size() == 2);
  REQUIRE(kirari::lower::storage_bytes(graph.tensors[graph.outputs[0]]) % 4 == 2);
  const auto reference = require_value(vk::net::reference_choices(graph, rig.target));
  const std::vector<std::vector<vk::net::KernelChoice>> sets{reference};
  const auto fidelity = require_value(
      vk::net::network_fidelity(*rig.context, *rig.memory, *rig.pipelines, graph, sets, rig.target));
  INFO("reference " << fidelity.db[0] << " dB");
  CHECK(fidelity.db[0] > 55.0);
}

TEST_CASE("End-to-end gate: a kept reduced precision announces itself with its loss and its gain",
          "[vk_backend][net][gate][no_device]") {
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

TEST_CASE("End-to-end gate: the figures shown on screen follow the log",
          "[vk_backend][net][gate][no_device]") {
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
  CHECK(notice.loss_db == Catch::Approx(vk::net::added_error_db(81.6, 80.9)));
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

TEST_CASE("End-to-end gate: the float-sum cN_wino forms are announced",
          "[vk_backend][net][gate][no_device]") {
  using vk::net::KernelChoice;
  using vk::net::ReducedChoice;
  // c96_wino_f32 rounds its transformed weights and its input transform in float16: kept by the strict gate,
  // announced all the same.
  const KernelChoice wino_f32{.variant = "c96_wino_f32"};
  CHECK_FALSE(vk::net::low_precision(wino_f32));
  CHECK(vk::net::announced_precision(wino_f32));
  CHECK(vk::net::announced_precision(KernelChoice{.variant = "coopmat"}) == false);
  const std::vector<KernelChoice> choices{{.variant = "coopmat"}, wino_f32};
  const vk::net::Gated gated{.choices = choices, .against_float = true, .db = 74.0, .floor_db = 74.2};
  const PrecisionNotice notice = vk::net::precision_notice(choices, gated, {});
  CHECK(notice.layers == 1);
  CHECK(notice.loss_measured);
  CHECK_FALSE(notice.gain_measured);
  // The gain of a preset table is said as such, and a timed layer takes precedence over the table.
  const std::vector<ReducedChoice> table{{.node = 1,
                                          .variant = "c96_wino_f32",
                                          .chosen_us = 1.0,
                                          .full_precision_us = 1.25,
                                          .from_table = true}};
  const PrecisionNotice from_table = vk::net::precision_notice(choices, gated, table);
  CHECK(from_table.gain_measured);
  CHECK(from_table.gain_from_table);
  CHECK(from_table.gain_percent == Catch::Approx(25.0F));
  CHECK(vk::net::reduced_precision_notice("m", choices, gated, table).contains("preset table"));
  std::vector<ReducedChoice> both = table;
  both.push_back({.node = 1, .variant = "c96_wino_f32", .chosen_us = 20.0, .full_precision_us = 30.0});
  const PrecisionNotice timed = vk::net::precision_notice(choices, gated, both);
  CHECK_FALSE(timed.gain_from_table);
  CHECK(timed.gain_percent == Catch::Approx(50.0F));
}

// Float sums taken back for the reduced precision layers leave the float-sum cN_wino in place: still a
// rounding to announce, with the loss of what is played, not of what the gate refused.
TEST_CASE("End-to-end gate: what float sums keep is announced with its own loss",
          "[vk_backend][net][gate][no_device]") {
  using vk::net::GateVerdict;
  using vk::net::KernelChoice;
  const std::vector<KernelChoice> tuned{{.variant = "coopmat_acc16"}, {.variant = "c64_wino_f32"}};
  const std::vector<KernelChoice> reference{{.variant = "direct"}, {.variant = "direct"}};
  const std::vector<vk::net::GateSet> order = vk::net::gate_order(tuned, {}, reference);
  REQUIRE(order.size() == 2U);
  const vk::net::Gated wider = vk::net::settle_gate(order, reference, std::vector<double>{58.0, 50.0, 57.9});
  REQUIRE(wider.verdict == GateVerdict::FullPrecision);
  CHECK(wider.choices == std::vector<KernelChoice>{{.variant = "coopmat"}, {.variant = "c64_wino_f32"}});
  const PrecisionNotice notice = vk::net::precision_notice(wider.choices, wider, {});
  CHECK(notice.layers == 1);
  CHECK(notice.loss_measured);
  CHECK(notice.loss_db == Catch::Approx(vk::net::added_error_db(58.0, 57.9)));
  // Kept: the loss of the autotuner's choices. Reference kernels: nothing to say.
  const vk::net::Gated kept = vk::net::settle_gate(order, reference, std::vector<double>{58.0, 57.8});
  CHECK(kept.verdict == GateVerdict::Keep);
  CHECK(vk::net::precision_notice(kept.choices, kept, {}).layers == 2);
  CHECK(vk::net::precision_notice(kept.choices, kept, {}).loss_db ==
        Catch::Approx(vk::net::added_error_db(58.0, 57.8)));
  const vk::net::Gated refused =
      vk::net::settle_gate(order, reference, std::vector<double>{58.0, 50.0, 50.0});
  CHECK(refused.verdict == GateVerdict::Reference);
  CHECK(refused.choices == reference);
  CHECK(vk::net::precision_notice(refused.choices, refused, {}).layers == 0);
}

TEST_CASE("End-to-end gate: a fused engine announces what its pieces announce",
          "[vk_backend][net][gate][no_device]") {
  using vk::net::merge_notices;
  const PrecisionNotice none{};
  const PrecisionNotice a{
      .layers = 2, .loss_measured = true, .loss_db = 70.0F, .gain_measured = true, .gain_percent = 30.0F};
  const PrecisionNotice b{.layers = 3,
                          .loss_measured = true,
                          .loss_db = 64.0F,
                          .gain_measured = true,
                          .gain_percent = 12.0F,
                          .gain_from_table = true};
  CHECK(merge_notices(none, none) == none);
  CHECK(merge_notices(none, a) == a);
  CHECK(merge_notices(a, none) == a);
  const PrecisionNotice ab = merge_notices(a, b);
  CHECK(ab.layers == 5);
  CHECK(ab.loss_measured);
  CHECK(ab.loss_db == Catch::Approx(64.0F));  // the worst piece
  CHECK(ab.gain_measured);
  CHECK(ab.gain_percent == Catch::Approx(12.0F));  // the smallest gain: the whole gains at least that much
  CHECK(ab.gain_from_table);
  // A piece whose loss or gain is not measured makes the whole's unmeasured.
  const PrecisionNotice blind{.layers = 1};
  const PrecisionNotice a_blind = merge_notices(a, blind);
  CHECK(a_blind.layers == 3);
  CHECK_FALSE(a_blind.loss_measured);
  CHECK_FALSE(a_blind.gain_measured);
  // Half storage alone weighs on neither the loss nor the gain, and is kept.
  const PrecisionNotice half{.half_storage = true};
  const PrecisionNotice a_half = merge_notices(half, a);
  CHECK(a_half.half_storage);
  CHECK(a_half.layers == 2);
  CHECK(a_half.loss_measured);
  CHECK(a_half.gain_percent == Catch::Approx(30.0F));
}

// Exact reference kernels (200 dB) do not reject a variant that is correct but not identical.
TEST_CASE("End-to-end gate: an exact floor does not reject a variant within rounding",
          "[vk_backend][net][gate][no_device]") {
  using vk::net::passes_gate;
  CHECK(passes_gate(vk::net::kGateExactDb, 100.0));
  CHECK(passes_gate(vk::net::kGateExactDb, 140.0));
  // A real loss stays rejected under an exact floor (float32 graph), even above kGateInvisibleDb: precision
  // is wanted there.
  CHECK_FALSE(passes_gate(vk::net::kGateExactDb, 70.0));
  CHECK_FALSE(passes_gate(vk::net::kGateExactDb, 85.0, true));
  // A measured floor (float16) keeps its rule: the ceiling does not reach it.
  CHECK(vk::net::kGateExactFloorDb > 82.0);
  CHECK(passes_gate(81.6, 81.2));
  // Over a floor of 70 dB, choices at 59.7 add an error of 60.1 dB, which cannot be seen; at 59.0, of 59.4.
  CHECK(passes_gate(70.0, 59.7));
  CHECK_FALSE(passes_gate(70.0, 59.0));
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
TEST_CASE("End-to-end gate: a non-finite reference computation refuses the build",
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
  if (!differs) SKIP("a single variant for this node: the gate returns the choices without judging");
  const auto gated =
      vk::net::gate_network(*rig.context, *rig.memory, *rig.pipelines, graph, other, rig.target);
  REQUIRE_FALSE(gated.has_value());
  CHECK(gated.error().code == kirari::RefusalCode::GraphInvalid);
}

// A requested stop goes through the gate, and the progress advances with the replays.
TEST_CASE("End-to-end gate: the stop is read between two replays, the progress moves",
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
  if (other == reference) SKIP("no variant other than the reference");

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
