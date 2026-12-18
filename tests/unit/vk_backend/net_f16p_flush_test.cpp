// The flush of the float16 sums of the direct kernel in packed fp16 (trial KIRARI_AB_VK_F16P_FLUSH,
// Target::f16p_flush, FLUSH of net_conv.glsl): constant set on trial only and for this variant alone; with at
// most eight input channels, a single flush whatever FLUSH, hence the earlier output to the bit; beyond that,
// each setting of the variant against the interpreter, at the float16 tolerance (the autotuner's gate and the
// end-to-end gate judge on the card).
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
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

constexpr std::string_view kPacked = "direct_f16p";

kirari::lower::Graph build(const ModelBuilder& model) {
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(model.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

// 3 × 3 Conv from cin → mid + Relu, 3 × 3 Conv from mid → mid + residual, 1 × 1 Conv from mid → 8: the second
// and the third read Nhwc16 (VEC path), the first Nchw (scalar path).
ModelBuilder chain_model(std::int64_t cin, std::int64_t mid) {
  ModelBuilder m;
  m.input("x", {1, cin, 9, 21}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w1", {mid, cin, 3, 3}, true, 81);
  add_weight(m, "b1", {mid}, true, 82);
  add_weight(m, "w2", {mid, mid, 3, 3}, true, 83, 0.1F);
  add_weight(m, "b2", {mid}, true, 84);
  add_weight(m, "w3", {8, mid, 1, 1}, true, 85);
  add_weight(m, "b3", {8}, true, 86);
  const auto same = attr_ints("pads", {1, 1, 1, 1});
  m.node("Conv", {"x", "w1", "b1"}, {"c1"}, {same}).node("Relu", {"c1"}, {"r1"});
  m.node("Conv", {"r1", "w2", "b2"}, {"c2"}, {same}).node("Add", {"c2", "r1"}, {"s2"});
  m.node("Conv", {"s2", "w3", "b3"}, {"y"}).output("y", kirari::lower::onnx::kFloat16);
  return m;
}

vk::net::Target packed_target(std::uint32_t flush) {
  return {.f16_storage = true,
          .f16_math = true,
          .f16p_flush = flush,
          .subgroup_size = 64,
          .subgroup_min = 32,
          .subgroup_max = 64,
          .max_shared_memory = 65536,
          .max_workgroup_invocations = 1024};
}

std::string describe_choice(std::size_t node, const vk::net::KernelChoice& c) {
  std::string out = "nœud " + std::to_string(node) + " : " + c.variant;
  for (const std::uint32_t t : c.tuning) out += " " + std::to_string(t);
  return out;
}

}  // namespace

// FLUSH as constant 38, after SPLIT, for direct_f16p only; the sum of the K slices and the other variants
// keep their constants; without the trial, nothing changes.
TEST_CASE("Réseau : vidage du fp16 empaqueté abaissé seulement sur essai", "[vk_backend][conv][f16p_flush]") {
  const kirari::lower::Graph graph = build(chain_model(16, 64));
  for (std::size_t node = 0; node < graph.nodes.size(); ++node) {
    if (graph.nodes[node].op != kirari::lower::OpKind::Conv) continue;
    for (const vk::net::KernelChoice& option :
         require_value(vk::net::candidates(graph, node, packed_target(0)))) {
      INFO(describe_choice(node, option));
      std::vector<vk::net::KernelChoice> choices =
          require_value(vk::net::default_choices(graph, packed_target(0)));
      choices[node] = option;
      const vk::net::Program a = require_value(vk::net::lower(graph, choices, packed_target(0)));
      const vk::net::Program b = require_value(vk::net::lower(graph, choices, packed_target(32)));
      REQUIRE(a.dispatches.size() == b.dispatches.size());
      for (std::size_t d = 0; d < a.dispatches.size(); ++d) {
        const vk::net::Dispatch& da = a.dispatches[d];
        const vk::net::Dispatch& db = b.dispatches[d];
        if (da.shader != "net_conv_f16p") {
          CHECK(da == db);
          continue;
        }
        REQUIRE(da.constants.size() == 38U);
        REQUIRE(db.constants.size() == 39U);
        CHECK(db.constants[38] == 32U);
        CHECK(std::equal(da.constants.begin(), da.constants.end(), db.constants.begin()));
      }
    }
  }
}

// Eight input channels: a single flush, at any FLUSH; the output is the one from before the trial, to the
// bit.
TEST_CASE("Réseau : vidage du fp16 empaqueté, huit canaux identiques au bit près sur l'appareil",
          "[vk_backend][net][conv][f16p_flush]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  if (!rig.target.f16_math) SKIP("pas de fp16 de calcul sur " << rig.context->caps().device_name);
  const kirari::lower::Graph graph = build(chain_model(8, 8));
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F16, {1, 8, 9, 21}, 43)}};
  const vk::net::Target base = rig.target;
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, base));
  for (std::size_t node = 0; node < graph.nodes.size(); ++node) {
    if (graph.nodes[node].op != kirari::lower::OpKind::Conv) continue;
    for (const vk::net::KernelChoice& option : require_value(vk::net::candidates(graph, node, base))) {
      if (option.variant != kPacked) continue;
      choices[node] = option;
      break;
    }
    REQUIRE(choices[node].variant == kPacked);
  }
  rig.target = base;
  rig.target.f16p_flush = 0;
  const auto before = run_on_device(rig, graph, inputs, choices);
  for (const std::uint32_t flush : {16U, 32U, 64U}) {
    INFO("FLUSH " << flush);
    rig.target.f16p_flush = flush;
    const auto after = run_on_device(rig, graph, inputs, choices);
    REQUIRE(after.size() == before.size());
    for (std::size_t o = 0; o < after.size(); ++o) CHECK(fingerprint(after[o].f) == fingerprint(before[o].f));
  }
}

// 16 to 64 input channels: each setting of direct_f16p (pixels, subgroup, K split) at each FLUSH against the
// interpreter.
TEST_CASE("Réseau : vidage du fp16 empaqueté contre l'interpréteur sur l'appareil",
          "[vk_backend][net][conv][f16p_flush]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  if (!rig.target.f16_math) SKIP("pas de fp16 de calcul sur " << rig.context->caps().device_name);
  const vk::net::Target base = rig.target;
  for (const auto& [cin, mid] : {std::pair<std::int64_t, std::int64_t>{16, 24}, {16, 64}}) {
    const kirari::lower::Graph graph = build(chain_model(cin, mid));
    const std::vector<kirari::lower::NamedValue> inputs{
        {"x", test_values(kirari::lower::DataType::F16, {1, cin, 9, 21}, 44)}};
    const std::vector<vk::net::KernelChoice> defaults = require_value(vk::net::default_choices(graph, base));
    for (const std::uint32_t flush : {16U, 32U, 64U}) {
      rig.target = base;
      rig.target.f16p_flush = flush;
      for (std::size_t node = 0; node < graph.nodes.size(); ++node) {
        if (graph.nodes[node].op != kirari::lower::OpKind::Conv) continue;
        for (const vk::net::KernelChoice& option : require_value(vk::net::candidates(graph, node, base))) {
          if (option.variant != kPacked) continue;
          std::vector<vk::net::KernelChoice> choices = defaults;
          choices[node] = option;
          INFO("mid " << mid << ", FLUSH " << flush << ", " << describe_choice(node, option));
          // Under ASan and lavapipe, a direct_f16p setting with 64 channels exceeds the default 10 s (a full
          // CI run, VK_TIMEOUT): it is the slowness of the software, not a hang.
          check_graph(rig, graph, inputs, kFp16, choices, std::chrono::minutes(2));
        }
      }
    }
  }
}
