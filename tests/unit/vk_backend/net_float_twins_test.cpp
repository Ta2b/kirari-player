// The float-sum twins of the packed fp16 settings (net/conv_float_twins.h): absent without
// Target::float_twins, offered with it (the default) on a card that computes in fp16 (RDNA 2: subgroups of 32
// or 64), all with float sums, hence kept by the strict gate; on the system's device, each gives back the
// interpreter.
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

// 3 × 3 Conv from 48 to 16 channels in float16 on a small image (K split offered), then a 3 × 3 from 16 to 16
// in Nhwc16 (Winograd offered).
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

// An RX 6500 under RADV: fp16 compute, no matrices, subgroups of 32 or 64.
vk::net::Target rdna2_target(bool twins) {
  return {.f16_storage = true,
          .f16_math = true,
          .float_twins = twins,
          .subgroup_size = 64,
          .subgroup_min = 32,
          .subgroup_max = 64,
          .max_workgroup_invocations = 1024};
}

// A setting that only packed fp16 offered: several pixels, required subgroup or K split.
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
    // The earlier candidates stay, in their order: the default choice does not change.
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
  CHECK(twins >= 6);  // pixels 2 and 4, subgroup of 32, K splits, Winograd in wave32
}

TEST_CASE("Jumeaux float : chacun redonne l'interpréteur", "[vk_backend][net][conv][twins]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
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
