// The Conv by tiles in shared memory (net_conv.glsl, KIRARI_CONV_TILED): offered on a float16 input in Nhwc16
// only, behind the direct kernel; each of its settings (K slices included) gives back the interpreter,
// channels that do not fill a pack, residual, stride 2, 1 × 1 and output channels that are not multiples of
// 16 included. Its variant with paired float16 products (KIRARI_CONV_DOT2, Target::f16_dot2) likewise:
// written in ordinary GLSL wherever fp16 exists, through VK_VALVE_shader_mixed_float_dot_product where the
// driver exposes it (only RADV in Mesa 26.3.1). Without matrices, blocks of 12 quads for 48 and 96 channels.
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

// 1 × 1 from 24 to 40 (graph input in Nchw: no tiles), 3 × 3 from 40 to 40 with residual, 3 × 3 with stride 2
// from 40 to 52, 3 × 3 from 52 to 16 as output.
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

// 1 × 1 from 24 to 40 (input in Nchw), 3 × 3 from 40 to 48, 3 × 3 with stride 2 from 48 to 96, 3 × 3 from 96
// to 16 as output: two outputs that 12 quads cover without waste and 16 do not.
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

// 3 × 3 from 24 to 40 (input in Nchw), then two 1 × 1 on Nhwc16: from 40 to 48 with bias, from 48 to 36 as
// output. The deduced choice takes them with tiles without matrices (tune/deduced.h).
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

// Each tiled setting of each node that has some, compared with the interpreter; the number of nodes and
// settings checked.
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
    CHECK(candidates.front().variant != "tiled");  // behind the direct kernel, its reference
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

// OpCapability DotProductFloat16AccFloat32VALVE (6912) in a module: instruction 17, two words.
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
  CHECK(nodes == 3);  // the three 3 × 3; the 1 × 1 reads the graph's input in Nchw
  CHECK(checked >= 3 * 13);
}

TEST_CASE("Conv par tuiles : les 1 × 1 sur Nhwc16, chaque réglage redonne l'interpréteur",
          "[vk_backend][net][conv][tiled]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const kirari::lower::Graph graph = pointwise_graph();
  const auto [nodes, checked] = check_tiled(rig, graph);
  CHECK(nodes == 2);  // the two 1 × 1; the 3 × 3 reads the graph's input in Nchw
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
  // Only the extension's module requests the VK_VALVE_shader_mixed_float_dot_product capability.
  CHECK(declares_capability(vk::net::spirv::words("net_conv_tiled_dot2_f16"), 6912));
  CHECK_FALSE(declares_capability(vk::net::spirv::words("net_conv_tiled_dot2g_f16"), 6912));
  CHECK_FALSE(declares_capability(vk::net::spirv::words("net_conv_tiled_f16"), 6912));
}

// The paired layout (x, weights in float16, padding) wherever fp16 exists: the ordinary GLSL module only
// differs from the extension's by the instruction.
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
  CHECK(nodes.size() == 2);  // 48 and 96 channels; neither the 1 × 1 (input in Nchw), nor the output of 16
  CHECK(vk::net::candidate_set(target).ends_with("q12"));
  // With matrices, the list does not change: the tables recorded under "c13" stay theirs.
  target.matrix_units = true;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k)
    CHECK(std::ranges::none_of(require_value(vk::net::candidates(graph, k, target)), quads12));
  CHECK_FALSE(vk::net::candidate_set(target).ends_with("q12"));
  target.matrix_units = false;  // 8 × 16 × 16 tiles: matrices too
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
    CHECK(checked >= 2 * 2);  // two settings of 12 quads on each of the two Convs, K slices in addition
  }
}
