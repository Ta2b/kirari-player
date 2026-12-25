// The per-channel Convs (net_conv.glsl, KIRARI_CONV_DW; net/conv_depthwise.h), the only ones offered for a
// depthwise Conv on float16 in Nhwc16; each of their settings gives back the interpreter, channels that are
// not multiples of 4, residual, stride 2 and graph output in Nchw included.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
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
using kirari::lower::test::attr_int;
using kirari::lower::test::attr_ints;
using kirari::lower::test::ModelBuilder;

namespace {

// 1 × 1 from 8 to 22 (graph input in Nchw), per-channel 3 × 3 with residual, per-channel 3 × 3 with stride 2
// as output.
kirari::lower::Graph depthwise_graph() {
  ModelBuilder m;
  m.input("x", {2, 8, 9, 13}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w1", {22, 8, 1, 1}, true, 91, 0.2F);
  add_weight(m, "b1", {22}, true, 92);
  add_weight(m, "w2", {22, 1, 3, 3}, true, 93, 0.3F);
  add_weight(m, "b2", {22}, true, 94);
  add_weight(m, "w3", {22, 1, 3, 3}, true, 95, 0.3F);
  const auto same = attr_ints("pads", {1, 1, 1, 1});
  const auto group = attr_int("group", 22);
  m.node("Conv", {"x", "w1", "b1"}, {"c1"}).node("Relu", {"c1"}, {"r1"});
  m.node("Conv", {"r1", "w2", "b2"}, {"c2"}, {same, group}).node("Add", {"c2", "r1"}, {"s2"});
  m.node("Relu", {"s2"}, {"r2"});
  m.node("Conv", {"r2", "w3"}, {"y"}, {same, group, attr_ints("strides", {2, 2})});
  m.output("y", kirari::lower::onnx::kFloat16);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

}  // namespace

TEST_CASE("Depthwise Conv: each tuning gives back the interpreter", "[vk_backend][net][conv][depthwise]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const kirari::lower::Graph graph = depthwise_graph();
  const std::vector<vk::net::KernelChoice> defaults =
      require_value(vk::net::default_choices(graph, rig.target));
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F16, {2, 8, 9, 13}, 96)}};
  std::size_t checked = 0;
  std::size_t nodes = 0;
  std::ptrdiff_t runs = 0;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto candidates = require_value(vk::net::candidates(graph, k, rig.target));
    if (std::ranges::none_of(candidates, [](const auto& c) { return c.variant == "depthwise"; })) continue;
    ++nodes;
    CHECK(std::ranges::all_of(candidates, [](const auto& c) { return c.variant.starts_with("depthwise"); }));
    // Each point read once: stride 1 and output in Nhwc16 only, the first of the two layers.
    runs += std::ranges::count(candidates, "depthwise_run", &vk::net::KernelChoice::variant);
    for (const vk::net::KernelChoice& c : candidates) {
      std::vector<vk::net::KernelChoice> choices = defaults;
      choices[k] = c;
      INFO("node " << k << ": " << c.variant << " " << c.tuning[0] << " " << c.tuning[1]);
      check_graph(rig, graph, inputs, kFp16, choices);
      ++checked;
    }
  }
  CHECK(nodes == 2);
  CHECK(checked >= 2 * 2);
  CHECK(runs == 3);
}
