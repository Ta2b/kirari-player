// Wide writes of the direct Conv (net_conv.glsl): float16 output in Nhwc16, four channels per 8-byte write,
// eight per 16-byte write. Each direct variant against the interpreter, then against the same variant with
// one quad and one pixel per invocation: each channel sums in the same order whatever the quads and pixels,
// only the width of the writes changes (to the bit under lavapipe; the NVIDIA driver contracts differently).
// Cout 16 (16 bytes in packed fp16), 12 (an incomplete pair of quads: 8 bytes) and 10 (the last quad
// incomplete: 2). Hidden bench, "kirari_vk_backend_tests "[.conv_writes_bench]"": the autotuner's median
// and the output fingerprint of each direct candidate, to compare from one shader version to the next.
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

// 1 × 1 to cin channels (the 3 × 3's input becomes an activation in Nhwc16), 3 × 3 to cout and Relu, 1 × 1 to
// 3 channels: the output of the 3 × 3, read by a Conv, is stored in Nhwc16.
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
  FAIL("no 3 × 3 Conv");
  return 0;
}

bool direct(const net::KernelChoice& c) {
  return c.variant == "direct" || c.variant == "direct_f16p";
}

}  // namespace

TEST_CASE("Network: wide writes of the direct Conv, same order of the sums", "[vk_backend][net][conv]") {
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
    // Outside the candidates but allowed: four quads with two pixels, two quads with four.
    tried.push_back({.variant = "direct", .tuning = {4, 64, 2}});
    tried.push_back({.variant = "direct", .tuning = {2, 64, 4}});
    for (const net::KernelChoice& c : tried) {
      std::string tuning;
      for (const std::uint32_t t : c.tuning) tuning += std::format("{},", t);
      INFO(c.variant << " " << tuning);
      choices[node] = c;
      check_graph(rig, graph, inputs, kFp16, choices);
      // The K split sums its slices separately: another order.
      if (c.tuning.size() == 5) continue;
      const auto got = run_on_device(rig, graph, inputs, choices);
      choices[node] = {.variant = c.variant, .tuning = {1, 64}};
      const auto want = run_on_device(rig, graph, inputs, choices);
      // Same order of the sums, but the driver can contract differently (FMA): to the bit under lavapipe,
      // within two float16 units on NVIDIA (Ada, driver 620.85).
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

// Each direct candidate of a C → C 3 × 3 after a 1 × 1: the autotuner's median, node alone, and the
// fingerprint of its output (identical from one version to the next when only the width of the writes
// changes).
TEST_CASE("Bench: wide writes of the direct Conv", "[.conv_writes_bench]") {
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
                               m.median_us, m.spread_us, fingerprint(measured_output(graph, node, m)));
    }
  }
}

}  // namespace kirari::gpu::vk::test
