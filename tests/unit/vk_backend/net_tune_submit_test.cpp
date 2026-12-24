// Autotuner submissions (Autotuner::time_passes): a measurement no longer leaves as a single submission,
// which the driver would cut beyond its timeout (amdgpu: 2 s, card reset). Budgets reduced to the extreme
// make the split visible in the vkQueueSubmit counter, on any device.
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"

using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk;
using namespace kirari::gpu::vk::test;

namespace {

// A 3 × 3 Conv with 16 channels at 32 × 32.
kirari::lower::Graph one_conv() {
  kirari::lower::test::ModelBuilder m;
  m.input("x", {1, 16, 32, 32});
  m.weight("w", {16, 16, 3, 3}, std::vector<float>(16 * 16 * 9, 0.02F));
  m.node("Conv", {"x", "w"}, {"y"}, {kirari::lower::test::attr_ints("pads", {1, 1, 1, 1})});
  m.output("y");
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

// The vkQueueSubmits of a measurement of the Conv's first candidate, with the given options.
std::uint64_t submits_of(NetRig& rig, const kirari::lower::Graph& graph, const net::TunerOptions& options) {
  const DeviceProfile profile = profile_device(*rig.context);
  std::size_t node = 0;
  while (node < graph.nodes.size() && graph.nodes[node].op != kirari::lower::OpKind::Conv) ++node;
  REQUIRE(node < graph.nodes.size());
  const auto candidates = require_value(net::candidates(graph, node, profile.target));
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, options);
  (void)require_value(tuner.measure(graph, node, candidates.front()));  // input pattern uploaded once
  const std::uint64_t before = rig.context->queue_submits();
  const net::Measured measured = require_value(tuner.measure(graph, node, candidates.front()));
  CHECK(measured.median_us > 0.0);
  CHECK(measured_output(graph, node, measured).size() == 16U * 32U * 32U);
  return rig.context->queue_submits() - before;
}

}  // namespace

TEST_CASE("Autotuner: a measurement leaves in submissions bounded by the first pass",
          "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  const kirari::lower::Graph graph = one_conv();
  using std::chrono::hours;
  using std::chrono::nanoseconds;
  // First pass beyond the slowness threshold: it alone measures, without other pass submissions.
  const std::uint64_t alone = submits_of(
      rig, graph,
      {.warmup = 2, .passes = 3, .repeats = 1, .submit_budget = hours(1), .slow_pass = nanoseconds(0)});
  // Submission budget shorter than any pass: one submission per pass, warm-up included.
  const std::uint64_t split = submits_of(
      rig, graph,
      {.warmup = 2, .passes = 3, .repeats = 1, .submit_budget = nanoseconds(1), .slow_pass = hours(1)});
  // Wide budget: all passes in one submission when the device has timestamps, one per submission otherwise.
  const std::uint64_t joined = submits_of(
      rig, graph, {.warmup = 2, .passes = 3, .repeats = 1, .submit_budget = hours(1), .slow_pass = hours(1)});
  CHECK(split == alone + 5);
  CHECK(joined >= alone + 1);
  CHECK(joined <= split);
}
