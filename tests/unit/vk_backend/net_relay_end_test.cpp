// The end of a block of SPAN in one dispatch, its last 3 × 3 and the 1 × 1 with the gate (net/relay_end.h):
// the layers that it takes; the program that it leaves; the interpreter's output given back, on images that
// no tile fills, in every form that the device runs (relay_rig.h), whole and in waves.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <variant>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "conv_layer.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/relay_end.h"
#include "gpu/vulkan/backend/net/two_nodes.h"
#include "net_rig.h"
#include "relay_rig.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::RefusalCode;
using kirari::lower::Graph;
using vk::net::KernelChoice;
using vk::net::Program;

namespace {

bool ends_block(const KernelChoice& choice) {
  return choice.variant == vk::net::detail::kRelayEnd;
}

// The blocks of a graph that it takes.
std::ptrdiff_t taken(const Graph& graph, const vk::net::Target& target) {
  return std::ranges::count_if(relay_choices(graph, target), ends_block);
}

}  // namespace

TEST_CASE("Relay end: the blocks that it takes", "[vk_backend][net][conv][relay][relay_end][no_device]") {
  const vk::net::Target target = relay_target();
  const Graph graph = small_span(48, 3, 48, 40);
  CHECK(taken(graph, target) == 3);
  // Its registers do not hold the weights of both layers of 64 channels; an RTX 20 multiplies by eight
  // inputs.
  CHECK(taken(small_span(64, 3, 48, 40), target) == 0);
  vk::net::Target other = target;
  other.matrix_by_eight = true;
  CHECK(taken(graph, other) == 0);
  other = target;
  other.relay = false;
  CHECK(taken(graph, other) == 0);
  // Another reader of what passes between the two layers: the output of the network, here.
  kirari::lower::GraphIndex nodes(graph);
  for (std::size_t n = 0; n < graph.nodes.size(); ++n) {
    const auto pair = vk::net::detail::relay_end_layer(graph, nodes, n, target);
    if (!pair) continue;
    Graph read = graph;
    read.outputs.push_back(graph.nodes[pair->before].outputs[0]);
    CHECK(taken(read, target) == 2);
    Graph activated = graph;
    std::get<kirari::lower::ConvAttrs>(activated.nodes[pair->before].attrs).epilogue.act =
        kirari::lower::Activation::Relu;
    CHECK(taken(activated, target) == 2);
    vk::net::Lowerer alone(graph, target);
    require_refusal(alone.node(n, {.variant = "relay_end", .tuning = {}}), RefusalCode::InputMismatch);
  }
}

TEST_CASE("Relay end: one dispatch, and nothing written between the two layers",
          "[vk_backend][net][conv][relay][relay_end][no_device]") {
  const Graph graph = small_span(48, 2, 40, 17);
  const vk::net::Target target = relay_target(58);
  const std::vector<KernelChoice> choices = relay_choices(graph, target);
  const Program apart = require_value(vk::net::lower(graph, relay_choices(graph, target, false), target));
  const Program program = require_value(vk::net::lower(graph, choices, target));
  std::vector<const vk::net::Dispatch*> found;
  for (const vk::net::Dispatch& d : program.dispatches)
    if (d.shader == "net_conv_relay_end_c48") found.push_back(&d);
  REQUIRE(found.size() == 2U);
  // Two ends of blocks, and the first layer of the network, take a node that had a dispatch of its own.
  CHECK(program.dispatches.size() == apart.dispatches.size() - 3U);
  CHECK(program.together.size() == 4U);
  CHECK(found[0]->constants == std::vector<std::uint32_t>{17, 40, 58, 0, 0});
  CHECK(found[0]->groups == std::array<std::uint32_t, 3>{58, 1, 1});
  CHECK(found[0]->push == std::vector<std::uint32_t>{0, 40, 0, 40, 0, 24, 40, 0, 24, 40, 0, 24, 1, 0, 0});
  CHECK(found[0]->bindings.size() == 5U);
  // In waves, the output takes the place of the residual wherever nothing else reads it.
  const Program waves = require_value(vk::net::lower(graph, choices, target, 3));
  CHECK(std::ranges::any_of(waves.dispatches, [](const vk::net::Dispatch& d) {
    return d.shader == "net_conv_relay_end_c48" && d.constants[4] == 1;
  }));
}

TEST_CASE("Relay end: against the interpreter", "[vk_backend][net][conv][relay][relay_end]") {
  NetRig rig = make_net_rig();
  for (const auto& [height, width] : {std::array<std::int64_t, 2>{21, 35}, {16, 48}}) {
    const Graph graph = span_trunk(48, 2, height, width);
    const std::vector<kirari::lower::NamedValue> inputs{
        {"x", test_values(kirari::lower::DataType::F16, {1, kLayerInputs, height, width}, 91)}};
    const std::vector<kirari::lower::Value> want = run_reference(graph, inputs);
    for (const auto& [form, target] : relay_forms(rig, 3)) {
      if (target.matrix_by_eight) continue;
      for (const std::uint32_t waves : {1U, 2U}) {
        INFO(height << " × " << width << ", " << form_name(form) << ", " << waves << " waves");
        const std::vector<KernelChoice> choices = relay_choices(graph, target);
        REQUIRE(std::ranges::count_if(choices, ends_block) == 2);
        const auto got = run_program(rig, graph, require_value(vk::net::lower(graph, choices, target, waves)),
                                     inputs, kRelayTimeout);
        REQUIRE(got.size() == want.size());
        require_close(got[0], want[0], kReducedSums, "output");
      }
    }
    release_pipelines(rig);
  }
}
