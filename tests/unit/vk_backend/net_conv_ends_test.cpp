// The layers at both ends of SPAN's blocks on the card that has the weights of the blocks in registers
// (net/conv_ends.h): the layers that they take, each with the node before it; what the program and its arena
// no longer hold; the interpreter's output given back, on images that no segment fills, at both widths, for
// both orders of the cells of the image, in every form that the device runs (relay_rig.h), whole and in
// waves.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "conv_layer.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/artifact.h"
#include "gpu/vulkan/backend/net/band.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/net/conv_ends.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "kirari_vk_backend_spirv.h"
#include "lower/memory_plan.h"
#include "net_rig.h"
#include "relay_rig.h"
#include "spirv_shared.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::RefusalCode;
using kirari::lower::BlockMode;
using kirari::lower::Graph;
using kirari::lower::OpKind;
using vk::net::KernelChoice;
using vk::net::Program;

namespace {

std::vector<std::string> ends_of(const Graph& graph, const vk::net::Target& target) {
  std::vector<std::string> out;
  kirari::lower::GraphIndex nodes(graph);
  for (std::size_t n = 0; n < graph.nodes.size(); ++n)
    if (const auto layer = vk::net::detail::ends_layer(graph, nodes, n, target))
      out.push_back(vk::net::detail::ends_choice(*layer, n).variant);
  return out;
}

const vk::net::Dispatch& dispatch_of(const Program& program, std::string_view shader) {
  const auto it = std::ranges::find_if(program.dispatches,
                                       [&](const vk::net::Dispatch& d) { return d.shader == shader; });
  REQUIRE(it != program.dispatches.end());
  return *it;
}

// The push block for an image of 40 rows of 17 pixels: its output of 48 channels, and as many sources like
// it.
std::vector<std::uint32_t> push_words(std::size_t sources) {
  std::vector<std::uint32_t> out{0, 40, 0, 0, 0, 0, 0, 0, 1, 1};
  for (std::size_t k = 0; k <= vk::net::kBandSources; ++k) {
    const std::array<std::uint32_t, 5> none{1, 0, 0, 0, 0};
    const std::array<std::uint32_t, 5> whole{40, 0, 17 * 24, 24, 0};
    std::ranges::copy(k <= sources ? whole : none, std::back_inserter(out));
  }
  return out;
}

}  // namespace

TEST_CASE("Ends: no loop to unroll and no unknown place left to the driver", "[no_device][relay][ends]") {
#ifndef KIRARI_SPIRV_OPT_FOUND
  SKIP("built without spirv-opt, which unrolls these loops");
#endif
  for (const std::string_view name :
       {"net_conv_ends_c64_s0", "net_conv_ends_c64_s3", "net_conv_ends_c48_s0", "net_conv_ends_c48_s3",
        "net_conv_ends_c64_s0_by8", "net_conv_ends_c64_s3_by8", "net_conv_ends_c48_s0_by8",
        "net_conv_ends_c48_s3_by8"}) {
    INFO(name);
    const auto left = spirv_left_to_driver(vk::net::spirv::words(name));
    REQUIRE(left);
    CHECK(left->loops == 0);
    CHECK(left->places == 0);
  }
}

TEST_CASE("Ends: the first and the last layer around the blocks, under Target::relay",
          "[vk_backend][net][conv][relay][ends][no_device]") {
  const vk::net::Target target = relay_target();
  const std::vector<std::string> both{"from_image", "joined"};
  const Graph graph = small_span(64, 2, 48, 40);
  CHECK(ends_of(graph, target) == both);
  CHECK(ends_of(small_span(48, 1, 48, 40, BlockMode::Crd), target) == both);
  vk::net::Target without = target;
  without.relay = false;
  CHECK(ends_of(graph, without).empty());
  CHECK(ends_of(small_span(96, 1, 48, 40), target).empty());
  // Features instead of an image: neither an opening nor its share of the closing.
  CHECK(ends_of(span_trunk(64, 2, 48, 40), target).empty());
  // Another reader of what the node before prepares: that node has to run.
  const auto read_twice = [&](OpKind op) {
    Graph changed = graph;
    for (const kirari::lower::Node& n : graph.nodes)
      if (n.op == op) changed.outputs.push_back(n.outputs[0]);
    return ends_of(changed, target);
  };
  CHECK(read_twice(OpKind::Concat) == std::vector<std::string>{"from_image"});
  CHECK(read_twice(OpKind::SpaceToDepth) == std::vector<std::string>{"joined"});
  // A duel lowers a node alone: these kernels are not in it.
  for (std::size_t n = 0; n < graph.nodes.size(); ++n) {
    const auto offered = require_value(vk::net::candidates(graph, n, target));
    CHECK(std::ranges::none_of(offered, vk::net::detail::ends_kernel));
    vk::net::Lowerer alone(graph, target);
    if (graph.nodes[n].op == OpKind::Conv)
      require_refusal(alone.node(n, {.variant = "joined", .tuning = {}}), RefusalCode::InputMismatch);
  }
}

TEST_CASE("Ends: the node before each is absorbed, and what it would have written has no place",
          "[vk_backend][net][conv][relay][ends][no_device]") {
  const Graph graph = small_span(48, 2, 40, 17);
  const vk::net::Target target = relay_target(58);
  const std::vector<KernelChoice> choices = relay_choices(graph, target);
  const Program program = require_value(vk::net::lower(graph, choices, target));
  for (const vk::net::Dispatch& d : program.dispatches) CHECK(graph.nodes[d.node].op == OpKind::Conv);
  const vk::net::Dispatch& first = dispatch_of(program, "net_conv_ends_c48_s0");
  CHECK(first.constants == std::vector<std::uint32_t>{17, 40, 58});
  CHECK(first.groups == std::array<std::uint32_t, 3>{58, 1, 1});
  CHECK(first.bindings.size() == 4U);
  CHECK(first.push == push_words(0));
  const vk::net::Dispatch& last = dispatch_of(program, "net_conv_ends_c48_s3");
  CHECK(last.bindings.size() == 7U);
  // The three tensors are stored alone, where the Concat had them in slices of its own.
  CHECK(last.push == push_words(3));
  CHECK(first.bindings[0] == last.bindings[0]);

  REQUIRE(program.together.size() == 2U);
  const auto plan = [&](const Program& p) {
    return require_value(kirari::lower::plan_memory(graph, 256, p.aliases, p.together));
  };
  for (const kirari::lower::Together& group : program.together) {
    REQUIRE(group.elsewhere.size() == 1U);
    CHECK(std::ranges::none_of(plan(program).allocations, [&](const kirari::lower::Allocation& a) {
      return a.tensor == group.elsewhere[0];
    }));
  }
  // In waves, a single group with the layers of the blocks.
  const Program waves = lower_waves(graph, choices, target, 3);
  REQUIRE(waves.together.size() == 1U);
  CHECK(waves.together[0].first == 0U);
  CHECK(plan(waves).arena_bytes < plan(program).arena_bytes);

  vk::net::Target rtx20 = target;
  rtx20.matrix_by_eight = true;
  const Program by_eight = require_value(vk::net::lower(graph, relay_choices(graph, rtx20), rtx20));
  dispatch_of(by_eight, "net_conv_ends_c48_s0_by8");
  dispatch_of(by_eight, "net_conv_ends_c48_s3_by8");
}

TEST_CASE("Ends: an artifact built with them serves again, on a card that has them",
          "[vk_backend][net][artifact][relay][ends][no_device]") {
  const Graph graph = small_span(64, 2, 540, 960);
  vk::DeviceProfile card{.target = relay_target(), .key = "card"};
  const std::vector<KernelChoice> choices = relay_choices(graph, card.target);
  REQUIRE(std::ranges::count_if(choices, vk::net::detail::ends_kernel) == 2);
  for (const std::uint64_t cache : {std::uint64_t{0}, std::uint64_t{48} << 20U}) {
    INFO("for a cache of " << cache << " bytes");
    Program program = require_value(vk::net::lower(graph, choices, card.target, cache));
    CHECK(program.rings.empty() == (cache == 0));
    const vk::net::ArtifactData built{.lowering = vk::net::kLoweringVersion,
                                      .model_id = "span",
                                      .device_key = card.key,
                                      .graph = graph,
                                      .choices = choices,
                                      .cache = cache,
                                      .dispatches = program.dispatches,
                                      .shaders = vk::net::shader_hashes(program.dispatches)};
    const vk::net::ArtifactData read = require_value(vk::net::deserialize(vk::net::serialize(built)));
    require_ok(vk::net::check_artifact(read, card));
    const Program again = require_value(vk::net::lower(read.graph, read.choices, card.target, read.cache));
    CHECK(again.dispatches == program.dispatches);
    CHECK(again.together.size() == program.together.size());

    vk::DeviceProfile without = card;
    without.target.relay = false;
    require_refusal(vk::net::check_artifact(read, without), RefusalCode::FormatVersion);
  }
}

namespace {

void check_network(NetRig& rig, std::int64_t channels, std::int64_t height, std::int64_t width,
                   BlockMode cells) {
  const Graph graph = small_span(channels, 1, height, width, cells);
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F16, {1, 3, 2 * height, 2 * width}, 73)}};
  const std::vector<kirari::lower::Value> want = run_reference(graph, inputs);
  for (const auto& [form, target] : relay_forms(rig, 3)) {
    for (const std::uint32_t waves : {1U, 2U}) {
      INFO(channels << " channels, " << height << " × " << width << ", " << form_name(form) << ", " << waves
                    << " waves");
      const std::vector<KernelChoice> choices = relay_choices(graph, target);
      REQUIRE(std::ranges::count_if(choices, vk::net::detail::ends_kernel) == 2);
      REQUIRE(std::ranges::count_if(choices, relay_kernel) == 5);  // the last one gives the image
      const auto got =
          run_program(rig, graph, lower_waves(graph, choices, target, waves), inputs, kRelayTimeout);
      REQUIRE(got.size() == want.size());
      require_close(got[0], want[0], kReducedSums, "output");
    }
  }
  release_pipelines(rig);
}

}  // namespace

TEST_CASE("Ends: 64 channels against the interpreter", "[vk_backend][net][conv][relay][ends]") {
  NetRig rig = make_net_rig();
  check_network(rig, 64, 21, 19, BlockMode::Crd);
}

TEST_CASE("Ends: 48 channels against the interpreter", "[vk_backend][net][conv][relay][ends]") {
  NetRig rig = make_net_rig();
  check_network(rig, 48, 18, 40, BlockMode::Dcr);
}
