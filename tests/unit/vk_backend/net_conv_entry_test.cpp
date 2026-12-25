// The LeakyRelu that a Conv applies to its input as it reads it (lower::ConvAttrs::in_slope,
// shaders/net_conv_entry.glsl): the slope reaches each kernel behind its own constants, and each kernel that
// the engine offers for the layer gives back the interpreter. The kernels that only a trial or a card offers
// have a layer of this kind in their own tests.
#include <algorithm>
#include <bit>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "conv_layer.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;

namespace {

// The first and the last settings of each kernel offered for this node: the others only share out the work.
std::vector<vk::net::KernelChoice> ends_of_each(const std::vector<vk::net::KernelChoice>& offered) {
  std::vector<vk::net::KernelChoice> out;
  for (auto at = offered.begin(); at != offered.end();) {
    const auto next =
        std::find_if(at, offered.end(), [&](const auto& c) { return c.variant != at->variant; });
    out.push_back(*at);
    if (next - at > 1) out.push_back(*(next - 1));
    at = next;
  }
  return out;
}

// Every kernel offered for this node against the interpreter; the names of those that ran.
std::set<std::string> check_node(NetRig& rig, const kirari::lower::Graph& graph, std::size_t node,
                                 const kirari::lower::Dims& input) {
  const std::vector<kirari::lower::NamedValue> values{
      {"x", test_values(kirari::lower::DataType::F16, input, 91)}};
  std::set<std::string> names;
  for (const vk::net::KernelChoice& choice :
       ends_of_each(require_value(vk::net::candidates(graph, node, rig.target)))) {
    INFO(choice.variant << " " << vk::net::tuning_text(choice));
    auto choices = require_value(vk::net::default_choices(graph, rig.target));
    choices[node] = choice;
    const bool reduced = choice.variant.contains("16p") || choice.variant.contains("acc16");
    check_graph(rig, graph, values, reduced ? kReducedSums : kFp16, choices);
    names.insert(choice.variant);
  }
  release_pipelines(rig);
  return names;
}

}  // namespace

TEST_CASE("Activation of a Conv's input: its slope behind the constants of every kernel",
          "[vk_backend][net][conv][in_slope][no_device]") {
  const vk::net::Target target{.f16_storage = true, .f16_math = true, .max_workgroup_invocations = 1024};
  const auto constants = [&](const Layer& layer) {
    const kirari::lower::Graph graph = conv_layer(layer);
    const std::size_t node = tested_node(graph);
    const vk::net::Program program =
        require_value(vk::net::lower(graph, require_value(vk::net::default_choices(graph, target)), target));
    const auto at = std::ranges::find(program.dispatches, node, &vk::net::Dispatch::node);
    REQUIRE(at != program.dispatches.end());
    return at->constants;
  };
  const Layer plain{.cin = 32, .cout = 32};
  Layer activated = plain;
  activated.leaky_input = true;
  const std::vector<std::uint32_t> without = constants(plain);
  const std::vector<std::uint32_t> with = constants(activated);
  CHECK(without.size() <= vk::net::detail::kInSlopeConstant);
  REQUIRE(with.size() == vk::net::detail::kInSlopeConstant + 1);
  CHECK(std::ranges::equal(without, std::span(with).first(without.size())));
  CHECK(std::ranges::all_of(std::span(with).subspan(without.size()).first(with.size() - without.size() - 1),
                            [](std::uint32_t c) { return c == 0; }));
  CHECK(std::bit_cast<float>(with.back()) == 0.25F);
}

TEST_CASE("Activation of a Conv's input: two layers that only differ by it are timed apart",
          "[vk_backend][net][conv][in_slope][no_device]") {
  kirari::lower::Graph graph = conv_layer({.cin = 32, .cout = 32, .leaky_input = true});
  const std::size_t node = tested_node(graph);
  const std::uint64_t with = vk::net::layer_signature(graph, node);
  std::get<kirari::lower::ConvAttrs>(graph.nodes[node].attrs).in_slope = 1.0F;
  CHECK(vk::net::layer_signature(graph, node) != with);
}

TEST_CASE("Activation of a Conv's input: every kernel offered gives back the interpreter",
          "[vk_backend][net][conv][in_slope]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const auto check = [&](const Layer& layer) {
    INFO(layer.cin << " → " << layer.cout << ", " << layer.kh << " × " << layer.kw << " / " << layer.stride);
    const kirari::lower::Graph graph = conv_layer(layer);
    return check_node(rig, graph, tested_node(graph), {layer.n, kLayerInputs, layer.h, layer.w});
  };
  const auto blocks =
      check({.cin = 64, .cout = 64, .end = End::Leaky, .h = 14, .w = 40, .leaky_input = true});
  CHECK(blocks.contains("direct"));
  // Where matrix units take over, the plain Winograd is not offered.
  CHECK((blocks.contains("winograd") || rig.target.matrix_units));
  check({.cin = 32, .cout = 32, .end = End::Same, .n = 2, .leaky_input = true});
  check({.cin = 28, .cout = 32, .end = End::Leaky, .stride = 2, .leaky_input = true});
  check({.cin = 21, .cout = 24, .kh = 1, .kw = 1, .end = End::Relu, .leaky_input = true});
}

// The input of the network itself, that its activation and something else read.
TEST_CASE("Activation of a Conv's input: an input stored in planes", "[vk_backend][net][conv][in_slope]") {
  using kirari::lower::test::attr_float;
  using kirari::lower::test::attr_ints;
  NetRig rig = make_net_rig();
  require_f16(rig);
  for (const std::int64_t w : {20, 23}) {
    kirari::lower::test::ModelBuilder m;
    m.input("x", {1, 7, 11, w}, kirari::lower::onnx::kFloat16);
    add_weight(m, "w1", {32, 7, 3, 3}, true, 81, 0.2F);
    add_weight(m, "b1", {32}, true, 82);
    add_weight(m, "w2", {8, 7, 1, 1}, true, 83);
    m.node("LeakyRelu", {"x"}, {"i"}, {attr_float("alpha", 0.25F)});
    m.node("Conv", {"i", "w1", "b1"}, {"c"}, {attr_ints("pads", {1, 1, 1, 1})}).node("Relu", {"c"}, {"y"});
    m.node("Conv", {"x", "w2"}, {"z"});
    m.output("y", kirari::lower::onnx::kFloat16).output("z", kirari::lower::onnx::kFloat16);
    kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
    require_ok(kirari::lower::infer_shapes(graph));
    CHECK(require_value(kirari::lower::optimize(graph)).input_activations == 1);
    check_node(rig, graph, tested_node(graph), {1, 7, 11, w});
  }
}
