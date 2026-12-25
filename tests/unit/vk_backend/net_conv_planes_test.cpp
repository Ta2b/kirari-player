// The Conv of an input stored in planes (net/conv_planes.h): offered for a float16 Nchw input and whole
// sixteens of output channels, and taken before a table or the direct kernel; each setting gives back the
// interpreter: the windows and strides of first layers, rows of whole words of four columns or not, each
// activation, several images.
#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/net/conv_planes.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/deduced.h"
#include "lower/import.h"
#include "lower/ir.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::lower::test::attr_float;
using kirari::lower::test::attr_ints;
using kirari::lower::test::ModelBuilder;

namespace {

struct FirstLayer {
  std::int64_t cin = 3;
  std::int64_t cout = 32;
  std::array<std::int64_t, 2> kernel{3, 3};
  std::int64_t stride = 1;
  std::array<std::int64_t, 2> pads{1, 1};  // on each side: rows, columns
  std::string act;                         // the ONNX operator that follows, none if empty
  std::int64_t n = 1;
  std::int64_t h = 11;
  std::int64_t w = 36;
  bool residual = false;  // a second Conv of x added to the first
};

// x, in planes → the Conv under test and its activation → a 1 × 1, the output.
kirari::lower::Graph first_layer(const FirstLayer& layer) {
  ModelBuilder m;
  m.input("x", {layer.n, layer.cin, layer.h, layer.w}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w1", {layer.cout, layer.cin, layer.kernel[0], layer.kernel[1]}, true, 71, 0.3F);
  add_weight(m, "b1", {layer.cout}, true, 72);
  add_weight(m, "wr", {layer.cout, layer.cin, layer.kernel[0], layer.kernel[1]}, true, 73, 0.2F);
  add_weight(m, "slope", {layer.cout, 1, 1}, true, 74);
  add_weight(m, "w2", {8, layer.cout, 1, 1}, true, 75);
  const auto pads = attr_ints("pads", {layer.pads[0], layer.pads[1], layer.pads[0], layer.pads[1]});
  const auto strides = attr_ints("strides", {layer.stride, layer.stride});
  m.node("Conv", {"x", "w1", "b1"}, {"c"}, {pads, strides});
  std::string last = "c";
  if (layer.residual) {
    m.node("Conv", {"x", "wr"}, {"r"}, {pads, strides}).node("Add", {"c", "r"}, {"s"});
    last = "s";
  }
  if (layer.act == "PRelu") m.node("PRelu", {last, "slope"}, {"a"});
  if (layer.act == "LeakyRelu") m.node("LeakyRelu", {last}, {"a"}, {attr_float("alpha", 0.2F)});
  if (layer.act == "Relu" || layer.act == "Tanh") m.node(layer.act, {last}, {"a"});
  if (!layer.act.empty()) last = "a";
  m.node("Conv", {last, "w2"}, {"y"}).output("y", kirari::lower::onnx::kFloat16);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

std::vector<vk::net::KernelChoice> planes_of(const kirari::lower::Graph& graph, std::size_t node,
                                             const vk::net::Target& target) {
  std::vector<vk::net::KernelChoice> out;
  vk::net::detail::add_planes_candidates(graph, graph.nodes[node], target, out);
  return out;
}

// Each setting offered for the layer against the interpreter.
void check_layer(NetRig& rig, const FirstLayer& layer) {
  const kirari::lower::Graph graph = first_layer(layer);
  const std::vector<vk::net::KernelChoice> tried = planes_of(graph, 0, rig.target);
  REQUIRE(tried.size() == 3);
  const std::vector<kirari::lower::NamedValue> values{
      {"x", test_values(kirari::lower::DataType::F16, {layer.n, layer.cin, layer.h, layer.w}, 76)}};
  for (const vk::net::KernelChoice& choice : tried) {
    INFO(layer.cin << " → " << layer.cout << ", " << layer.kernel[0] << " × " << layer.kernel[1]
                   << ", stride " << layer.stride << ", " << layer.act << ", " << layer.w << " columns, "
                   << choice.tuning[0] << " pixels of " << choice.tuning[1] << " quads");
    auto choices = require_value(vk::net::default_choices(graph, rig.target));
    choices[0] = choice;
    check_graph(rig, graph, values, kFp16, choices);
  }
}

}  // namespace

TEST_CASE("Conv of planes: offered for a float16 Nchw input, taken before the other kernels",
          "[vk_backend][conv][planes][no_device]") {
  const vk::net::Target target{.f16_storage = true, .f16_math = true, .max_workgroup_invocations = 1024};
  const kirari::lower::Graph graph = first_layer({.act = "Relu"});
  const auto all = require_value(vk::net::candidates(graph, 0, target));
  CHECK(all.front().variant == "direct");
  const vk::net::KernelChoice best{.variant = "planes", .tuning = {8, 2, 64}};
  CHECK(vk::net::recipe_choice(target, all.front(), all) == best);
  CHECK(vk::net::with_recipes(target, std::span(all).first(1), all) ==
        std::vector<vk::net::KernelChoice>{best, all.front()});
  // The 1 × 1 that follows reads Nhwc16.
  CHECK(planes_of(graph, graph.nodes.size() - 1, target).empty());
  CHECK(planes_of(first_layer({.cout = 24}), 0, target).empty());
  CHECK(planes_of(graph, 0, {.f16_storage = true, .max_workgroup_invocations = 1024}).empty());
  // 64 sums an invocation would spill there.
  vk::net::Target gen12 = target;
  gen12.direct_two_pixels = true;
  CHECK(planes_of(graph, 0, gen12) ==
        std::vector<vk::net::KernelChoice>{{.variant = "planes", .tuning = {4, 2, 64}}});
  // The Conv that adds the other: only one of the two is left to this kernel.
  const kirari::lower::Graph sum = first_layer({.residual = true});
  CHECK(planes_of(sum, 0, target).empty() != planes_of(sum, 1, target).empty());
}

TEST_CASE("Conv of planes: the windows and strides of first layers", "[vk_backend][conv][planes]") {
  NetRig rig = make_net_rig();
  if (!rig.target.f16_math) SKIP("no float16 arithmetic on this device");
  rig.target.direct_two_pixels = false;
  for (const std::int64_t w : {36, 37}) {
    check_layer(rig, {.cout = 64, .stride = 2, .act = "LeakyRelu", .w = w});
    check_layer(rig, {.cout = 64, .kernel = {7, 7}, .stride = 2, .pads = {3, 3}, .n = 2, .w = w});
    check_layer(rig, {.cout = 48, .act = "PRelu", .w = w});
    check_layer(rig, {.cin = 1, .cout = 16, .kernel = {5, 5}, .pads = {2, 2}, .act = "Relu", .w = w});
    check_layer(rig, {.cin = 20, .kernel = {1, 1}, .pads = {0, 0}, .act = "Tanh", .n = 2, .w = w});
    check_layer(rig, {.cin = 6, .kernel = {4, 3}, .stride = 3, .pads = {1, 0}, .w = w});
  }
}

TEST_CASE("Conv of planes: images narrower than an invocation or its words", "[vk_backend][conv][planes]") {
  NetRig rig = make_net_rig();
  if (!rig.target.f16_math) SKIP("no float16 arithmetic on this device");
  rig.target.direct_two_pixels = false;
  for (const std::int64_t w : {1, 3, 4, 9}) {
    check_layer(rig, {.h = 2, .w = w});
    check_layer(rig, {.kernel = {7, 7}, .stride = 2, .pads = {3, 3}, .h = 5, .w = w});
  }
}
