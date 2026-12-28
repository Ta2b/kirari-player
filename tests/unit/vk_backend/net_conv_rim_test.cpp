// The end of a network that enlarges its image, two layers made one Conv (lower/pass_join.cpp): whichever
// kernel writes the image, its outermost pixels are those of net_conv_rim.comp, as in the interpreter.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "lower/import.h"
#include "lower/ir.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::lower::DataType;
using kirari::lower::test::attr_float;
using kirari::lower::test::attr_int;
using kirari::lower::test::attr_ints;
using kirari::lower::test::ModelBuilder;

namespace {

struct End {
  bool half = true;
  std::int64_t middle = 16;  // channels of the enlarged image between both layers
  std::int64_t colours = 3;
  std::int64_t n = 1, h = 9, w = 17;
};

// A Conv, a second one beside the LeakyRelu that reads it, then the end: a Conv to four times the middle
// channels, their shuffle, a Conv to the colours, their bounds.
kirari::lower::Graph joined_end(const End& end) {
  const std::int32_t type = end.half ? kirari::lower::onnx::kFloat16 : kirari::lower::onnx::kFloat;
  ModelBuilder m;
  m.input("x", {end.n, 16, end.h, end.w}, type);
  add_weight(m, "w0", {16, 16, 1, 1}, end.half, 91);
  add_weight(m, "w1", {4 * end.middle, 16, 3, 3}, end.half, 92, 0.1F);
  add_weight(m, "b1", {4 * end.middle}, end.half, 93);
  add_weight(m, "w2", {end.colours, end.middle, 3, 3}, end.half, 94, 0.2F);
  add_weight(m, "b2", {end.colours}, end.half, 95);
  add_weight(m, "lo", {}, end.half, 96, 0.0F);
  const auto pads = attr_ints("pads", {1, 1, 1, 1});
  m.node("Conv", {"x", "w0"}, {"c0"})
      .node("Conv", {"c0", "w0"}, {"beside"})
      .output("beside", type)
      .node("LeakyRelu", {"c0"}, {"a"}, {attr_float("alpha", 0.2F)})
      .node("Conv", {"a", "w1", "b1"}, {"c1"}, {pads})
      .node("DepthToSpace", {"c1"}, {"s"}, {attr_int("blocksize", 2)})
      .node("Conv", {"s", "w2", "b2"}, {"c2"}, {pads})
      .node("Clip", {"c2", "lo"}, {"y"})
      .output("y", type);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  const auto stats = require_value(kirari::lower::optimize(graph, {.float16 = end.half}));
  CHECK(stats.joined == 1);
  CHECK(stats.input_activations == 1);
  return graph;
}

void check_end(NetRig& rig, const End& end, bool every_kernel = false) {
  const kirari::lower::Graph graph = joined_end(end);
  const std::size_t last = graph.nodes.size() - 1;
  const std::vector<kirari::lower::NamedValue> values{
      {"x", test_values(end.half ? DataType::F16 : DataType::F32, {end.n, 16, end.h, end.w}, 97)}};
  auto choices = require_value(vk::net::default_choices(graph, rig.target));
  std::vector<vk::net::KernelChoice> tried{choices[last]};
  if (every_kernel) tried = require_value(vk::net::candidates(graph, last, rig.target));
  for (const vk::net::KernelChoice& choice : tried) {
    INFO((end.half ? "float16, " : "float, ") << end.n << " images of " << end.h << " × " << end.w << ", "
                                              << end.colours << " colours, " << choice.variant);
    choices[last] = choice;
    check_graph(rig, graph, values, end.half ? kReducedSums : kFp32, choices);
  }
}

}  // namespace

TEST_CASE("Rim of a joined Conv: images of one pixel and more, one to four colours",
          "[vk_backend][conv][rim]") {
  NetRig rig = make_net_rig();
  for (const bool half : {false, true}) {
    if (half && !rig.target.f16_storage) continue;
    check_end(rig, {.half = half});
    check_end(rig, {.half = half, .h = 1, .w = 1});
    check_end(rig, {.half = half, .h = 1, .w = 40});
    check_end(rig, {.half = half, .h = 33, .w = 2});
    check_end(rig, {.half = half, .middle = 32, .colours = 4, .n = 2});
    check_end(rig, {.half = half, .colours = 1, .h = 6, .w = 8});
  }
}

TEST_CASE("Rim of a joined Conv: after every kernel offered", "[vk_backend][conv][rim]") {
  NetRig rig = make_net_rig();
  if (!rig.target.f16_math) SKIP("no float16 arithmetic on this device");
  check_end(rig, {}, true);
}

TEST_CASE("Rim of a joined Conv: its matrices keep float sums, in the halo tiles of the float16 ones",
          "[vk_backend][conv][rim][no_device]") {
  const kirari::lower::Graph graph = joined_end({.h = 540, .w = 960});
  const vk::net::Target target{.f16_storage = true,
                               .f16_math = true,
                               .matrix_units = true,
                               .matrix_first = true,
                               .matrix_f16_acc = true,
                               .subgroup_size = 64,
                               .subgroup_min = 32,
                               .subgroup_max = 64,
                               .max_shared_memory = 65536,
                               .max_workgroup_invocations = 1024};
  const auto offered = require_value(vk::net::candidates(graph, graph.nodes.size() - 1, target));
  CHECK(std::ranges::none_of(offered, [](const auto& c) { return c.variant == "coopmat_acc16"; }));
  const auto choices = require_value(vk::net::default_choices(graph, target));
  CHECK(choices.back() == vk::net::KernelChoice{.variant = "coopmat", .tuning = {4, 8, 0, 0, 1, 0, 1, 1}});
}
