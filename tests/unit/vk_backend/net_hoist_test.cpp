// Reducing Resize moved up ahead of Concat, Reshape and Split (net/hoist.h): the rewritten graph gives the
// same values as the original with the interpreter, bit for bit, and the device gives the same values as the
// interpreter on the rewritten graph; the cases where nothing is gained stay intact.
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/net/hoist.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::lower::test::attr_int;
using kirari::lower::test::attr_string;
using kirari::lower::test::ModelBuilder;

namespace {

enum class Form { Scales, Sizes };

// x [2,7,H,W] → Split (3, 4) → Reshape [1,6] and [1,8]; y [1,9] → Relu and Sigmoid; Concat → Resize. extra:
// the Concat is also read by a Relu (its full-size output exists anyway); upscale: the Resize enlarges;
// all_in_place: the Concat only receives the outputs of Relu and Sigmoid.
ModelBuilder warped(Form form, bool extra, bool upscale, bool all_in_place = false) {
  ModelBuilder m;
  const std::int64_t h = upscale ? 4 : 16;
  const std::int64_t out = 8;
  m.input("x", {2, 7, h, h}).input("y", {1, 9, h, h});
  m.ints("split", {3, 4}).ints("shape_a", {1, 6, h, h}).ints("shape_b", {1, 8, h, h});
  m.node("Split", {"x", "split"}, {"s1", "s2"}, {attr_int("axis", 1)});
  m.node("Reshape", {"s1", "shape_a"}, {"a"}).node("Reshape", {"s2", "shape_b"}, {"b"});
  m.node("Relu", {"y"}, {"r"}).node("Sigmoid", {"y"}, {"q"});
  std::int64_t channels = 6 + 8 + 9 + 9;
  if (all_in_place) {
    m.node("Concat", {"r", "q"}, {"cat"}, {attr_int("axis", 1)});
    channels = 18;
  } else {
    m.node("Concat", {"a", "b", "r", "q"}, {"cat"}, {attr_int("axis", 1)});
  }
  if (form == Form::Scales) {
    const float scale = upscale ? 2.0F : 0.5F;
    m.weight("scales", {4}, {1.0F, 1.0F, scale, scale});
    m.node("Resize", {"cat", "", "scales"}, {"z"}, {attr_string("mode", "linear")});
  } else {
    m.ints("sizes", {1, channels, out, out});
    m.node("Resize", {"cat", "", "", "sizes"}, {"z"}, {attr_string("mode", "nearest")});
  }
  m.output("z");
  if (extra) {
    m.node("Relu", {"cat"}, {"w"});
    m.output("w");
  }
  return m;
}

kirari::lower::Graph build(const ModelBuilder& model) {
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(model.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

std::vector<kirari::lower::NamedValue> inputs_for(const kirari::lower::Graph& graph) {
  std::vector<kirari::lower::NamedValue> in;
  std::size_t seed = 3;
  for (const kirari::lower::TensorId id : graph.inputs) {
    const kirari::lower::Tensor& t = graph.tensors[id];
    in.push_back({t.name, test_values(kirari::lower::DataType::F32, t.dims, seed++, -2.0F, 2.0F)});
  }
  return in;
}

std::size_t count_op(const kirari::lower::Graph& graph, kirari::lower::OpKind op) {
  return static_cast<std::size_t>(
      std::ranges::count_if(graph.nodes, [&](const kirari::lower::Node& n) { return n.op == op; }));
}

// Largest number of elements written by a Concat, a Split or a Reshape.
std::size_t largest_moved(const kirari::lower::Graph& graph) {
  std::size_t most = 0;
  for (const kirari::lower::Node& n : graph.nodes) {
    if (n.op != kirari::lower::OpKind::Concat && n.op != kirari::lower::OpKind::Split &&
        n.op != kirari::lower::OpKind::Reshape)
      continue;
    for (const kirari::lower::TensorId id : n.outputs)
      most = std::max(most, kirari::lower::element_count(graph.tensors[id].dims));
  }
  return most;
}

void check_hoisted(Form form) {
  NetRig rig = make_net_rig();
  const kirari::lower::Graph before = build(warped(form, false, false));
  kirari::lower::Graph after = before;
  CHECK(vk::net::hoist_downscales(after) == 4);  // Concat, two Reshapes, then the Split
  (void)kirari::lower::eliminate_dead_code(after);
  require_ok(kirari::lower::validate(after));
  // No more Concat, Split or Reshape at the original size: everything is at the output's.
  CHECK(largest_moved(before) == 32U * 16 * 16);
  CHECK(largest_moved(after) == 32U * 8 * 8);
  CHECK(count_op(after, kirari::lower::OpKind::Resize) == 3);
  const std::vector<kirari::lower::NamedValue> inputs = inputs_for(before);
  const std::vector<kirari::lower::Value> want = run_reference(before, inputs);
  const std::vector<kirari::lower::Value> got = run_reference(after, inputs);
  REQUIRE(got.size() == want.size());
  CHECK(got[0].dims == want[0].dims);
  CHECK(got[0].f == want[0].f);  // bit-identical
  const std::vector<kirari::lower::Value> device = run_on_device(rig, after, inputs);
  REQUIRE(device.size() == want.size());
  require_close(device[0], want[0], kFp32, "z");
}

}  // namespace

TEST_CASE("Network: Resize hoisted before Concat, Reshape and Split (scales)", "[vk_backend][net][hoist]") {
  check_hoisted(Form::Scales);
}

TEST_CASE("Network: Resize hoisted before Concat, Reshape and Split (sizes)", "[vk_backend][net][hoist]") {
  check_hoisted(Form::Sizes);
}

TEST_CASE("Network: Resize hoisted, cases left intact", "[vk_backend][net][hoist][no_device]") {
  for (const Form form : {Form::Scales, Form::Sizes}) {
    // The Concat is also read elsewhere: its full-size output exists anyway.
    kirari::lower::Graph shared = build(warped(form, true, false));
    CHECK(vk::net::hoist_downscales(shared) == 0);
    // A Resize that enlarges: moving it up would make more copying.
    kirari::lower::Graph bigger = build(warped(form, false, true));
    CHECK(vk::net::hoist_downscales(bigger) == 0);
    // All inputs written in place by their producer: the Concat copies nothing.
    kirari::lower::Graph in_place = build(warped(form, false, false, true));
    CHECK(vk::net::hoist_downscales(in_place) == 0);
  }
}
