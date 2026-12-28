// The Conv of an enlarged image in one dispatch (net/conv_enlarge.h): what a 4 × 4 ConvTranspose with stride
// 2 becomes for it, when it is offered, and each setting against the interpreter: frames whose last group
// overlaps its neighbour or not, rows that no group fills, several images, an input activation. A device
// without 16 × 16 × 16 matrices (a CPU driver) runs the same shader with its products written out
// (KIRARI_MATRIX_EMULATED, modules of this executable).
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/net/conv_enlarge.h"
#include "gpu/vulkan/backend/net/conv_matrix.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/deduced.h"
#include "kirari_vk_backend_tests_spirv.h"
#include "lower/import.h"
#include "lower/ir.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::lower::OpKind;
using kirari::lower::test::attr_float;
using kirari::lower::test::attr_ints;
using kirari::lower::test::ModelBuilder;

namespace {

struct Enlarged {
  std::int64_t cin = 32;
  std::int64_t cout = 16;
  std::int64_t n = 1;
  std::int64_t h = 5;
  std::int64_t w = 21;
  bool leaky = false;      // a LeakyRelu that the Conv applies as it reads its input
  bool unshuffle = false;  // a SpaceToDepth reads the output
};

constexpr std::int64_t kInputs = 8;

// x → 1 × 1 → the ConvTranspose under test → a 1 × 1, the output; as a single Conv where whole says so.
kirari::lower::Graph enlarged(const Enlarged& layer, bool whole = true) {
  ModelBuilder m;
  m.input("x", {layer.n, kInputs, layer.h, layer.w}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w0", {layer.cin, kInputs, 1, 1}, true, 81);
  add_weight(m, "wt", {layer.cin, layer.cout, 4, 4}, true, 82, 0.2F);
  add_weight(m, "bt", {layer.cout}, true, 83);
  m.node("Conv", {"x", "w0"}, {"a"});
  std::string from = "a";
  if (layer.leaky) {
    m.node("LeakyRelu", {"a"}, {"l"}, {attr_float("alpha", 0.25F)});
    // Another reader of the raw values: the activation cannot go into the Conv that writes them.
    add_weight(m, "wr", {8, layer.cin, 1, 1}, true, 84);
    m.node("Conv", {"a", "wr"}, {"raw"}).output("raw", kirari::lower::onnx::kFloat16);
    from = "l";
  }
  m.node("ConvTranspose", {from, "wt", "bt"}, {"t"},
         {attr_ints("kernel_shape", {4, 4}), attr_ints("strides", {2, 2}), attr_ints("pads", {1, 1, 1, 1})});
  std::int64_t channels = layer.cout;
  std::string last = "t";
  if (layer.unshuffle) {
    m.node("SpaceToDepth", {"t"}, {"s"}, {kirari::lower::test::attr_int("blocksize", 2)});
    channels *= 4;
    last = "s";
  }
  add_weight(m, "w1", {8, channels, 1, 1}, true, 85);
  m.node("Conv", {last, "w1"}, {"y"}).output("y", kirari::lower::onnx::kFloat16);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(
      graph, {.transpose_conv_channels = 64, .transpose_phases = true, .transpose_whole = whole}));
  return graph;
}

// The Conv with its DepthToSpace; the number of nodes without one.
std::size_t enlarging(const kirari::lower::Graph& graph) {
  const auto it = std::ranges::find_if(graph.nodes, [](const kirari::lower::Node& n) {
    const auto* a = std::get_if<kirari::lower::ConvAttrs>(&n.attrs);
    return n.op == OpKind::Conv && a != nullptr && a->epilogue.space == 2;
  });
  return static_cast<std::size_t>(it - graph.nodes.begin());
}

vk::net::Target matrix_target() {
  return {.f16_storage = true,
          .f16_math = true,
          .matrix_units = true,
          .matrix_first = true,
          .matrix_f16_acc = true,
          .matrix_b_columns = true,
          .matrix_enlarge = true,
          .subgroup_size = 64,
          .subgroup_min = 32,
          .subgroup_max = 64,
          .max_shared_memory = 65536,
          .max_workgroup_invocations = 1024};
}

std::vector<vk::net::KernelChoice> offered(const kirari::lower::Graph& graph, const vk::net::Target& target) {
  std::vector<vk::net::KernelChoice> out;
  vk::net::detail::add_enlarge_candidates(graph, graph.nodes[enlarging(graph)], target, out);
  return out;
}

struct EnlargeRig {
  NetRig rig;
  bool as_shipped = false;  // the device has the matrices of the shipped modules
};

EnlargeRig enlarge_rig() {
  EnlargeRig r{.rig = make_net_rig()};
  vk::net::Target& t = r.rig.target;
  require_f16(r.rig);
  if (!t.f16_math) SKIP("no float16 compute on " << r.rig.context->caps().device_name);
  r.as_shipped = t.matrix_units && t.matrix_f16_acc && vk::net::detail::matrix_subgroup(t) == 32;
  if (!r.as_shipped) {
    t.matrix_units = t.matrix_f16_acc = true;
    t.subgroup_min = t.subgroup_max = 32;
  }
  t.matrix_enlarge = true;
  return r;
}

// The module under test replaced by the one that writes its products out: the cache keeps the first module
// loaded under a name.
void emulate(NetRig& rig, vk::net::Program& program) {
  for (vk::net::Dispatch& d : program.dispatches) {
    if (!d.shader.starts_with("net_conv_enlarge")) continue;
    d.subgroup = 0;
    const std::string_view twin =
        d.shader.ends_with("_acc16") ? "enlarge_acc16_emulated" : "enlarge_emulated";
    (void)require_value(rig.pipelines->get({.shader = d.shader,
                                            .constants = d.constants,
                                            .buffers = static_cast<std::uint32_t>(d.bindings.size()),
                                            .spirv = spirv::words(twin)}));
  }
}

void check_layer(EnlargeRig& r, const Enlarged& layer, const vk::net::KernelChoice& setting) {
  NetRig& rig = r.rig;
  INFO(layer.cin << " → " << layer.cout << ", " << layer.n << " × " << layer.h << " × " << layer.w << ": "
                 << setting.variant << " " << vk::net::tuning_text(setting));
  const kirari::lower::Graph graph = enlarged(layer);
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F16, {layer.n, kInputs, layer.h, layer.w}, 86)}};
  const std::vector<kirari::lower::Value> want = run_reference(graph, inputs);
  // Around the Conv under test, the direct kernels: a CPU driver has no matrices.
  vk::net::Target plain = rig.target;
  plain.matrix_units = plain.matrix_first = plain.matrix_f16_acc = plain.matrix_enlarge = false;
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, plain));
  choices[enlarging(graph)] = setting;
  vk::net::Program program = require_value(vk::net::lower(graph, choices, rig.target));
  CHECK(std::ranges::count_if(program.dispatches, [](const vk::net::Dispatch& d) {
          return d.shader.starts_with("net_conv_enlarge");
        }) == 1);
  if (!r.as_shipped) emulate(rig, program);
  // A CPU driver compiles each of these modules for seconds, at its first dispatch.
  const auto got = run_program(rig, graph, std::move(program), inputs, std::chrono::seconds(120));
  REQUIRE(got.size() == want.size());
  for (std::size_t i = 0; i < got.size(); ++i)
    require_close(got[i], want[i], setting.variant == "enlarge" ? kFp16 : kReducedSums, "output");
  release_pipelines(rig);
}

}  // namespace

TEST_CASE("Enlarging Conv: a ConvTranspose stays whole for it, and only for it",
          "[vk_backend][net][conv][enlarge][no_device]") {
  const kirari::lower::Graph whole = enlarged({.cin = 128, .cout = 128});
  REQUIRE(enlarging(whole) == 1);
  CHECK(whole.nodes.size() == 3);
  // Without it, a Conv per phase.
  CHECK(enlarging(enlarged({}, false)) == enlarged({}, false).nodes.size());
  // Channels that leave a matrix unfilled, or phases that the reader wants side by side.
  CHECK(enlarging(enlarged({.cout = 24})) == enlarged({.cout = 24}).nodes.size());
  CHECK(enlarging(enlarged({.unshuffle = true})) == enlarged({.unshuffle = true}).nodes.size());
}

TEST_CASE("Enlarging Conv: offered where it fits, and taken before the known kernels",
          "[vk_backend][net][conv][enlarge][no_device]") {
  const vk::net::Target target = matrix_target();
  const kirari::lower::Graph graph = enlarged({.cin = 128, .cout = 64});
  const auto all = offered(graph, target);
  REQUIRE(all.size() == 4);
  CHECK(all[0] == vk::net::KernelChoice{.variant = "enlarge", .tuning = {4, 1}});
  CHECK(all[1] == vk::net::KernelChoice{.variant = "enlarge_acc16", .tuning = {4, 1}});
  const auto known = require_value(vk::net::candidates(graph, enlarging(graph), target));
  CHECK(vk::net::recipe_choice(target, known.front(), known) == all[0]);
  // 192 channels: groups of four rows take 46 KiB, those of two 31.
  const kirari::lower::Graph wide = enlarged({.cin = 192, .cout = 128});
  vk::net::Target small = target;
  small.max_shared_memory = 32768;
  const auto two_rows = offered(wide, small);
  REQUIRE(two_rows.size() == 2);
  CHECK(two_rows[0].tuning.front() == 2);
  CHECK(vk::net::detail::enlarge_shared_bytes(192, 4) == 46656);
  small.max_workgroup_invocations = 128;
  CHECK(offered(wide, small).empty());
  CHECK(offered(enlarged({.w = 15}), target).empty());
  vk::net::Target other = target;
  other.matrix_enlarge = false;
  CHECK(offered(graph, other).empty());
}

TEST_CASE("Enlarging Conv: each setting follows the interpreter", "[vk_backend][net][conv][enlarge]") {
  EnlargeRig r = enlarge_rig();
  check_layer(r, {}, {.variant = "enlarge", .tuning = {4, 1}});
  check_layer(r, {.cin = 16, .cout = 32, .n = 2, .h = 4, .w = 16, .leaky = true},
              {.variant = "enlarge", .tuning = {2, 0}});
  check_layer(r, {.cout = 32, .h = 7, .w = 33}, {.variant = "enlarge_acc16", .tuning = {4, 1}});
}
