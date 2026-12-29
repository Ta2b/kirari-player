// The separable layers in one launch (net/conv_separable.h): two of them in a row give back the interpreter
// at every width, whatever the groups and the images, and what is not such a layer keeps its two launches. A
// device without 16 × 16 × 16 matrices (a CPU driver) runs the same shader with its products written out.
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/conv_separable.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/matrix_form.h"
#include "gpu/vulkan/backend/tune/gate.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::lower::test::attr_float;
using kirari::lower::test::attr_int;
using kirari::lower::test::attr_ints;
using kirari::lower::test::ModelBuilder;

namespace {

constexpr std::int64_t kInputs = 5;

// What sets a pair of layers apart from the separable layer of the kernel.
enum class Apart : std::uint8_t { Nothing, OtherResidual, NoResidual, Relu, ReadTwice };

struct Maps {
  std::int64_t n = 1;
  std::int64_t channels = 16;
  std::int64_t h = 8;
  std::int64_t w = 8;
};

// A 1 × 1 up to the channels, two separable layers (the second one without the bias of its 3 × 3), a 1 × 1 as
// output.
kirari::lower::Graph separable_graph(const Maps& s, Apart apart = Apart::Nothing) {
  ModelBuilder m;
  m.input("x", {s.n, kInputs, s.h, s.w}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w0", {s.channels, kInputs, 1, 1}, true, 31, 0.6F);
  m.node("Conv", {"x", "w0"}, {"c0"}).node("LeakyRelu", {"c0"}, {"r0"}, {attr_float("alpha", 0.2F)});
  const auto same = attr_ints("pads", {1, 1, 1, 1});
  const auto group = attr_int("group", s.channels);
  std::string before = "r0";
  for (int k = 0; k < 2; ++k) {
    const auto name = [k](std::string_view what) { return std::string(what) + std::to_string(k); };
    const std::size_t seed = 40 + (static_cast<std::size_t>(k) * 10);
    add_weight(m, name("wd"), {s.channels, 1, 3, 3}, true, seed, 0.4F);
    add_weight(m, name("bd"), {s.channels}, true, seed + 1);
    add_weight(m, name("wp"), {s.channels, s.channels, 1, 1}, true, seed + 2, 0.15F);
    add_weight(m, name("bp"), {s.channels}, true, seed + 3);
    if (k == 0)
      m.node("Conv", {before, name("wd"), name("bd")}, {name("d")}, {same, group});
    else
      m.node("Conv", {before, name("wd")}, {name("d")}, {same, group});
    m.node("Conv", {name("d"), name("wp"), name("bp")}, {name("p")});
    const bool odd = k == 1 && apart != Apart::Nothing;
    std::string sum = name("p");
    if (!odd || apart != Apart::NoResidual) {
      m.node("Add", {name("p"), odd && apart == Apart::OtherResidual ? "r0" : before}, {name("s")});
      sum = name("s");
    }
    if (odd && apart == Apart::Relu)
      m.node("Tanh", {sum}, {name("y")});
    else
      m.node("LeakyRelu", {sum}, {name("y")}, {attr_float("alpha", 0.2F)});
    before = name("y");
  }
  if (apart == Apart::ReadTwice) {
    m.node("Add", {"y1", "d1"}, {"both"});
    before = "both";
  }
  add_weight(m, "w9", {7, s.channels, 1, 1}, true, 90, 0.3F);
  m.node("Conv", {before, "w9"}, {"y"});
  m.output("y", kirari::lower::onnx::kFloat16);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

// The choices of the device, the per-channel layers by runs and the ones after them in `kernel`.
std::vector<vk::net::KernelChoice> choices_of(const kirari::lower::Graph& graph,
                                              const vk::net::Target& target,
                                              std::string_view kernel = "coopmat_acc16") {
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, target));
  for (std::size_t k = 0; k + 1 < graph.nodes.size(); ++k)
    if (choices[k].variant == "depthwise_run")
      choices[k + 1] = {.variant = std::string(kernel), .tuning = {}};
  return choices;
}

std::ptrdiff_t separable_launches(const vk::net::Program& program) {
  return std::ranges::count_if(program.dispatches, [](const vk::net::Dispatch& d) {
    return d.shader.starts_with("net_conv_separable") || d.shader.starts_with("net_conv_held_separable");
  });
}

// Without cooperative matrices, for the other layers; the separable ones run in the form.
// columns: the kernel of RADV's lanes instead of that of NVIDIA's.
vk::net::Target target_of(const NetRig& rig, vk::net::MatrixForm form, bool columns) {
  vk::net::Target target = target_in(rig, form);
  target.matrix_lanes = !columns;
  target.matrix_wino = target.matrix_columns_held = columns;
  return target;
}

}  // namespace

TEST_CASE("Separable layer: one launch gives back the interpreter", "[vk_backend][net][conv][separable]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  if (!rig.target.f16_math || !rig.context->caps().enabled.buffer_device_address)
    SKIP("no float16 compute or buffer addresses on " << rig.context->caps().device_name);
  struct Case {
    Maps shape;
    std::uint32_t units;  // eight groups each
  };
  const std::vector<Case> cases{
      {{.n = 2, .channels = 16, .h = 9, .w = 37}, 1}, {{.n = 1, .channels = 32, .h = 23, .w = 16}, 3},
      {{.n = 3, .channels = 48, .h = 5, .w = 50}, 2}, {{.n = 1, .channels = 64, .h = 14, .w = 33}, 1},
      {{.n = 2, .channels = 48, .h = 1, .w = 1}, 5},  {{.n = 1, .channels = 64, .h = 3, .w = 15}, 40}};
  const vk::net::Target device = vk::profile_device(*rig.context).target;
  std::vector<std::pair<vk::net::MatrixForm, bool>> spreads;
  for (const vk::net::MatrixForm form : matrix_forms(rig)) {
    spreads.emplace_back(form, false);
    if (form != vk::net::MatrixForm::ByEight) spreads.emplace_back(form, true);
  }
  for (const Case& c : cases) {
    const kirari::lower::Graph graph = separable_graph(c.shape);
    const std::vector<kirari::lower::NamedValue> inputs{
        {"x", test_values(kirari::lower::DataType::F16, {c.shape.n, kInputs, c.shape.h, c.shape.w}, 97)}};
    const std::vector<kirari::lower::Value> want = run_reference(graph, inputs);
    for (const auto& [form, columns] : spreads) {
      if (form != vk::net::MatrixForm::Emulated &&
          !(columns ? device.matrix_columns_held : device.matrix_lanes))
        continue;
      vk::net::Target target = target_of(rig, form, columns);
      target.compute_units = c.units;
      INFO(c.shape.n << " × " << c.shape.channels << " × " << c.shape.h << " × " << c.shape.w << ", "
                     << c.units << " units, " << form_name(form)
                     << (columns ? ", by columns" : ", by lanes"));
      vk::net::Program program = require_value(vk::net::lower(graph, choices_of(graph, target), target));
      CHECK(separable_launches(program) == 2);
      const auto got = run_program(rig, graph, std::move(program), inputs, std::chrono::seconds(120));
      REQUIRE(got.size() == want.size());
      require_close(got[0], want[0], kReducedSums, "output");
    }
  }
}

TEST_CASE("Separable layer without matrices: one launch gives back the interpreter",
          "[vk_backend][net][conv][separable]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  if (!rig.target.f16_math || !rig.context->caps().enabled.buffer_device_address)
    SKIP("no float16 compute or buffer addresses on " << rig.context->caps().device_name);
  vk::net::Target target = rig.target;
  target.matrix_units = target.matrix_lanes = false;
  target.resident = target.nvidia_tiles = true;
  if (!vk::net::detail::held_separable(target))
    SKIP("groups too small on " << rig.context->caps().device_name);
  for (const Maps shape :
       {Maps{.n = 2, .channels = 16, .h = 9, .w = 37}, Maps{.n = 1, .channels = 32, .h = 23, .w = 16},
        Maps{.n = 3, .channels = 48, .h = 5, .w = 50}, Maps{.n = 1, .channels = 64, .h = 14, .w = 33},
        Maps{.n = 2, .channels = 48, .h = 1, .w = 1}}) {
    const kirari::lower::Graph graph = separable_graph(shape);
    const std::vector<kirari::lower::NamedValue> inputs{
        {"x", test_values(kirari::lower::DataType::F16, {shape.n, kInputs, shape.h, shape.w}, 97)}};
    const std::vector<kirari::lower::Value> want = run_reference(graph, inputs);
    for (const std::uint32_t units : {1U, 3U, 40U}) {
      target.compute_units = units;
      INFO(shape.n << " × " << shape.channels << " × " << shape.h << " × " << shape.w << ", " << units
                   << " units");
      vk::net::Program program =
          require_value(vk::net::lower(graph, choices_of(graph, target, "resident_f16p"), target));
      CHECK(separable_launches(program) == 2);
      const auto got = run_program(rig, graph, std::move(program), inputs, std::chrono::seconds(120));
      REQUIRE(got.size() == want.size());
      require_close(got[0], want[0], kReducedSums, "output");
    }
  }
}

TEST_CASE("Separable layer: what is not one keeps its two launches",
          "[vk_backend][net][conv][separable][no_device]") {
  const vk::net::Target target{.f16_storage = true, .f16_math = true, .matrix_lanes = true};
  // How many of the per-channel layers begin a layer that one launch computes.
  const auto found = [](const kirari::lower::Graph& graph, const vk::net::Target& on) {
    std::size_t count = 0;
    for (std::size_t k = 0; k < graph.nodes.size(); ++k)
      if (vk::net::detail::separable_end(graph, k, on, {}) == k + 1) ++count;
    return count;
  };
  const Maps shape{.n = 1, .channels = 48, .h = 12, .w = 20};
  const kirari::lower::Graph graph = separable_graph(shape);
  CHECK(found(graph, target) == 2);
  for (const Apart apart : {Apart::OtherResidual, Apart::NoResidual, Apart::Relu, Apart::ReadTwice}) {
    INFO("apart: " << static_cast<int>(apart));
    CHECK(found(separable_graph(shape, apart), target) == 1);
  }
  // A card whose matrices are spread otherwise; more channels than the registers hold.
  vk::net::Target elsewhere = target;
  elsewhere.matrix_lanes = false;
  CHECK(found(graph, elsewhere) == 0);
  elsewhere.matrix_wino = elsewhere.matrix_columns_held = true;
  CHECK(found(graph, elsewhere) == 2);
  elsewhere.matrix_wino = false;
  // Without matrices, NVIDIA's cards whose groups are large enough.
  elsewhere.resident = elsewhere.nvidia_tiles = true;
  elsewhere.max_shared_memory = 32'768;
  elsewhere.max_workgroup_invocations = 1024;
  CHECK(found(graph, elsewhere) == 2);
  elsewhere.matrix_units = true;
  CHECK(found(graph, elsewhere) == 0);
  CHECK(found(separable_graph({.n = 1, .channels = 80, .h = 6, .w = 6}), target) == 0);
}

TEST_CASE("Separable layer: one launch only where its float16 sums are accepted",
          "[vk_backend][net][conv][separable][no_device]") {
  const vk::net::Target target{.f16_storage = true, .f16_math = true, .matrix_lanes = true};
  const kirari::lower::Graph graph = separable_graph({.n = 1, .channels = 32, .h = 12, .w = 20});
  const auto launches = [&](const std::vector<vk::net::KernelChoice>& choices) {
    std::size_t count = 0;
    for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
      const auto end = vk::net::detail::separable_end(graph, k, target, {});
      if (end && vk::net::detail::separable_sums(choices[*end])) ++count;
    }
    return count;
  };
  // Float sums on matrices, what the gate falls back to, the reference kernels: two launches.
  CHECK(launches(choices_of(graph, target, "matrix_resident_acc16")) == 2);
  const std::vector<vk::net::KernelChoice> floats = choices_of(graph, target, "coopmat");
  CHECK(launches(floats) == 0);
  CHECK(launches(require_value(vk::net::reference_choices(graph, target))) == 0);

  // A build whose gate accepts them gives the layers the form that has them, where it is offered.
  const vk::net::KernelChoice half{.variant = "coopmat_acc16", .tuning = {2, 4}};
  std::vector<std::vector<vk::net::KernelChoice>> options;
  for (const vk::net::KernelChoice& c : floats) options.push_back({c});
  std::vector<vk::net::KernelChoice> choices = floats;
  vk::net::detail::end_separable_layers(graph, target, options, choices);
  CHECK(choices == floats);
  for (std::vector<vk::net::KernelChoice>& of_node : options) of_node.push_back(half);
  vk::net::detail::end_separable_layers(graph, target, options, choices);
  CHECK(launches(choices) == 2);
  CHECK(std::ranges::count(choices, half) == 2);
}
