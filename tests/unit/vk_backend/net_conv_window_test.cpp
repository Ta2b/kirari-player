// The Convs that read a window of the input per group on matrices (net/conv_window.h): what a 4 × 4
// ConvTranspose with stride 2 becomes for them, when they are offered, and their settings against the
// interpreter: frames whose last group overlaps its neighbour or not, rows that no group fills, several
// images, windows in several parts of the channels, strides, activations, a residual. A device
// without 16 × 16 × 16 matrices (a CPU driver) runs the same shader with its products written out
// (KIRARI_MATRIX_EMULATED, modules of this executable).
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/conv_matrix.h"
#include "gpu/vulkan/backend/net/conv_window.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/autotune.h"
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
          .matrix_columns_held = true,
          .matrix_window = true,
          .subgroup_size = 64,
          .subgroup_min = 32,
          .subgroup_max = 64,
          .max_shared_memory = 65536,
          .max_workgroup_invocations = 1024};
}

std::vector<vk::net::KernelChoice> offered(const kirari::lower::Graph& graph, std::size_t node,
                                           const vk::net::Target& target) {
  std::vector<vk::net::KernelChoice> out;
  vk::net::detail::add_window_candidates(graph, graph.nodes[node], target, out);
  return out;
}

struct WindowRig {
  NetRig rig;
  bool as_shipped = false;  // the device has the matrices of the shipped modules
  std::uint32_t held = 1;   // Target::matrix_columns_held, or the products written out
};

WindowRig window_rig() {
  WindowRig r{.rig = make_net_rig()};
  vk::net::Target& t = r.rig.target;
  require_f16(r.rig);
  if (!t.f16_math) SKIP("no float16 compute on " << r.rig.context->caps().device_name);
  r.as_shipped = t.matrix_units && t.matrix_f16_acc && vk::net::detail::matrix_subgroup(t) == 32;
  if (!r.as_shipped) {
    t.matrix_units = t.matrix_f16_acc = true;
    t.subgroup_min = t.subgroup_max = 32;
  }
  if (r.as_shipped)
    r.held = vk::profile_device(*r.rig.context).matrix_columns == vk::MatrixColumns::Held ? 1 : 0;
  t.matrix_columns_held = r.held == 1;
  t.matrix_window = true;
  return r;
}

// The module under test replaced by the one that writes its products out: the cache keeps the first module
// loaded under a name.
void emulate(NetRig& rig, vk::net::Program& program) {
  for (vk::net::Dispatch& d : program.dispatches) {
    if (!d.shader.starts_with("net_conv_window")) continue;
    d.subgroup = 0;
    const std::string_view twin = d.shader.ends_with("_acc16") ? "window_acc16_emulated" : "window_emulated";
    (void)require_value(rig.pipelines->get({.shader = d.shader,
                                            .constants = d.constants,
                                            .buffers = static_cast<std::uint32_t>(d.bindings.size()),
                                            .spirv = spirv::words(twin)}));
  }
}

// The graph with the node under test in this setting, the others by the direct kernels: a CPU driver has no
// matrices.
void check_node(WindowRig& r, const kirari::lower::Graph& graph, std::size_t node,
                const vk::net::KernelChoice& setting) {
  NetRig& rig = r.rig;
  INFO(setting.variant << " " << vk::net::tuning_text(setting));
  const kirari::lower::Tensor& x = graph.tensors[graph.inputs[0]];
  const std::vector<kirari::lower::NamedValue> inputs{{"x", test_values(x.type, x.dims, 86)}};
  const std::vector<kirari::lower::Value> want = run_reference(graph, inputs);
  vk::net::Target plain = rig.target;
  plain.matrix_units = plain.matrix_first = plain.matrix_f16_acc = plain.matrix_window = false;
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, plain));
  choices[node] = setting;
  vk::net::Program program = require_value(vk::net::lower(graph, choices, rig.target));
  CHECK(std::ranges::count_if(program.dispatches, [](const vk::net::Dispatch& d) {
          return d.shader.starts_with("net_conv_window");
        }) == 1);
  if (!r.as_shipped) emulate(rig, program);
  // A CPU driver compiles each of these modules for seconds, at its first dispatch.
  const auto got = run_program(rig, graph, std::move(program), inputs, std::chrono::seconds(120));
  REQUIRE(got.size() == want.size());
  for (std::size_t i = 0; i < got.size(); ++i)
    require_close(got[i], want[i], setting.variant.ends_with("_acc16") ? kReducedSums : kFp16, "output");
  release_pipelines(rig);
}

void check_layer(WindowRig& r, const Enlarged& layer, const vk::net::KernelChoice& setting) {
  INFO(layer.cin << " → " << layer.cout << ", " << layer.n << " × " << layer.h << " × " << layer.w);
  const kirari::lower::Graph graph = enlarged(layer);
  check_node(r, graph, enlarging(graph), setting);
}

struct Windowed {
  std::int64_t cin = 32;
  std::int64_t cout = 32;
  std::int64_t n = 1;
  std::int64_t h = 9;
  std::int64_t w = 37;
  std::int64_t stride = 1;
  std::int64_t kernel = 3;
  std::string act;        // after the Conv
  bool residual = false;  // the input of a 1 × 1 beside it, added
};

// x → 1 × 1 → the Conv under test (node 1), its residual and activation → a 1 × 1, the output.
kirari::lower::Graph windowed(const Windowed& layer) {
  ModelBuilder m;
  m.input("x", {layer.n, kInputs, layer.h, layer.w}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w0", {layer.cin, kInputs, 1, 1}, true, 91);
  add_weight(m, "w", {layer.cout, layer.cin, layer.kernel, layer.kernel}, true, 92, 0.1F);
  add_weight(m, "b", {layer.cout}, true, 93);
  m.node("Conv", {"x", "w0"}, {"a"});
  const std::int64_t pad = layer.kernel / 2;
  m.node("Conv", {"a", "w", "b"}, {"c"},
         {attr_ints("strides", {layer.stride, layer.stride}), attr_ints("pads", {pad, pad, pad, pad})});
  std::string last = "c";
  if (layer.residual) {
    m.node("Add", {last, "a"}, {"r"});
    last = "r";
  }
  if (!layer.act.empty()) {
    if (layer.act == "LeakyRelu")
      m.node(layer.act, {last}, {"t"}, {attr_float("alpha", 0.25F)});
    else
      m.node(layer.act, {last}, {"t"});
    last = "t";
  }
  add_weight(m, "w1", {8, layer.cout, 1, 1}, true, 94);
  m.node("Conv", {last, "w1"}, {"y"}).output("y", kirari::lower::onnx::kFloat16);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

void check_window(WindowRig& r, const Windowed& layer, const vk::net::KernelChoice& setting) {
  INFO(layer.cin << " → " << layer.cout << ", " << layer.kernel << " × " << layer.kernel << " with stride "
                 << layer.stride << ", " << layer.n << " × " << layer.h << " × " << layer.w << " "
                 << layer.act);
  const kirari::lower::Graph graph = windowed(layer);
  REQUIRE(graph.nodes.size() == 3);
  check_node(r, graph, 1, setting);
}

}  // namespace

TEST_CASE("Enlarging Conv: a ConvTranspose stays whole for it, and only for it",
          "[vk_backend][net][conv][window][no_device]") {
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
          "[vk_backend][net][conv][window][no_device]") {
  const vk::net::Target target = matrix_target();
  const kirari::lower::Graph graph = enlarged({.cin = 128, .cout = 64});
  const auto all = offered(graph, enlarging(graph), target);
  REQUIRE(all.size() == 16);
  CHECK(all[0] == vk::net::KernelChoice{.variant = "enlarge_acc16", .tuning = {4, 32, 1, 1}});
  CHECK(all[1] == vk::net::KernelChoice{.variant = "enlarge", .tuning = {4, 32, 1, 1}});
  const auto known = require_value(vk::net::candidates(graph, enlarging(graph), target));
  CHECK(vk::net::recipe_choice(target, known.front(), known) == all[0]);
  // The window of 128 channels takes 31 KiB in groups of four rows, 21 in those of two.
  const auto shape = vk::net::detail::window_shape(graph, graph.nodes[enlarging(graph)], target);
  REQUIRE(shape);
  CHECK(shape->shared_bytes(4, 128) == 31104);
  CHECK(shape->shared_bytes(4, 32) == 8640);
  vk::net::Target small = target;
  small.max_shared_memory = 22000;
  CHECK(offered(graph, enlarging(graph), small).size() == 14);
  small.max_workgroup_invocations = 64;
  CHECK(offered(graph, enlarging(graph), small).empty());
  const kirari::lower::Graph narrow = enlarged({.w = 15});
  CHECK(offered(narrow, enlarging(narrow), target).empty());
  vk::net::Target other = target;
  other.matrix_window = false;
  CHECK(offered(graph, enlarging(graph), other).empty());
}

TEST_CASE("Conv by windows: a challenger of the known kernels, for the shapes that it computes",
          "[vk_backend][net][conv][window][no_device]") {
  const vk::net::Target target = matrix_target();
  const kirari::lower::Graph wide = windowed({.cin = 384, .cout = 192, .stride = 1});
  const auto all = offered(wide, 1, target);
  REQUIRE_FALSE(all.empty());
  const vk::net::KernelChoice first{.variant = "window_acc16", .tuning = {4, 32, 1, 1}};
  CHECK(all[0] == first);
  const auto known = require_value(vk::net::candidates(wide, 1, target));
  CHECK_FALSE(vk::net::recipe_choice(target, known.front(), known).variant.starts_with("window"));
  const auto tried = [&](bool strict) {
    return vk::net::challengers(target, known, std::uint64_t{1} << 30, strict);
  };
  CHECK(std::ranges::contains(tried(false), first));
  CHECK(std::ranges::contains(tried(true),
                              vk::net::KernelChoice{.variant = "window", .tuning = {4, 32, 1, 1}}));
  // The first blocks of RIFE 4.25 at 1080p, on a card of 64 units: 36 groups, or 144 of a quarter of the
  // channels; a wider image fills the card with whole groups.
  vk::net::Target card = target;
  card.compute_units = 64;
  CHECK(offered(windowed({.cin = 192, .cout = 192, .h = 34, .w = 60}), 1, card)[0].tuning ==
        std::vector<std::uint32_t>{4, 32, 1, 4});
  CHECK(offered(windowed({.cin = 96, .cout = 96, .h = 68, .w = 120}), 1, card)[0].tuning ==
        std::vector<std::uint32_t>{4, 32, 1, 1});
  CHECK_FALSE(offered(windowed({.stride = 2, .kernel = 5}), 1, target).empty());
  CHECK(offered(windowed({.cout = 24}), 1, target).empty());
  CHECK(offered(windowed({.stride = 3}), 1, target).empty());
  CHECK(offered(windowed({.kernel = 1}), 1, target).empty());
}

TEST_CASE("Enlarging Conv: each setting follows the interpreter", "[vk_backend][net][conv][window]") {
  WindowRig r = window_rig();
  check_layer(r, {}, {.variant = "enlarge", .tuning = {4, 32, r.held, 1}});
  check_layer(r, {.cin = 16, .cout = 32, .n = 2, .h = 4, .w = 16, .leaky = true},
              {.variant = "enlarge", .tuning = {2, 16, 0, 1}});
  check_layer(r, {.cout = 32, .h = 7, .w = 33}, {.variant = "enlarge_acc16", .tuning = {4, 16, r.held, 1}});
}

TEST_CASE("Conv by windows: each setting follows the interpreter", "[vk_backend][net][conv][window]") {
  WindowRig r = window_rig();
  check_window(r, {}, {.variant = "window", .tuning = {8, 32, r.held, 1}});
  check_window(r, {.cin = 48, .n = 2, .h = 10, .w = 33, .stride = 2, .act = "LeakyRelu"},
               {.variant = "window", .tuning = {4, 16, 0, 1}});
  check_window(r, {.cin = 64, .cout = 16, .h = 8, .w = 16, .act = "Relu"},
               {.variant = "window_acc16", .tuning = {4, 32, r.held, 1}});
  // Groups that share the output channels, over two images.
  check_window(r, {.n = 2, .h = 5, .w = 20, .act = "LeakyRelu", .residual = true},
               {.variant = "window", .tuning = {4, 32, r.held, 2}});
  check_window(r, {.w = 20, .kernel = 5, .act = "LeakyRelu", .residual = true},
               {.variant = "window", .tuning = {4, 32, r.held, 1}});
}

// On request only: the kernels of each shape of GridNet's layers that a window suits, at the sizes of a 1080p
// source (its features at a quarter), timed alone with their weights.
TEST_CASE("Bench: windows against the other matrix kernels on GridNet's layers", "[.window_bench]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  vk::DeviceProfile profile = vk::profile_device(*rig.context);
  if (!vk::take_matrix_wino(profile)) SKIP("not offered on " << rig.context->caps().device_name);
  vk::net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {},
                           {.warmup = 24, .passes = 7, .repeats = 1}, {});
  const auto bench = [&](const kirari::lower::Graph& graph, std::size_t node, const std::string& title) {
    std::cout << "\n== " << title << ", " << rig.context->caps().device_name << " ==\n";
    const auto known = require_value(vk::net::default_choices(graph, profile.target))[node];
    for (const vk::net::KernelChoice& c : require_value(vk::net::candidates(graph, node, profile.target))) {
      const bool tried = c.variant.starts_with("window") || c.variant.starts_with("enlarge") ||
                         c.variant.starts_with("matrix_wino");
      if (!tried && !(c == known)) continue;
      const vk::net::Measured m = require_value(tuner.measure(graph, node, c));
      std::cout << std::format("{:<20} {:<18} {:>9.1f} ± {:.1f} µs{}\n", c.variant, vk::net::tuning_text(c),
                               m.median_us, m.spread_us, c == known ? "  (chosen)" : "")
                << std::flush;
    }
  };
  for (const Windowed& s : {Windowed{.cin = 128, .cout = 64, .h = 544, .w = 960},
                            Windowed{.cin = 256, .cout = 128, .h = 272, .w = 480},
                            Windowed{.cin = 384, .cout = 192, .h = 136, .w = 240},
                            Windowed{.cin = 64, .cout = 128, .h = 544, .w = 960, .stride = 2},
                            Windowed{.cin = 128, .cout = 192, .h = 272, .w = 480, .stride = 2}})
    bench(windowed(s), 1, std::format("{} → {}, stride {}, {} × {}", s.cin, s.cout, s.stride, s.h, s.w));
  for (const Enlarged& s : {Enlarged{.cin = 192, .cout = 128, .h = 136, .w = 240},
                            Enlarged{.cin = 128, .cout = 64, .h = 272, .w = 480}}) {
    const kirari::lower::Graph graph = enlarged(s);
    bench(graph, enlarging(graph), std::format("{} → {}, enlarged, {} × {}", s.cin, s.cout, s.h, s.w));
  }
}

#include <fstream>
#include <sstream>
// Lab: the settings of a file, "cin cout h w stride variant a,b,c".
TEST_CASE("Lab: settings of a file", "[.lab_file]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  vk::DeviceProfile profile = vk::profile_device(*rig.context);
  if (std::getenv("KIRARI_AB_M") == nullptr)
    profile.target.matrix_units = profile.target.matrix_first = profile.target.matrix_f16_acc = false;
  const bool kept_only = std::getenv("KIRARI_AB_HELD_ONLY") != nullptr;
  if (kept_only) profile.target.resident = profile.target.lane_wino = true;
  vk::net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {},
                           {.warmup = 24, .passes = 7, .repeats = 1}, {});
  std::ifstream file(std::getenv("KIRARI_AB_L"));
  std::string line;
  while (std::getline(file, line)) {
    std::istringstream in(line);
    Windowed w{.act = "LeakyRelu", .residual = false};
    vk::net::KernelChoice c;
    std::string list;
    if (!(in >> w.cin >> w.cout >> w.h >> w.w >> w.stride >> c.variant >> list)) continue;
    std::istringstream values(list);
    for (std::string v; std::getline(values, v, ',');)
      c.tuning.push_back(static_cast<std::uint32_t>(std::stoul(v)));
    const auto graph = windowed(w);
    if (c.tuning.size() == 1) {
      std::cout << "# " << line << "\n";
      for (const vk::net::KernelChoice& k : require_value(vk::net::candidates(graph, 1, profile.target)))
      {
        const std::string text = vk::net::tuning_text(k);
        const bool kept = k.variant.starts_with("held") || k.variant.starts_with("resident") ||
                          k.variant.starts_with("lane") || k.variant.starts_with("wino_");
        const bool known = (k.variant == "tiled" && text == "8,64,1,0,1") || (k.variant == "direct_f16p" && text == "4,64");
        if (kept_only && !kept && !known) continue;
        const auto m = tuner.measure(graph, 1, k);
        std::cout << std::format("  {:<28} {:<22} {}\n", k.variant, vk::net::tuning_text(k),
                                 m ? std::format("{:9.1f} ± {:.1f}", m->median_us, m->spread_us) : "refused")
                  << std::flush;
      }
      continue;
    }
    const auto m = tuner.measure(graph, 1, c);
    std::cout << std::format("{:<60} {}\n", line,
                             m ? std::format("{:9.1f} ± {:.1f}", m->median_us, m->spread_us) : "refused")
              << std::flush;
  }
}
