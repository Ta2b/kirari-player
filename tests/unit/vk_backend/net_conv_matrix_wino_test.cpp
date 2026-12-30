// The 3 × 3 Convs through Winograd F(4×4) on cooperative matrices (net/conv_matrix_wino.h): offered under
// Target::matrix_wino only, behind the direct kernel; lowered with their constants, their grid and their
// subgroup required; each setting gives back the interpreter: channels that fill their tiles or not, each
// epilogue, frames that no group fills, several images. A device without 16 × 16 × 16 matrices (a CPU driver)
// runs the same shader with its products written out (KIRARI_MATRIX_EMULATED, modules of this executable).
// The blocks of SPAN by bands of rows, whose tensors stay in rings (net/waves.h), against the interpreter
// too.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "../lower/onnx_builder.h"
#include "conv_layer.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/conv_ends.h"
#include "gpu/vulkan/backend/net/conv_matrix.h"
#include "gpu/vulkan/backend/net/conv_matrix_wino.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/two_nodes.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/backend/tune/gate.h"
#include "gpu/vulkan/backend/tune/query.h"
#include "kirari_vk_backend_tests_spirv.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "relay_rig.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::RefusalCode;

namespace {

// A card with matrices, without a GPU: RDNA 4, or a GeForce RTX.
vk::net::Target matrix_target(bool amd = true) {
  return {.f16_storage = true,
          .f16_math = true,
          .matrix_units = true,
          .matrix_first = true,
          .matrix_f16_acc = true,
          .matrix_wino = true,
          .matrix_float_pace = amd,
          .matrix_columns_held = amd,
          .subgroup_size = 64,
          .subgroup_min = 32,
          .subgroup_max = 64,
          .max_shared_memory = 65536,
          .max_workgroup_invocations = 1024};
}

std::vector<vk::net::KernelChoice> wino_candidates(const Layer& layer, const vk::net::Target& target) {
  const kirari::lower::Graph graph = conv_layer(layer);
  std::vector<vk::net::KernelChoice> out =
      require_value(vk::net::candidates(graph, tested_node(graph), target));
  std::erase_if(out, [](const vk::net::KernelChoice& c) { return !c.variant.starts_with("matrix_wino"); });
  return out;
}

struct WinoRig {
  NetRig rig;
  bool as_shipped = false;  // the device has the matrices of the shipped modules
  std::uint32_t held = 1;   // Target::matrix_columns_held, or the products written out
};

WinoRig wino_rig() {
  WinoRig w{.rig = make_net_rig()};
  vk::net::Target& t = w.rig.target;
  require_f16(w.rig);
  if (!t.f16_math) SKIP("no float16 compute on " << w.rig.context->caps().device_name);
  w.as_shipped = t.matrix_units && t.matrix_f16_acc && vk::net::detail::matrix_subgroup(t) == 32;
  if (!w.as_shipped) {
    t.matrix_units = t.matrix_f16_acc = true;
    t.subgroup_min = t.subgroup_max = 32;
  }
  if (w.as_shipped)
    w.held = vk::profile_device(*w.rig.context).matrix_columns == vk::MatrixColumns::Held ? 1 : 0;
  t.matrix_columns_held = w.held == 1;
  t.matrix_wino = true;
  return w;
}

// The modules of the program replaced by those that write their products out: the cache keeps the first
// module loaded under a name.
void emulate(NetRig& rig, vk::net::Program& program) {
  for (vk::net::Dispatch& d : program.dispatches) {
    const bool ends = d.shader.starts_with("net_conv_ends_columns");
    if (!ends && !d.shader.starts_with("net_conv_matrix_wino")) continue;
    d.subgroup = 0;
    const std::string twin = ends                           ? d.shader + "_emulated"
                             : d.shader.ends_with("_acc16") ? "matrix_wino_acc16_emulated"
                                                            : "matrix_wino_emulated";
    (void)require_value(rig.pipelines->get({.shader = d.shader,
                                            .constants = d.constants,
                                            .buffers = static_cast<std::uint32_t>(d.bindings.size()),
                                            .push_bytes = static_cast<std::uint32_t>(d.push.size() * 4),
                                            .spirv = spirv::words(twin)}));
  }
}

// The dispatches that compute SPAN's gate (constant 36) in the epilogue of their Conv.
std::ptrdiff_t fused_gates(const vk::net::Program& program) {
  return std::ranges::count_if(program.dispatches, [](const vk::net::Dispatch& d) {
    return d.shader.starts_with("net_conv_matrix_wino") && d.constants[36] == 1U;
  });
}

// The layers of a graph that run in waves, with their kernel for them (tune/wave_choice.h); around, the
// direct ones.
std::vector<vk::net::KernelChoice> wave_choices(const kirari::lower::Graph& graph,
                                                const vk::net::Target& target) {
  vk::net::Target plain = target;
  plain.matrix_units = plain.matrix_first = plain.matrix_f16_acc = plain.matrix_wino = false;
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, plain));
  for (std::size_t n = 0; n < choices.size(); ++n)
    if (auto wino = vk::net::detail::matrix_wino_in_waves(graph, graph.nodes[n], target))
      choices[n] = std::move(*wino);
  kirari::lower::GraphIndex nodes(graph);
  for (std::size_t n = 0; n < choices.size(); ++n)
    if (auto two = vk::net::detail::two_nodes(graph, nodes, n, target)) choices[n] = std::move(two->choice);
  return choices;
}

// The settings, against the interpreter.
void check_layer(WinoRig& w, const Layer& layer, std::span<const vk::net::KernelChoice> settings) {
  NetRig& rig = w.rig;
  const kirari::lower::Graph graph = conv_layer(layer);
  const std::size_t node = tested_node(graph);
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F16, {layer.n, kLayerInputs, layer.h, layer.w}, 67)}};
  const std::vector<kirari::lower::Value> want = run_reference(graph, inputs);
  // Around the Conv under test, the direct kernels: a CPU driver has no matrices.
  vk::net::Target plain = rig.target;
  plain.matrix_units = plain.matrix_first = plain.matrix_f16_acc = plain.matrix_wino = false;
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, plain));
  for (const vk::net::KernelChoice& setting : settings) {
    INFO(layer.cin << " → " << layer.cout << ", end " << static_cast<int>(layer.end) << ", " << layer.n
                   << " × " << layer.h << " × " << layer.w << ": " << setting.variant << " "
                   << vk::net::tuning_text(setting));
    choices[node] = setting;
    vk::net::Program program = require_value(vk::net::lower(graph, choices, rig.target));
    CHECK(fused_gates(program) == (layer.end == End::Block || layer.end == End::BlockCat ? 1 : 0));
    if (!w.as_shipped) emulate(rig, program);
    // A CPU driver compiles each of these modules for seconds, at its first dispatch.
    const auto got = run_program(rig, graph, std::move(program), inputs, std::chrono::seconds(120));
    REQUIRE(got.size() == want.size());
    require_close(got[0], want[0], setting.variant == "matrix_wino" ? kFp16 : kReducedSums, "output");
  }
  release_pipelines(rig);
}

// Float sums, one tile with the sums taken in the registers and the other through shared memory. Where the
// lanes of the device are not known to hold them so, only the latter.
void check_layers(std::initializer_list<Layer> layers) {
  WinoRig w = wino_rig();
  const std::array<vk::net::KernelChoice, 2> settings{{{.variant = "matrix_wino", .tuning = {4, 1, w.held}},
                                                       {.variant = "matrix_wino", .tuning = {2, 2, 0}}}};
  for (const Layer& layer : layers) check_layer(w, layer, settings);
}

}  // namespace

TEST_CASE("Matrix Winograd: never offered without Target::matrix_wino, behind the known kernels with it",
          "[vk_backend][net][conv][matrix_wino][no_device]") {
  const Layer layer{.cin = 64, .cout = 64, .h = 540, .w = 960};
  vk::net::Target target = matrix_target();
  const std::vector<vk::net::KernelChoice> offered = wino_candidates(layer, target);
  REQUIRE(offered.size() == 6U);
  CHECK(offered.front() == vk::net::KernelChoice{.variant = "matrix_wino", .tuning = {4, 1, 1}});
  CHECK(offered[1] == vk::net::KernelChoice{.variant = "matrix_wino_acc16", .tuning = {4, 1, 1}});
  const kirari::lower::Graph graph = conv_layer(layer);
  CHECK_FALSE(require_value(vk::net::candidates(graph, tested_node(graph), target))
                  .front()
                  .variant.starts_with("matrix_wino"));
  // Another card: float16 sums first, which go through shared memory; without float16 sums.
  CHECK(wino_candidates(layer, matrix_target(false)).front() ==
        vk::net::KernelChoice{.variant = "matrix_wino_acc16", .tuning = {4, 1, 0}});
  target.matrix_f16_acc = false;
  CHECK(std::ranges::all_of(wino_candidates(layer, target),
                            [](const auto& c) { return c.variant == "matrix_wino"; }));
  target.matrix_wino = false;
  CHECK(wino_candidates(layer, target).empty());
  // Without matrices, or without subgroups of 32.
  target = matrix_target();
  target.matrix_units = false;
  CHECK(wino_candidates(layer, target).empty());
  target = matrix_target();
  target.subgroup_min = 64;
  CHECK(wino_candidates(layer, target).empty());
}

TEST_CASE("Matrix Winograd: the layers it takes, within the limits of the card",
          "[vk_backend][net][conv][matrix_wino][no_device]") {
  const auto tiles = [](const Layer& layer, const vk::net::Target& target) {
    std::vector<std::array<std::uint32_t, 2>> out;
    for (const vk::net::KernelChoice& c : wino_candidates(layer, target))
      if (c.variant == "matrix_wino") out.push_back({c.tuning[0], c.tuning[1]});
    return out;
  };
  using Tiles = std::vector<std::array<std::uint32_t, 2>>;
  // 32 KB of shared memory (AMD under Windows): 18 KB for four columns at 96 channels, one row point at a
  // time, and 36 at 192. Beyond 32 KB, a tile of two columns goes first. A layer with twice as many inputs as
  // outputs needs no more than one with as many.
  vk::net::Target target = matrix_target();
  target.max_shared_memory = 32768;
  CHECK(tiles({.cin = 64, .cout = 64}, target) == Tiles{{4, 1}, {2, 2}, {2, 1}});
  CHECK(tiles({.cin = 96, .cout = 96}, target) == Tiles{{4, 1}, {2, 1}});
  CHECK(tiles({.cin = 192, .cout = 192}, target) == Tiles{{2, 1}});
  CHECK(tiles({.cin = 192, .cout = 192}, matrix_target()) == Tiles{{2, 1}, {4, 1}});
  CHECK(tiles({.cin = 384, .cout = 192}, matrix_target()) == Tiles{{2, 1}, {4, 1}});
  // Two row points at a time where the lanes do not hold whole columns: 72 KB.
  CHECK(tiles({.cin = 192, .cout = 192}, matrix_target(false)) == Tiles{{2, 1}});
  target.max_workgroup_invocations = 96;
  CHECK(tiles({.cin = 48, .cout = 48}, target) == Tiles{{4, 1}, {2, 2}, {2, 1}});
  CHECK(tiles({.cin = 64, .cout = 64}, target).empty());
  // Neither another window nor SPAN's gate.
  CHECK(tiles({.cin = 64, .cout = 64, .kh = 1, .kw = 1}, matrix_target()).empty());
  CHECK(tiles({.cin = 64, .cout = 64, .end = End::Gate}, matrix_target()).empty());
}

TEST_CASE("Matrix Winograd: the groups of a small image share the output channels",
          "[vk_backend][net][conv][matrix_wino][no_device]") {
  const auto first = [](const Layer& layer, std::uint32_t units) {
    vk::net::Target target = matrix_target();
    target.compute_units = units;
    return wino_candidates(layer, target).front().tuning;
  };
  using Tuning = std::vector<std::uint32_t>;
  // The blocks of RIFE 4.25 at 1080p on the 64 units of an R9700: 9, 9, 34 then 136 groups of every channel.
  CHECK(first({.cin = 192, .cout = 192, .end = End::Residual, .h = 34, .w = 60}, 64) == Tuning{4, 1, 1, 3});
  CHECK(first({.cin = 128, .cout = 128, .end = End::Residual, .h = 34, .w = 60}, 64) == Tuning{4, 1, 1, 2});
  CHECK(first({.cin = 96, .cout = 96, .end = End::Residual, .h = 68, .w = 120}, 64) == Tuning{4, 1, 1});
  CHECK(first({.cin = 64, .cout = 64, .end = End::Residual, .h = 136, .w = 240}, 64) == Tuning{4, 1, 1});
  CHECK(first({.cin = 64, .cout = 64, .h = 540, .w = 960}, 64) == Tuning{4, 1, 1});
  // A card that does not say its units; SPAN's gate, which needs every output of the Conv.
  CHECK(first({.cin = 192, .cout = 192, .h = 34, .w = 60}, 0) == Tuning{2, 1, 1});
  CHECK(first({.cin = 64, .cout = 64, .end = End::Block, .h = 34, .w = 60}, 64) == Tuning{4, 1, 1});
}

TEST_CASE("Matrix Winograd: constants, grid, module and subgroup of the dispatch",
          "[vk_backend][net][conv][matrix_wino][no_device]") {
  const kirari::lower::Graph graph = conv_layer({.cin = 48, .cout = 40, .end = End::SpaceCrd, .n = 2});
  const std::size_t node = tested_node(graph);
  const auto dispatch = [&](const vk::net::Target& target, const vk::net::KernelChoice& choice) {
    std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, target));
    choices[node] = choice;
    const vk::net::Program program = require_value(vk::net::lower(graph, choices, target));
    const auto d =
        std::ranges::find(program.dispatches, static_cast<std::uint32_t>(node), &vk::net::Dispatch::node);
    REQUIRE(d != program.dispatches.end());
    return *d;
  };
  vk::net::Target target = matrix_target();
  vk::net::Dispatch d = dispatch(target, {.variant = "matrix_wino", .tuning = {2, 2, 1}});
  CHECK(d.shader == "net_conv_matrix_wino_f16");
  CHECK(d.subgroup == 32U);
  // 30 TILE_W, 31 the invocations (three tiles of 16 outputs), 32 BATCH, 33 and 34 DepthToSpace (2, CRD), 35
  // COLUMNS_HELD, 36 to 40 no gate, 41 SPLIT, 42 PARTS, 43 TEAMS, 44 KEEPS.
  REQUIRE(d.constants.size() == 45U);
  CHECK(std::vector<std::uint32_t>(d.constants.begin() + 30, d.constants.end()) ==
        std::vector<std::uint32_t>{2, 96, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0});
  // 17 columns in groups of 32, 11 rows in groups of 8, two images.
  CHECK(d.groups == std::array<std::uint32_t, 3>{1, 2, 2});
  target.subgroup_size = 32;
  d = dispatch(target, {.variant = "matrix_wino_acc16", .tuning = {4, 1, 0}});
  CHECK(d.shader == "net_conv_matrix_wino_acc16");
  CHECK(d.subgroup == 0U);
  CHECK(d.groups == std::array<std::uint32_t, 3>{1, 3, 2});
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, target));
  choices[node] = {.variant = "matrix_wino", .tuning = {3, 1, 0}};
  require_refusal(vk::net::lower(graph, choices, target), RefusalCode::InputMismatch);
  choices[node] = {.variant = "matrix_wino", .tuning = {4, 8, 0}};
  require_refusal(vk::net::lower(graph, choices, target), RefusalCode::FeatureUnavailable);
  // Teams that would not share three tiles of outputs evenly.
  choices[node] = {.variant = "matrix_wino", .tuning = {4, 1, 1, 2}};
  require_refusal(vk::net::lower(graph, choices, target), RefusalCode::FeatureUnavailable);
}

TEST_CASE("Matrix Winograd: SPAN's end of block in the same dispatch, where its outputs fit",
          "[vk_backend][net][conv][matrix_wino][no_device]") {
  const auto dispatches = [](const Layer& layer, const vk::net::Target& target,
                             std::vector<std::uint32_t> tuning) {
    const kirari::lower::Graph graph = conv_layer(layer);
    std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, target));
    choices[tested_node(graph)] = {.variant = "matrix_wino", .tuning = std::move(tuning)};
    const vk::net::Program program = require_value(vk::net::lower(graph, choices, target));
    return fused_gates(program);
  };
  const Layer block{.cin = 64, .cout = 64, .end = End::Block};
  // Two rows of 4 pixels of 80 outputs in float16 for each of the 16 tiles: 20 KB, and 18 for 48 inputs.
  vk::net::Target target = matrix_target();
  target.max_shared_memory = 32768;
  CHECK(dispatches(block, target, {4, 1, 1}) == 1);
  CHECK(dispatches(block, target, {2, 2, 0}) == 1);
  CHECK(dispatches({.cin = 48, .cout = 80, .end = End::Block}, target, {4, 1, 1}) == 1);
  vk::net::Target small = target;
  small.max_shared_memory = 20000;
  CHECK(dispatches({.cin = 48, .cout = 80, .end = End::Block}, small, {4, 1, 1}) == 0);
  // Nothing to fuse after another layer.
  CHECK(dispatches({.cin = 64, .cout = 64, .end = End::Relu}, target, {4, 1, 1}) == 0);
}

TEST_CASE("Matrix Winograd: the layers whose transformed input goes through shared memory in two halves",
          "[vk_backend][net][conv][matrix_wino][no_device]") {
  const auto shape = [](std::uint32_t cin, std::uint32_t cout, std::uint32_t batch = 1, bool held = true) {
    return vk::net::detail::MatrixWinoShape{.cin = cin, .cout = cout, .batch = batch, .held = held};
  };
  CHECK(shape(64, 64).splits(false));
  CHECK(shape(64, 64).splits(true));
  CHECK(shape(48, 48).splits(true));
  CHECK_FALSE(shape(48, 48).splits(false));
  CHECK_FALSE(shape(64, 64, 2).splits(true));
  CHECK_FALSE(shape(64, 64, 1, false).splits(true));
  // An invocation has one pack to transform at most: more inputs than outputs come in parts, if they are
  // whole.
  CHECK(shape(64, 256).splits(false));
  CHECK_FALSE(shape(64, 48).splits(true));
  CHECK(shape(64, 64).parts(false) == 1);
  CHECK(shape(64, 256).parts(false) == 1);
  CHECK(shape(128, 64).parts(false) == 2);
  CHECK(shape(100, 32).parts(false) == 1);
  CHECK(shape(96, 32).parts(false) == 3);
  CHECK(shape(128, 64).shared_bytes() == shape(64, 64).shared_bytes());
  CHECK(shape(64, 64).shared_bytes() == 12288);
}

TEST_CASE("Matrix Winograd: precision announced", "[vk_backend][net][conv][matrix_wino][no_device]") {
  const vk::net::KernelChoice sums32{.variant = "matrix_wino", .tuning = {4, 1, 1}};
  const vk::net::KernelChoice sums16{.variant = "matrix_wino_acc16", .tuning = {4, 1, 1}};
  CHECK(vk::net::announced_precision(sums32));
  CHECK_FALSE(vk::net::low_precision(sums32));
  CHECK(vk::net::low_precision(sums16));
  // The gate sends the float16 sums back to the same tile in float sums.
  CHECK(vk::net::full_precision(std::array{sums16}, std::array{sums32}).front() == sums32);
}

// The frames: a group that is not whole, whole groups only (128 × 8 pixels for each tile), a whole one before
// one that is not.
TEST_CASE("Matrix Winograd: each tuning gives back the interpreter", "[vk_backend][net][conv][matrix_wino]") {
  WinoRig w = wino_rig();
  const std::array<vk::net::KernelChoice, 6> settings{
      {{.variant = "matrix_wino", .tuning = {4, 1, 0}},
       {.variant = "matrix_wino", .tuning = {4, 1, w.held}},
       {.variant = "matrix_wino_acc16", .tuning = {4, 1, w.held}},
       {.variant = "matrix_wino", .tuning = {2, 2, w.held}},
       {.variant = "matrix_wino_acc16", .tuning = {2, 2, 0}},
       {.variant = "matrix_wino", .tuning = {2, 1, w.held}}}};
  check_layer(w, {.cin = 64, .cout = 64, .end = End::Relu, .h = 9, .w = 130}, settings);
}

TEST_CASE("Matrix Winograd: outputs stored by packs", "[vk_backend][net][conv][matrix_wino]") {
  check_layers({{.cin = 64, .cout = 64, .end = End::Plain, .h = 16, .w = 128},
                {.cin = 48, .cout = 48, .end = End::Leaky, .h = 16, .w = 130},
                {.cin = 32, .cout = 32, .end = End::Relu, .n = 2, .h = 6, .w = 66},
                {.cin = 12, .cout = 64, .end = End::Plain, .h = 10, .w = 130},
                {.cin = 64, .cout = 16, .end = End::Relu, .h = 5, .w = 67},
                {.cin = 64, .cout = 32, .end = End::Residual, .h = 10, .w = 130},
                {.cin = 64, .cout = 64, .end = End::Residual, .n = 2},
                {.cin = 64, .cout = 128, .end = End::SpaceDcr, .n = 2, .h = 6, .w = 67},
                {.cin = 64, .cout = 64, .end = End::Leaky, .h = 10, .w = 66, .leaky_input = true}});
}

TEST_CASE("Matrix Winograd: groups that share the output channels", "[vk_backend][net][conv][matrix_wino]") {
  WinoRig w = wino_rig();
  const std::array<vk::net::KernelChoice, 3> settings{
      {{.variant = "matrix_wino", .tuning = {4, 1, w.held, 3}},
       {.variant = "matrix_wino_acc16", .tuning = {4, 1, w.held, 6}},
       {.variant = "matrix_wino", .tuning = {2, 1, 0, 2}}}};
  check_layer(w, {.cin = 96, .cout = 96, .end = End::Residual, .n = 2, .h = 9, .w = 66}, settings);
  check_layer(w, {.cin = 64, .cout = 96, .end = End::Leaky, .h = 9, .w = 66}, std::span(settings).first(1));
  const std::array<vk::net::KernelChoice, 1> two{{{.variant = "matrix_wino", .tuning = {4, 1, w.held, 2}}}};
  check_layer(w, {.cin = 64, .cout = 64, .end = End::Output, .h = 6, .w = 67}, two);
  check_layer(w, {.cin = 64, .cout = 128, .end = End::SpaceDcr, .n = 2, .h = 6, .w = 67}, two);
  // Two rows of tiles.
  const std::array<vk::net::KernelChoice, 1> rows{{{.variant = "matrix_wino", .tuning = {2, 2, 0, 2}}}};
  check_layer(w, {.cin = 32, .cout = 64, .end = End::Residual, .h = 9, .w = 66}, rows);
}

TEST_CASE("Matrix Winograd: more inputs than outputs, a part of them after the other",
          "[vk_backend][net][conv][matrix_wino]") {
  WinoRig w = wino_rig();
  const std::array<vk::net::KernelChoice, 3> settings{
      {{.variant = "matrix_wino", .tuning = {4, 1, w.held}},
       {.variant = "matrix_wino_acc16", .tuning = {4, 1, w.held}},
       {.variant = "matrix_wino", .tuning = {2, 1, w.held}}}};
  check_layer(w, {.cin = 96, .cout = 32, .end = End::Leaky, .h = 9, .w = 66, .leaky_input = true}, settings);
  check_layer(w, {.cin = 90, .cout = 48, .end = End::Relu, .h = 9, .w = 66}, settings);
}

TEST_CASE("Matrix Winograd: windows that an invocation reads once", "[vk_backend][net][conv][matrix_wino]") {
  WinoRig w = wino_rig();
  const std::array<vk::net::KernelChoice, 2> settings{
      {{.variant = "matrix_wino_acc16", .tuning = {4, 1, 2 * w.held}},
       {.variant = "matrix_wino_acc16", .tuning = {2, 1, 2 * w.held}}}};
  check_layer(w, {.cin = 64, .cout = 64, .end = End::Leaky, .h = 9, .w = 130, .leaky_input = true}, settings);
  check_layer(w, {.cin = 90, .cout = 48, .end = End::Relu, .h = 9, .w = 66}, settings);
}

TEST_CASE("Matrix Winograd: outputs stored value by value", "[vk_backend][net][conv][matrix_wino]") {
  check_layers({{.cin = 16, .cout = 16, .end = End::Output, .h = 11, .w = 70},
                {.cin = 33, .cout = 21, .end = End::Relu, .h = 5, .w = 67},
                {.cin = 40, .cout = 40, .end = End::Residual},
                {.cin = 48, .cout = 48, .end = End::PRelu},
                {.cin = 64, .cout = 48, .end = End::SpaceCrd, .h = 12, .w = 67},
                {.cin = 20, .cout = 24, .end = End::SpaceDcr, .n = 2}});
}

TEST_CASE("Matrix Winograd: SPAN's end of block", "[vk_backend][net][conv][matrix_wino]") {
  check_layers({{.cin = 64, .cout = 64, .end = End::Block, .h = 16, .w = 128},
                {.cin = 48, .cout = 48, .end = End::Block, .n = 2, .h = 7, .w = 67},
                {.cin = 16, .cout = 24, .end = End::Block, .h = 5, .w = 3},
                {.cin = 48, .cout = 48, .end = End::BlockCat, .h = 8, .w = 66}});
}

// --- Outputs in the place of their residual (net/in_place.h) ---

namespace {

// x → 1 × 1 + Relu → blocks of two 3 × 3 with a residual → 1 × 1; read_again: the residual of the first block
// is also read at the end.
kirari::lower::Graph residual_blocks(int blocks, std::int64_t height, std::int64_t width, bool read_again) {
  using namespace kirari::lower::test;
  constexpr std::int64_t kChannels = 64;
  ModelBuilder m;
  std::size_t seed = 40;
  const auto conv = [&](const std::string& in, const std::string& out, std::int64_t cin, std::int64_t cout,
                        std::int64_t side) {
    add_weight(m, "w_" + out, {cout, cin, side, side}, true, ++seed, side == 3 ? 0.1F : 0.2F);
    add_weight(m, "b_" + out, {cout}, true, ++seed, 0.5F);
    m.node("Conv", {in, "w_" + out, "b_" + out}, {out},
           {attr_ints("pads", {side / 2, side / 2, side / 2, side / 2})});
  };
  m.input("x", {1, kLayerInputs, height, width}, kirari::lower::onnx::kFloat16);
  conv("x", "c", kLayerInputs, kChannels, 1);
  m.node("Relu", {"c"}, {"start"});
  std::string last = "start";
  for (int b = 0; b < blocks; ++b) {
    const std::string at = std::to_string(b);
    conv(last, "f" + at, kChannels, kChannels, 3);
    m.node("Relu", {"f" + at}, {"r" + at});
    conv("r" + at, "g" + at, kChannels, kChannels, 3);
    m.node("Add", {"g" + at, last}, {"e" + at});
    last = "e" + at;
  }
  if (read_again) {
    m.node("Concat", {last, "start"}, {"joined"}, {attr_int("axis", 1)});
    last = "joined";
  }
  conv(last, "y", read_again ? 2 * kChannels : kChannels, 12, 1);
  m.output("y", kirari::lower::onnx::kFloat16);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

// Matrix Winograd for every layer that it takes; the direct kernels elsewhere.
std::vector<vk::net::KernelChoice> wino_choices(const kirari::lower::Graph& graph,
                                                const vk::net::Target& target) {
  std::vector<vk::net::KernelChoice> choices = wave_choices(graph, target);
  for (std::size_t n = 0; n < choices.size(); ++n)
    for (const vk::net::KernelChoice& c : require_value(vk::net::candidates(graph, n, target)))
      if (c.variant == "matrix_wino") choices[n] = c;
  return choices;
}

// The dispatches of these layers that write where their residual was.
std::ptrdiff_t in_place(const vk::net::Program& program) {
  return std::ranges::count_if(program.dispatches, [&](const vk::net::Dispatch& d) {
    return d.shader.starts_with("net_conv_matrix_wino") &&
           d.bindings[4].kind == vk::net::BindingKind::Tensor &&
           program.aliases[d.bindings[5].index].parent == d.bindings[4].index;
  });
}

}  // namespace

TEST_CASE("Matrix Winograd: an output takes the place of its residual when nothing reads it afterwards",
          "[vk_backend][net][conv][matrix_wino][in_place][no_device]") {
  const vk::net::Target target = matrix_target();
  const auto lowered = [&](bool read_again) {
    const kirari::lower::Graph graph = residual_blocks(3, 32, 64, read_again);
    return require_value(vk::net::lower(graph, wino_choices(graph, target), target));
  };
  CHECK(in_place(lowered(false)) == 3);
  // The Concat of the end reads the first residual, and is written in place by the last block: both keep a
  // third tensor.
  CHECK(in_place(lowered(true)) == 1);
}

TEST_CASE("Matrix Winograd: residual blocks in place against the interpreter",
          "[vk_backend][net][conv][matrix_wino][in_place]") {
  const bool read_again = GENERATE(false, true);
  WinoRig w = wino_rig();
  const kirari::lower::Graph graph = residual_blocks(3, 43, 70, read_again);
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F16, {1, kLayerInputs, 43, 70}, 79)}};
  const std::vector<kirari::lower::Value> want = run_reference(graph, inputs);
  INFO("first residual read again: " << read_again);
  vk::net::Program program =
      require_value(vk::net::lower(graph, wino_choices(graph, w.rig.target), w.rig.target));
  CHECK(in_place(program) == (read_again ? 1 : 3));
  if (!w.as_shipped) emulate(w.rig, program);
  const auto got = run_program(w.rig, graph, std::move(program), inputs, std::chrono::seconds(120));
  require_close(got[0], want[0], kReducedSums, "residual blocks");
  release_pipelines(w.rig);
}

// --- In waves ---

TEST_CASE("Matrix Winograd: the blocks of SPAN by bands of rows",
          "[vk_backend][net][conv][matrix_wino][waves][no_device]") {
  const kirari::lower::Graph graph = span_trunk(64, 2, 48, 40);
  const vk::net::Target target = matrix_target();
  const std::vector<vk::net::KernelChoice> choices = wave_choices(graph, target);
  REQUIRE(std::ranges::count(choices, "matrix_wino", &vk::net::KernelChoice::variant) == 6);
  // Where float sums cost more, those in float16.
  vk::net::Target halves = target;
  halves.matrix_float_pace = false;
  CHECK(std::ranges::count(wave_choices(graph, halves), "matrix_wino_acc16",
                           &vk::net::KernelChoice::variant) == 6);
  const vk::net::Program whole = require_value(vk::net::lower(graph, choices, target));
  CHECK(fused_gates(whole) == 2);
  const vk::net::Program waves = require_value(vk::net::lower(graph, choices, target, 3));
  CHECK(waves.dispatches.size() == whole.dispatches.size() + (2U * 6U));
  // The gate of the last block is of the nodes that run together.
  REQUIRE(waves.together.size() == 1U);
  CHECK(waves.together[0].last - waves.together[0].first == 7U);
  REQUIRE_FALSE(waves.rings.empty());
  // Every row of each layer once, in order, by as many groups of four rows as they fill.
  std::vector<std::uint32_t> reached(graph.nodes.size(), 0);
  for (const vk::net::Dispatch& d : waves.dispatches) {
    if (!d.shader.starts_with("net_conv_matrix_wino")) continue;
    CHECK(d.push[0] == reached[d.node]);
    REQUIRE(d.push[1] > d.push[0]);
    CHECK(d.groups[1] == (d.push[1] - d.push[0] + 3U) / 4U);
    reached[d.node] = d.push[1];
  }
  CHECK(std::ranges::count(reached, 48U) == 6);
  // Several images, or outputs that are not written by packs: whole.
  const kirari::lower::Graph pair = conv_layer({.cin = 64, .cout = 64, .end = End::Relu, .n = 2});
  CHECK_FALSE(vk::net::detail::matrix_wino_in_waves(pair, pair.nodes[tested_node(pair)], target));
  const kirari::lower::Graph blocks = conv_layer({.cin = 64, .cout = 48, .end = End::SpaceCrd});
  CHECK_FALSE(vk::net::detail::matrix_wino_in_waves(blocks, blocks.nodes[tested_node(blocks)], target));
}

TEST_CASE("Matrix Winograd: the rings of the waves change nothing to the output",
          "[vk_backend][net][conv][matrix_wino][waves]") {
  const std::int64_t channels = GENERATE(64, 48);
  WinoRig w = wino_rig();
  const kirari::lower::Graph graph = span_trunk(channels, 2, 43, 70);
  const std::vector<vk::net::KernelChoice> choices = wave_choices(graph, w.rig.target);
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F16, {1, kLayerInputs, 43, 70}, 71)}};
  const std::vector<kirari::lower::Value> want = run_reference(graph, inputs);
  for (const std::uint32_t waves : {1U, 2U, 4U}) {
    INFO(channels << " channels, " << waves << " waves");
    vk::net::Program program = require_value(vk::net::lower(graph, choices, w.rig.target, waves));
    if (!w.as_shipped) emulate(w.rig, program);
    const auto got = run_program(w.rig, graph, std::move(program), inputs, std::chrono::seconds(120));
    require_close(got[0], want[0], kReducedSums, "waves");
  }
  release_pipelines(w.rig);
}

// Residual blocks at two sizes, the second one half of the first.
kirari::lower::Graph two_sizes() {
  using namespace kirari::lower::test;
  constexpr std::int64_t kChannels = 64;
  ModelBuilder m;
  std::size_t seed = 91;
  const auto conv = [&](const std::string& in, const std::string& out, std::int64_t cin, std::int64_t cout,
                        std::int64_t side, std::int64_t stride) {
    add_weight(m, "w_" + out, {cout, cin, side, side}, true, ++seed, side == 3 ? 0.1F : 0.2F);
    add_weight(m, "b_" + out, {cout}, true, ++seed, 0.5F);
    m.node("Conv", {in, "w_" + out, "b_" + out}, {out},
           {attr_ints("pads", {side / 2, side / 2, side / 2, side / 2}),
            attr_ints("strides", {stride, stride})});
  };
  const auto block = [&](const std::string& in, const std::string& out) {
    conv(in, "f" + out, kChannels, kChannels, 3, 1);
    m.node("LeakyRelu", {"f" + out}, {"r" + out}, {attr_float("alpha", 0.2F)});
    conv("r" + out, "g" + out, kChannels, kChannels, 3, 1);
    m.node("Add", {"g" + out, in}, {out});
  };
  m.input("x", {1, kLayerInputs, 160, 38}, kirari::lower::onnx::kFloat16);
  conv("x", "a0", kLayerInputs, kChannels, 1, 1);
  block("a0", "a1");
  block("a1", "a2");
  conv("a2", "b0", kChannels, kChannels, 3, 2);
  block("b0", "b1");
  conv("a2", "y", kChannels, 12, 1, 1);
  conv("b1", "z", kChannels, 12, 1, 1);
  m.output("y", kirari::lower::onnx::kFloat16);
  m.output("z", kirari::lower::onnx::kFloat16);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

TEST_CASE("Matrix Winograd: chains of two sizes in waves, their residuals in the rings",
          "[vk_backend][net][conv][matrix_wino][waves]") {
  WinoRig w = wino_rig();
  const kirari::lower::Graph graph = two_sizes();
  const std::vector<vk::net::KernelChoice> choices = wino_choices(graph, w.rig.target);
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F16, {1, kLayerInputs, 160, 38}, 93)}};
  const std::vector<kirari::lower::Value> want = run_reference(graph, inputs);
  // Four layers of the first size, two of the second, whose tensors are four times smaller.
  for (const auto& [waves, turns] : {std::pair{3U, 3U * 4U + 2U}, std::pair{6U, 6U * 4U + 2U * 2U}}) {
    INFO(waves << " waves");
    vk::net::Program program = require_value(vk::net::lower(graph, choices, w.rig.target, waves));
    CHECK(std::ranges::count_if(program.dispatches, [](const vk::net::Dispatch& d) {
            return d.shader.starts_with("net_conv_matrix_wino");
          }) == turns);
    CHECK(std::ranges::count_if(program.together, [](const auto& t) { return !t.elsewhere.empty(); }) ==
          (waves == 3U ? 1 : 2));
    if (!w.as_shipped) emulate(w.rig, program);
    const auto got = run_program(w.rig, graph, std::move(program), inputs, std::chrono::seconds(120));
    require_close(got[0], want[0], kReducedSums, "the first size");
    require_close(got[1], want[1], kReducedSums, "the second size");
  }
  release_pipelines(w.rig);
}

TEST_CASE("Matrix Winograd: a whole SPAN by columns against the interpreter",
          "[vk_backend][net][conv][matrix_wino][waves][ends]") {
  const std::int64_t channels = GENERATE(64, 48);
  WinoRig w = wino_rig();
  if (w.held == 0) SKIP("no half columns in the lanes");
  w.rig.target.compute_units = 3;
  const kirari::lower::Graph graph = small_span(channels, 1, 43, 37, kirari::lower::BlockMode::Crd);
  const std::vector<vk::net::KernelChoice> choices = wave_choices(graph, w.rig.target);
  CHECK(std::ranges::count_if(choices, vk::net::detail::ends_kernel) == 2);
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F16, {1, 3, 86, 74}, 73)}};
  const std::vector<kirari::lower::Value> want = run_reference(graph, inputs);
  for (const std::uint32_t waves : {1U, 2U, 3U}) {
    INFO(channels << " channels, " << waves << " waves");
    vk::net::Program program = require_value(vk::net::lower(graph, choices, w.rig.target, waves));
    if (waves > 1) CHECK(program.together.size() == 1U);  // from the image to the image
    if (!w.as_shipped) emulate(w.rig, program);
    const auto got = run_program(w.rig, graph, std::move(program), inputs, std::chrono::seconds(120));
    require_close(got[0], want[0], kReducedSums, "network");
  }
  release_pipelines(w.rig);
}
