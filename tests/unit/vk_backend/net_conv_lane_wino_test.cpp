// The 3 × 3 Convs through Winograd with one tile per lane (net/conv_lane_wino.h): offered under
// Target::lane_wino only, behind the direct kernel; lowered with their constants, their grid and their
// subgroup required; each setting gives back the interpreter: either sums, both widths of tile, subgroups of
// 16, 32 and 64, input channels in one part or several, each epilogue, frames that no group fills, several
// images. A device without subgroups of that size (a CPU driver) runs the same shader with the lanes of its
// group (KIRARI_LANE_EMULATED, modules of this executable).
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

#include "conv_layer.h"
#include "gpu/vulkan/backend/net/conv_lane_wino.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/backend/tune/gate.h"
#include "kirari_vk_backend_tests_spirv.h"
#include "lower/graph.h"
#include "net_rig.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::RefusalCode;

namespace {

// An AMD card without matrices, without a GPU: subgroups of 32 (RDNA 1 and 2) or of 64 (Vega).
vk::net::Target lane_target(std::uint32_t lanes = 32) {
  return {.f16_storage = true,
          .f16_math = true,
          .f16_dot2 = true,
          .lane_wino = true,
          .subgroup_size = 64,
          .subgroup_min = lanes,
          .subgroup_max = 64,
          .max_shared_memory = 65536,
          .max_workgroup_invocations = 1024};
}

std::vector<vk::net::KernelChoice> lane_candidates(const Layer& layer, const vk::net::Target& target) {
  const kirari::lower::Graph graph = conv_layer(layer);
  std::vector<vk::net::KernelChoice> out =
      require_value(vk::net::candidates(graph, tested_node(graph), target));
  std::erase_if(out, [](const vk::net::KernelChoice& c) { return !c.variant.starts_with("lane_wino"); });
  return out;
}

vk::net::KernelChoice paired(std::vector<std::uint32_t> tuning) {
  return {.variant = "lane_wino", .tuning = std::move(tuning)};
}
vk::net::KernelChoice packed(std::vector<std::uint32_t> tuning) {
  return {.variant = "lane_wino_f16p", .tuning = std::move(tuning)};
}

// Whether the device can require full subgroups of this size: the shipped modules run.
bool runs_as_shipped(const NetRig& rig, std::uint32_t lanes) {
  const vk::DeviceCaps& caps = rig.context->caps();
  return caps.enabled.subgroup_size_control && caps.enabled.compute_full_subgroups &&
         caps.min_subgroup_size <= lanes && lanes <= caps.max_subgroup_size;
}

// The modules of the program replaced by those that take the lanes of their group: the cache keeps the first
// module loaded under a name.
void emulate(NetRig& rig, vk::net::Program& program) {
  for (vk::net::Dispatch& d : program.dispatches) {
    if (!d.shader.starts_with("net_conv_lane_wino")) continue;
    d.subgroup = 0;
    const std::string_view twin =
        d.shader.ends_with("_f16p") ? "lane_wino_f16p_emulated" : "lane_wino_emulated";
    (void)require_value(rig.pipelines->get({.shader = d.shader,
                                            .constants = d.constants,
                                            .buffers = static_cast<std::uint32_t>(d.bindings.size()),
                                            .spirv = spirv::words(twin)}));
  }
}

// The dispatches that compute SPAN's gate (constant 36) in the epilogue of their Conv.
std::ptrdiff_t fused_gates(const vk::net::Program& program) {
  return std::ranges::count_if(program.dispatches, [](const vk::net::Dispatch& d) {
    return d.shader.starts_with("net_conv_lane_wino") && d.constants[36] == 1U;
  });
}

NetRig lane_rig() {
  NetRig rig = make_net_rig();
  require_f16(rig);
  if (!rig.target.f16_math) SKIP("no float16 compute on " << rig.context->caps().device_name);
  rig.target.matrix_units = rig.target.matrix_first = false;
  rig.target.lane_wino = rig.target.f16_dot2 = true;
  rig.target.f16_dot2_glsl = !rig.context->caps().enabled.mixed_float_dot;
  rig.target.subgroup_min = 16;
  rig.target.subgroup_max = 64;
  return rig;
}

// Packed sums round each product, then their combinations.
constexpr Tolerance kPackedSums{.rtol = 2e-2F, .atol = 2e-2F};

// The settings, against the interpreter.
void check_layer(NetRig& rig, const Layer& layer, std::span<const vk::net::KernelChoice> settings) {
  const kirari::lower::Graph graph = conv_layer(layer);
  const std::size_t node = tested_node(graph);
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F16, {layer.n, kLayerInputs, layer.h, layer.w}, 67)}};
  const std::vector<kirari::lower::Value> want = run_reference(graph, inputs);
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, rig.target));
  bool shipped = true;  // the modules that the cache holds
  for (const vk::net::KernelChoice& setting : settings) {
    INFO(layer.cin << " → " << layer.cout << ", end " << static_cast<int>(layer.end) << ", " << layer.n
                   << " × " << layer.h << " × " << layer.w << ": " << setting.variant << " "
                   << vk::net::tuning_text(setting));
    choices[node] = setting;
    vk::net::Program program = require_value(vk::net::lower(graph, choices, rig.target));
    CHECK(fused_gates(program) == (layer.end == End::Block || layer.end == End::BlockCat ? 1 : 0));
    if (std::exchange(shipped, runs_as_shipped(rig, setting.tuning[1])) != shipped) release_pipelines(rig);
    if (!shipped) emulate(rig, program);
    // A CPU driver compiles each of these modules for seconds, at its first dispatch.
    const auto got = run_program(rig, graph, std::move(program), inputs, std::chrono::seconds(120));
    REQUIRE(got.size() == want.size());
    require_close(got[0], want[0], setting.variant == "lane_wino" ? kFp16 : kPackedSums, "output");
  }
  release_pipelines(rig);
}

// Float sums with whole tiles and few parts, packed sums with narrow tiles and as many parts as possible.
void check_layers(std::initializer_list<Layer> layers) {
  NetRig rig = lane_rig();
  for (const Layer& layer : layers) {
    const auto parts = static_cast<std::uint32_t>((layer.cin + 15) / 16);
    const std::uint32_t few = parts == 4 ? 2 : parts == 3 ? 3 : 1;
    check_layer(rig, layer, std::array{paired({4, 32, 8, few}), packed({2, 32, 16, parts})});
  }
}

}  // namespace

TEST_CASE("Lane Winograd: never offered without Target::lane_wino, behind the direct kernel with it",
          "[vk_backend][net][conv][lane_wino][no_device]") {
  const Layer layer{.cin = 64, .cout = 64, .h = 540, .w = 960};
  using Choices = std::vector<vk::net::KernelChoice>;
  vk::net::Target target = lane_target();
  CHECK(lane_candidates(layer, target) == Choices{paired({4, 32, 8, 1}), packed({2, 32, 16, 1})});
  const kirari::lower::Graph graph = conv_layer(layer);
  CHECK_FALSE(require_value(vk::net::candidates(graph, tested_node(graph), target))
                  .front()
                  .variant.starts_with("lane_wino"));
  // Without paired products, packed sums alone; subgroups of 64 where the card has no others.
  target.f16_dot2 = false;
  CHECK(lane_candidates(layer, target) == Choices{packed({2, 32, 16, 1})});
  target = lane_target(64);
  CHECK(lane_candidates(layer, target) == Choices{packed({2, 64, 16, 1})});
  target = lane_target();
  target.lane_wino = false;
  CHECK(lane_candidates(layer, target).empty());
  // Without float16 compute, without a subgroup size that a dispatch can require.
  target = lane_target();
  target.f16_math = target.f16_dot2 = false;
  CHECK(lane_candidates(layer, target).empty());
  target = lane_target();
  target.subgroup_min = target.subgroup_max = 0;
  CHECK(lane_candidates(layer, target).empty());
}

TEST_CASE("Lane Winograd: the layers it takes, within the limits of the card",
          "[vk_backend][net][conv][lane_wino][no_device]") {
  const auto tunings = [](const Layer& layer, const vk::net::Target& target) {
    std::vector<std::vector<std::uint32_t>> out;
    for (const vk::net::KernelChoice& c : lane_candidates(layer, target)) out.push_back(c.tuning);
    return out;
  };
  using Tunings = std::vector<std::vector<std::uint32_t>>;
  // The transformed input in shared memory: with four columns, 48 KB for 64 channels, in two parts under
  // 32 KB, and 36 KB for 48, whose three tiles of channels make three parts; two thirds of it with two.
  vk::net::Target target = lane_target();
  target.max_shared_memory = 32768;
  CHECK(tunings({.cin = 64, .cout = 64}, target) == Tunings{{4, 32, 8, 2}, {2, 32, 16, 1}});
  CHECK(tunings({.cin = 48, .cout = 48}, target) == Tunings{{4, 32, 8, 3}, {2, 32, 16, 1}});
  CHECK(tunings({.cin = 48, .cout = 48}, lane_target()) == Tunings{{4, 32, 8, 1}, {2, 32, 16, 1}});
  // 256 invocations at most: 64 outputs, 128 of packed sums.
  CHECK(tunings({.cin = 64, .cout = 96}, lane_target()) == Tunings{{2, 32, 16, 1}});
  CHECK(tunings({.cin = 64, .cout = 144}, lane_target()).empty());
  target = lane_target();
  target.max_workgroup_invocations = 128;
  CHECK(tunings({.cin = 64, .cout = 64}, target) == Tunings{{2, 32, 16, 1}});
  // Neither another window nor an epilogue that is a gate.
  CHECK(tunings({.cin = 64, .cout = 64, .kh = 1, .kw = 1}, lane_target()).empty());
  CHECK(tunings({.cin = 64, .cout = 64, .end = End::Gate}, lane_target()).empty());
}

TEST_CASE("Lane Winograd: constants, grid, module and subgroup of the dispatch",
          "[vk_backend][net][conv][lane_wino][no_device]") {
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
  vk::net::Target target = lane_target();
  vk::net::Dispatch d = dispatch(target, paired({2, 32, 8, 3}));
  CHECK(d.shader == "net_conv_lane_wino_dot2_f16");
  CHECK(d.subgroup == 32U);
  // 30 TILE_W, 31 the invocations (six subgroups of 8 outputs), 32 LANES, 33 and 34 DepthToSpace (2, CRD), 35
  // PARTS, 36 to 40 no gate, 41 OUTS.
  REQUIRE(d.constants.size() == 42U);
  CHECK(std::vector<std::uint32_t>(d.constants.begin() + 30, d.constants.end()) ==
        std::vector<std::uint32_t>{2, 192, 32, 2, 1, 3, 0, 0, 0, 0, 0, 8});
  // 17 columns in groups of 32, 11 rows in groups of 8, two images.
  CHECK(d.groups == std::array<std::uint32_t, 3>{1, 2, 2});
  target.f16_dot2_glsl = true;
  target.subgroup_size = 32;
  d = dispatch(target, paired({4, 32, 8, 1}));
  CHECK(d.shader == "net_conv_lane_wino_dot2g_f16");
  CHECK(d.subgroup == 32U);
  d = dispatch(target, packed({4, 64, 16, 3}));
  CHECK(d.shader == "net_conv_lane_wino_f16p");
  CHECK(d.subgroup == 64U);
  CHECK(d.groups == std::array<std::uint32_t, 3>{1, 1, 2});
  // A tile, a number of parts or of outputs that the shader does not know; sums that the card lacks.
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, target));
  const auto refused = [&](const vk::net::KernelChoice& choice, RefusalCode code) {
    INFO(choice.variant << " " << vk::net::tuning_text(choice));
    choices[node] = choice;
    require_refusal(vk::net::lower(graph, choices, target), code);
  };
  refused(paired({4, 32, 8}), RefusalCode::InputMismatch);
  for (const auto& [columns, lanes, outs, parts] :
       {std::array{3U, 32U, 8U, 1U}, std::array{4U, 16U, 8U, 1U}, std::array{4U, 32U, 12U, 1U},
        std::array{4U, 32U, 8U, 2U}, std::array{4U, 32U, 8U, 0U}, std::array{4U, 32U, 4U, 1U}})
    refused(paired({columns, lanes, outs, parts}), RefusalCode::FeatureUnavailable);
  target.f16_dot2 = false;
  refused(paired({4, 32, 8, 1}), RefusalCode::FeatureUnavailable);
}

TEST_CASE("Lane Winograd: SPAN's end of block in the same dispatch, where its outputs fit",
          "[vk_backend][net][conv][lane_wino][no_device]") {
  const auto gates = [](const Layer& layer, const vk::net::Target& target,
                        const vk::net::KernelChoice& choice) {
    const kirari::lower::Graph graph = conv_layer(layer);
    std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, target));
    choices[tested_node(graph)] = choice;
    return fused_gates(require_value(vk::net::lower(graph, choices, target)));
  };
  const Layer block{.cin = 64, .cout = 64, .end = End::Block};
  CHECK(gates(block, lane_target(), paired({4, 32, 8, 1})) == 1);
  // A row of a tile for 32 lanes: 256 bytes of outputs per lane and four columns at 64 channels.
  vk::net::Target target = lane_target();
  target.max_shared_memory = 16384;
  CHECK(gates(block, target, paired({4, 32, 8, 4})) == 1);
  CHECK(gates({.cin = 32, .cout = 80, .end = End::Block}, target, packed({4, 32, 16, 2})) == 0);
  CHECK(gates({.cin = 32, .cout = 80, .end = End::Block}, lane_target(), packed({4, 32, 16, 2})) == 1);
  // Nothing to fuse after another layer.
  CHECK(gates({.cin = 64, .cout = 64, .end = End::Relu}, lane_target(), paired({4, 32, 8, 1})) == 0);
}

TEST_CASE("Lane Winograd: precision announced", "[vk_backend][net][conv][lane_wino][no_device]") {
  CHECK(vk::net::announced_precision(paired({4, 32, 8, 1})));
  CHECK_FALSE(vk::net::low_precision(paired({4, 32, 8, 1})));
  CHECK(vk::net::low_precision(packed({4, 32, 16, 1})));
}

// The frames: a group that is not whole on either side, whole groups only, a whole one before one that is
// not.
TEST_CASE("Lane Winograd: each tuning gives back the interpreter", "[vk_backend][net][conv][lane_wino]") {
  NetRig rig = lane_rig();
  // Wide lanes and one part of 64 channels need 48 KB and more of shared memory.
  std::vector<vk::net::KernelChoice> settings{
      paired({4, 32, 8, 2}), paired({4, 16, 8, 1}),  paired({4, 64, 16, 4}), paired({2, 32, 8, 1}),
      paired({2, 16, 4, 1}), packed({4, 32, 16, 2}), packed({4, 32, 8, 4}),  packed({4, 64, 16, 4}),
      packed({2, 32, 8, 1}), packed({2, 16, 4, 2})};
  if (rig.target.max_shared_memory >= 49152) {
    settings.push_back(paired({4, 32, 8, 1}));
    settings.push_back(packed({4, 32, 16, 1}));
    settings.push_back(packed({4, 64, 16, 2}));
  }
  check_layer(rig, {.cin = 64, .cout = 64, .end = End::Relu, .h = 17, .w = 66}, settings);
}

TEST_CASE("Lane Winograd: outputs stored by whole packs", "[vk_backend][net][conv][lane_wino]") {
  check_layers({{.cin = 64, .cout = 64, .end = End::Plain, .h = 16, .w = 128},
                {.cin = 48, .cout = 48, .end = End::Leaky, .h = 16, .w = 130},
                {.cin = 32, .cout = 32, .end = End::Relu, .n = 2, .h = 6, .w = 66},
                {.cin = 12, .cout = 64, .end = End::Plain, .h = 10, .w = 130},
                {.cin = 64, .cout = 16, .end = End::Relu, .h = 5, .w = 67},
                {.cin = 64, .cout = 64, .end = End::Leaky, .h = 10, .w = 66, .leaky_input = true}});
}

TEST_CASE("Lane Winograd: outputs stored value by value", "[vk_backend][net][conv][lane_wino]") {
  check_layers({{.cin = 16, .cout = 16, .end = End::Output, .h = 11, .w = 70},
                {.cin = 33, .cout = 21, .end = End::Relu, .h = 5, .w = 67},
                {.cin = 64, .cout = 64, .end = End::Residual},
                {.cin = 48, .cout = 48, .end = End::PRelu},
                {.cin = 64, .cout = 48, .end = End::SpaceCrd, .h = 12, .w = 67},
                {.cin = 20, .cout = 24, .end = End::SpaceDcr, .n = 2}});
}

TEST_CASE("Lane Winograd: SPAN's end of block", "[vk_backend][net][conv][lane_wino]") {
  check_layers({{.cin = 64, .cout = 64, .end = End::Block, .h = 16, .w = 128},
                {.cin = 48, .cout = 48, .end = End::Block, .n = 2, .h = 7, .w = 67},
                {.cin = 16, .cout = 24, .end = End::Block, .h = 5, .w = 3},
                {.cin = 48, .cout = 48, .end = End::BlockCat, .h = 8, .w = 66}});
}
