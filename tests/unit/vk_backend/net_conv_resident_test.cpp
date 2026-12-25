// The Convs whose weights stay in the registers of a subgroup (net/conv_resident.h): offered under
// Target::resident only, behind the direct kernel; lowered with their constants, their grid and their
// subgroup required; each setting gives back the interpreter: 3 × 3 (Winograd or not), 1 × 1, 3 × 1 and 1 ×
// 3, packs of input channels even or odd in number, channels that do not fill a pack, each epilogue, strips
// and frames of odd sizes, subgroups of 32 and 64. A device without subgroups of that size (a CPU driver has
// neither) runs the same shader with its lanes exchanged through shared memory (KIRARI_RESIDENT_EMULATED,
// modules of this executable).
#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/net/conv_resident.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "kirari_vk_backend_tests_spirv.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::RefusalCode;
using kirari::lower::test::attr_float;
using kirari::lower::test::attr_int;
using kirari::lower::test::attr_ints;
using kirari::lower::test::attr_string;
using kirari::lower::test::ModelBuilder;

namespace {

// What follows the Conv under test. Output: nothing, its result is the graph's (Nchw). The others but the
// DepthToSpace are read by a 1 × 1 (Nhwc16).
enum class End : std::uint8_t { Output, Relu, Residual, PRelu, Gate, SpaceDcr, SpaceCrd };

struct Layer {
  std::int64_t cin = 0;
  std::int64_t cout = 0;
  std::int64_t kh = 3;
  std::int64_t kw = 3;
  End end = End::Relu;
  std::int64_t n = 1;
  std::int64_t h = 11;
  std::int64_t w = 17;
};

constexpr std::int64_t kInputs = 8;

// x → 1 × 1 + Relu (Nhwc16) → the Conv under test, "tested", then its end.
kirari::lower::Graph build(const Layer& layer) {
  ModelBuilder m;
  m.input("x", {layer.n, kInputs, layer.h, layer.w}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w0", {layer.cin, kInputs, 1, 1}, true, 61, 0.4F);
  add_weight(m, "w1", {layer.cout, layer.cin, layer.kh, layer.kw}, true, 62, 0.1F);
  add_weight(m, "b1", {layer.cout}, true, 63);
  m.node("Conv", {"x", "w0"}, {"c0"}).node("Relu", {"c0"}, {"r0"});
  const std::int64_t py = layer.kh / 2;
  const std::int64_t px = layer.kw / 2;
  m.node("Conv", {"r0", "w1", "b1"}, {"tested"}, {attr_ints("pads", {py, px, py, px})});
  std::string last = "tested";
  if (layer.end == End::Residual || layer.end == End::Gate) {
    add_weight(m, "wr", {layer.cout, kInputs, 1, 1}, true, 64, 0.3F);
    m.node("Conv", {"x", "wr"}, {"cr"}).node("Relu", {"cr"}, {"r"});
  }
  switch (layer.end) {
    case End::Output:
      break;
    case End::Relu:
      m.node("Relu", {"tested"}, {"e"});
      break;
    case End::Residual:
      m.node("Add", {"tested", "r"}, {"s"}).node("LeakyRelu", {"s"}, {"e"}, {attr_float("alpha", 0.2F)});
      break;
    case End::PRelu:
      add_weight(m, "slope", {layer.cout, 1, 1}, true, 65);
      m.node("PRelu", {"tested", "slope"}, {"e"});
      break;
    case End::Gate:
      m.node("Tanh", {"tested"}, {"a"}).node("Add", {"r0", "r"}, {"s"}).node("Mul", {"s", "a"}, {"e"});
      break;
    case End::SpaceDcr:
    case End::SpaceCrd:
      m.node("DepthToSpace", {"tested"}, {"e"},
             {attr_int("blocksize", 2), attr_string("mode", layer.end == End::SpaceCrd ? "CRD" : "DCR")});
      break;
  }
  if (layer.end != End::Output) last = "e";
  if (layer.end != End::Output && layer.end != End::SpaceDcr && layer.end != End::SpaceCrd) {
    add_weight(m, "w2", {12, layer.cout, 1, 1}, true, 66);
    m.node("Conv", {"e", "w2"}, {"y"});
    last = "y";
  }
  m.output(last, kirari::lower::onnx::kFloat16);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

// The Conv under test: the one whose bias is b1.
std::size_t tested_node(const kirari::lower::Graph& graph) {
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const kirari::lower::Node& n = graph.nodes[k];
    if (n.op != kirari::lower::OpKind::Conv || n.inputs.size() <= kirari::lower::kConvB) continue;
    const kirari::lower::TensorId b = n.inputs[kirari::lower::kConvB];
    if (b != kirari::lower::kNoTensor && graph.tensors[b].name == "b1") return k;
  }
  FAIL("the Conv under test is not in the graph");
  return 0;
}

// An AMD card without matrices, without a GPU: subgroups of 32 (RDNA 1 and 2) or of 64 (Vega).
vk::net::Target resident_target(std::uint32_t lanes = 32) {
  return {.f16_storage = true,
          .f16_math = true,
          .f16_dot2 = true,
          .resident = true,
          .subgroup_size = 64,
          .subgroup_min = lanes,
          .subgroup_max = 64,
          .max_shared_memory = 65536,
          .max_workgroup_invocations = 1024};
}

std::vector<vk::net::KernelChoice> resident_candidates(const kirari::lower::Graph& graph, std::size_t node,
                                                       const vk::net::Target& target) {
  std::vector<vk::net::KernelChoice> out = require_value(vk::net::candidates(graph, node, target));
  std::erase_if(out, [](const vk::net::KernelChoice& c) { return !c.variant.starts_with("resident"); });
  return out;
}

// Whether the device can require subgroups of this size and shuffle their lanes: the shipped modules run.
bool runs_as_shipped(const NetRig& rig, std::uint32_t lanes) {
  const vk::DeviceCaps& caps = rig.context->caps();
  return caps.subgroup_shuffle && caps.enabled.subgroup_size_control && caps.enabled.compute_full_subgroups &&
         caps.min_subgroup_size <= lanes && lanes <= caps.max_subgroup_size;
}

// The resident modules of the program replaced by those that exchange their lanes through shared memory: the
// cache keeps the first module loaded under a name.
void emulate(NetRig& rig, vk::net::Program& program) {
  for (vk::net::Dispatch& d : program.dispatches) {
    if (!d.shader.starts_with("net_conv_resident")) continue;
    d.subgroup = 0;
    const std::string_view twin =
        d.shader.ends_with("_f16p") ? "resident_f16p_emulated" : "resident_emulated";
    (void)require_value(rig.pipelines->get({.shader = d.shader,
                                            .constants = d.constants,
                                            .buffers = static_cast<std::uint32_t>(d.bindings.size()),
                                            .spirv = spirv::words(twin)}));
  }
}

// Packed sums round each product: about 2^-11 of a partial sum, close to a hundred times.
constexpr Tolerance kPackedSums{.rtol = 2e-2F, .atol = 2e-2F};

// Each form, each number of output packs that fits, narrow and full strips, against the interpreter; the
// number of settings run.
std::size_t check_layer(NetRig& rig, const Layer& layer) {
  const kirari::lower::Graph graph = build(layer);
  const std::size_t node = tested_node(graph);
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F16, {layer.n, kInputs, layer.h, layer.w}, 67)}};
  const std::vector<kirari::lower::Value> want = run_reference(graph, inputs);
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, rig.target));
  std::size_t checked = 0;
  for (const bool wino : {false, true}) {
    for (const std::uint32_t outs : {1U, 2U, 4U}) {
      if (!vk::net::detail::resident_shape(graph, graph.nodes[node], rig.target, wino, outs)) continue;
      for (const std::uint32_t strip : {3U, static_cast<std::uint32_t>(layer.w)}) {
        for (const std::string_view form : {"resident", "resident_f16p"}) {
          INFO(layer.cin << " → " << layer.cout << ", " << layer.kh << " × " << layer.kw << ", end "
                         << static_cast<int>(layer.end) << ": " << form << (wino ? ", Winograd, " : ", ")
                         << outs << " output packs, strips of " << strip << ", subgroups of "
                         << rig.target.subgroup_min);
          choices[node] = {.variant = std::string(form), .tuning = {wino ? 1U : 0U, outs, strip}};
          vk::net::Program program = require_value(vk::net::lower(graph, choices, rig.target));
          if (!runs_as_shipped(rig, rig.target.subgroup_min)) emulate(rig, program);
          const auto got = run_program(rig, graph, std::move(program), inputs);
          REQUIRE(got.size() == want.size());
          require_close(got[0], want[0], form == "resident" ? kFp16 : kPackedSums, "output");
          ++checked;
        }
      }
    }
  }
  release_pipelines(rig);
  return checked;
}

NetRig resident_rig(std::uint32_t lanes) {
  NetRig rig = make_net_rig();
  require_f16(rig);
  if (!rig.target.f16_math) SKIP("no float16 compute on " << rig.context->caps().device_name);
  rig.target.matrix_units = rig.target.matrix_first = rig.target.matrix_m8 = false;
  rig.target.resident = rig.target.f16_dot2 = true;
  rig.target.f16_dot2_glsl = !rig.context->caps().enabled.mixed_float_dot;
  rig.target.subgroup_min = lanes;
  rig.target.subgroup_max = 64;
  return rig;
}

}  // namespace

TEST_CASE("Resident Conv: never offered without Target::resident, behind the direct kernel with it",
          "[vk_backend][net][conv][resident][no_device]") {
  const kirari::lower::Graph graph = build({.cin = 64, .cout = 64, .n = 1, .h = 540, .w = 960});
  const std::size_t node = tested_node(graph);
  vk::net::Target target = resident_target();
  const std::vector<vk::net::KernelChoice> offered = resident_candidates(graph, node, target);
  // Winograd first, one output pack (192 weight registers), eight strips; then the direct products.
  REQUIRE_FALSE(offered.empty());
  CHECK(offered.front() == vk::net::KernelChoice{.variant = "resident", .tuning = {1, 1, 120}});
  CHECK(std::ranges::contains(offered,
                              vk::net::KernelChoice{.variant = "resident_f16p", .tuning = {0, 1, 60}}));
  CHECK_FALSE(
      require_value(vk::net::candidates(graph, node, target)).front().variant.starts_with("resident"));
  // Without paired products, the packed form alone; without float16 compute, nothing.
  target.f16_dot2 = false;
  CHECK(std::ranges::all_of(resident_candidates(graph, node, target),
                            [](const auto& c) { return c.variant == "resident_f16p"; }));
  target.f16_math = false;
  CHECK(resident_candidates(graph, node, target).empty());
  target = resident_target();
  target.resident = false;
  CHECK(resident_candidates(graph, node, target).empty());
  target = resident_target();
  target.subgroup_min = target.subgroup_max = 16;  // a subgroup of 32 or 64 cannot be required
  CHECK(resident_candidates(graph, node, target).empty());
}

TEST_CASE("Resident Conv: the registers bound the shapes", "[vk_backend][net][conv][resident][no_device]") {
  const auto outs = [](const Layer& layer, bool wino, std::uint32_t lanes) {
    const kirari::lower::Graph graph = build(layer);
    const kirari::lower::Node& node = graph.nodes[tested_node(graph)];
    std::uint32_t most = 0;
    for (const std::uint32_t o : {1U, 2U, 4U})
      if (const auto s = vk::net::detail::resident_shape(graph, node, resident_target(lanes), wino, o)) {
        CHECK(s->words() <= vk::net::detail::resident_max_words(lanes));
        CHECK(s->words() % 4 == 0);
        most = o;
      }
    return most;
  };
  CHECK(outs({.cin = 64, .cout = 64}, true, 32) == 1U);
  CHECK(outs({.cin = 64, .cout = 64}, false, 32) == 1U);
  CHECK(outs({.cin = 48, .cout = 48}, true, 32) == 1U);
  CHECK(outs({.cin = 32, .cout = 32}, true, 32) == 2U);
  CHECK(outs({.cin = 12, .cout = 64}, true, 32) == 4U);
  CHECK(outs({.cin = 64, .cout = 64, .kh = 1, .kw = 1}, false, 32) == 4U);
  CHECK(outs({.cin = 256, .cout = 64, .kh = 1, .kw = 1}, false, 32) == 2U);
  CHECK(outs({.cin = 64, .cout = 64}, true, 64) == 1U);
  // Too many weights for the registers, or a window the Winograd does not suit.
  CHECK(outs({.cin = 96, .cout = 96}, true, 32) == 0U);
  CHECK(outs({.cin = 128, .cout = 128}, false, 32) == 0U);
  CHECK(outs({.cin = 64, .cout = 64, .kh = 1, .kw = 1}, true, 32) == 0U);
}

TEST_CASE("Resident Conv: constants, grid, module and subgroup of the dispatch",
          "[vk_backend][net][conv][resident][no_device]") {
  const kirari::lower::Graph graph = build({.cin = 48, .cout = 40, .end = End::SpaceCrd, .n = 2});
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
  vk::net::Target target = resident_target();
  const vk::net::KernelChoice float_sums{.variant = "resident", .tuning = {1, 1, 5}};
  vk::net::Dispatch d = dispatch(target, float_sums);
  CHECK(d.shader == "net_conv_resident_dot2_f16");
  CHECK(d.subgroup == 32U);
  // 30 WINO, 31 LANES, 32 OUTS, 33 and 34 DepthToSpace (2, CRD), 35 STRIP.
  REQUIRE(d.constants.size() == 36U);
  CHECK(std::vector<std::uint32_t>(d.constants.begin() + 30, d.constants.end()) ==
        std::vector<std::uint32_t>{1, 32, 1, 2, 1, 5});
  // Three packs of 16 outputs for 40 channels, four strips of 5 for 17 columns, six row pairs for 11 rows of
  // two images.
  CHECK(d.groups == std::array<std::uint32_t, 3>{3, 4, 12});
  target.f16_dot2_glsl = true;
  CHECK(dispatch(target, float_sums).shader == "net_conv_resident_dot2g_f16");
  CHECK(dispatch(target, {.variant = "resident_f16p", .tuning = {0, 1, 5}}).shader ==
        "net_conv_resident_f16p");
  CHECK(dispatch(resident_target(64), {.variant = "resident_f16p", .tuning = {0, 1, 17}}).subgroup == 64U);
  // A setting that the registers cannot hold, or incomplete: refused.
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, target));
  choices[node] = {.variant = "resident", .tuning = {1, 2, 5}};
  require_refusal(vk::net::lower(graph, choices, target), RefusalCode::FeatureUnavailable);
  choices[node] = {.variant = "resident", .tuning = {1, 1}};
  require_refusal(vk::net::lower(graph, choices, target), RefusalCode::InputMismatch);
}

TEST_CASE("Resident Conv: precision announced", "[vk_backend][net][conv][resident][no_device]") {
  const vk::net::KernelChoice direct{.variant = "resident", .tuning = {0, 1, 120}};
  const vk::net::KernelChoice wino{.variant = "resident", .tuning = {1, 1, 120}};
  const vk::net::KernelChoice packed{.variant = "resident_f16p", .tuning = {0, 1, 120}};
  CHECK_FALSE(vk::net::announced_precision(direct));
  CHECK(vk::net::announced_precision(wino));
  CHECK_FALSE(vk::net::low_precision(wino));
  CHECK(vk::net::low_precision(packed));
}

TEST_CASE("Resident Conv: each tuning gives back the interpreter in subgroups of 32",
          "[vk_backend][net][conv][resident]") {
  NetRig rig = resident_rig(32);
  std::size_t checked = 0;
  for (const Layer& layer :
       {Layer{.cin = 64, .cout = 64, .end = End::Relu}, Layer{.cin = 64, .cout = 64, .end = End::Residual},
        Layer{.cin = 48, .cout = 48, .end = End::PRelu},
        Layer{.cin = 32, .cout = 32, .end = End::Relu, .n = 2, .h = 6},
        Layer{.cin = 16, .cout = 16, .end = End::Output}, Layer{.cin = 12, .cout = 64, .end = End::Relu},
        Layer{.cin = 33, .cout = 21, .end = End::Relu}, Layer{.cin = 64, .cout = 48, .end = End::SpaceCrd},
        Layer{.cin = 20, .cout = 24, .end = End::SpaceDcr}})
    checked += check_layer(rig, layer);
  CHECK(checked >= 100);
}

TEST_CASE("Resident Conv: 1 × 1, 3 × 1 and 1 × 3 give back the interpreter",
          "[vk_backend][net][conv][resident]") {
  NetRig rig = resident_rig(32);
  std::size_t checked = 0;
  for (const Layer& layer : {Layer{.cin = 64, .cout = 64, .kh = 1, .kw = 1, .end = End::Gate},
                             Layer{.cin = 48, .cout = 48, .kh = 1, .kw = 1, .end = End::Gate},
                             Layer{.cin = 256, .cout = 64, .kh = 1, .kw = 1, .end = End::Relu},
                             Layer{.cin = 52, .cout = 24, .kh = 1, .kw = 1, .end = End::PRelu, .n = 2},
                             Layer{.cin = 80, .cout = 16, .kh = 3, .kw = 1, .end = End::Relu},
                             Layer{.cin = 24, .cout = 32, .kh = 1, .kw = 3, .end = End::Residual}})
    checked += check_layer(rig, layer);
  CHECK(checked >= 48);
}

TEST_CASE("Resident Conv: each tuning gives back the interpreter in subgroups of 64",
          "[vk_backend][net][conv][resident]") {
  NetRig rig = resident_rig(64);
  std::size_t checked = 0;
  for (const Layer& layer :
       {Layer{.cin = 64, .cout = 64, .end = End::Residual}, Layer{.cin = 48, .cout = 48, .end = End::Relu},
        Layer{.cin = 12, .cout = 32, .end = End::SpaceCrd}, Layer{.cin = 32, .cout = 33, .end = End::Output},
        Layer{.cin = 64, .cout = 64, .kh = 1, .kw = 1, .end = End::Gate},
        Layer{.cin = 256, .cout = 48, .kh = 1, .kw = 1, .end = End::Relu}})
    checked += check_layer(rig, layer);
  CHECK(checked >= 40);
}
