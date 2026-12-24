// The lowering recipes (docs/engines.md): Target::tile_weights (the "_tb" twin of a coopmat in place of the
// table or the deduced choice), wino_cn (cN_wino first, 96 channels and float sums), store16 (coopmat
// epilogue in 16-byte writes). Without a recipe, the earlier candidates and programs; under a recipe, the
// names, the shared memory of each module, the lowering; on a device with cooperative matrices, the outputs
// against the interpreter or to the bit against the earlier path.
#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/conv_cn_wino.h"
#include "gpu/vulkan/backend/net/conv_matrix.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/backend/tune/deduced.h"
#include "gpu/vulkan/backend/tune/presets.h"
#include "kirari_vk_backend_spirv.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "spirv_shared.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::lower::test::attr_ints;
using kirari::lower::test::ModelBuilder;

namespace {

kirari::lower::Graph build(const ModelBuilder& model) {
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(model.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

// A 3 × 3 from 16 → c + Relu, then two ResConvs of c channels (3 × 3, residual, LeakyRelu), like DistilDRBA's
// tail; a 1 × 1 from c → 8 + Sigmoid (coopmat, epilogue through shared memory).
ModelBuilder tail_model(std::int64_t c, std::int64_t h = 13, std::int64_t w = 37) {
  ModelBuilder m;
  m.input("x", {1, 16, h, w}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w1", {c, 16, 3, 3}, true, 91);
  add_weight(m, "b1", {c}, true, 92);
  add_weight(m, "w2", {c, c, 3, 3}, true, 93, 0.1F);
  add_weight(m, "b2", {c}, true, 94);
  add_weight(m, "w3", {c, c, 3, 3}, true, 95, 0.1F);
  add_weight(m, "b3", {c}, true, 96);
  add_weight(m, "w4", {8, c, 1, 1}, true, 97);
  add_weight(m, "b4", {8}, true, 98);
  const auto same = attr_ints("pads", {1, 1, 1, 1});
  const auto slope = kirari::lower::test::attr_float("alpha", 0.2F);  // the slope of RIFE's ResConvs
  m.node("Conv", {"x", "w1", "b1"}, {"c1"}, {same}).node("Relu", {"c1"}, {"r1"});
  m.node("Conv", {"r1", "w2", "b2"}, {"c2"}, {same}).node("Add", {"c2", "r1"}, {"s2"});
  m.node("LeakyRelu", {"s2"}, {"r2"}, {slope});
  m.node("Conv", {"r2", "w3", "b3"}, {"c3"}, {same}).node("Add", {"c3", "r2"}, {"s3"});
  m.node("LeakyRelu", {"s3"}, {"r3"}, {slope});
  m.node("Conv", {"r3", "w4", "b4"}, {"c4"}).node("Sigmoid", {"c4"}, {"y"});
  m.output("y", kirari::lower::onnx::kFloat16);
  return m;
}

vk::net::Target rtx_target() {
  return {.f16_storage = true,
          .f16_math = true,
          .matrix_units = true,
          .matrix_first = true,
          .matrix_f16_acc = true,
          .subgroup_size = 32,
          .subgroup_min = 32,
          .subgroup_max = 32,
          .max_shared_memory = 49152,
          .max_workgroup_invocations = 1024};
}

std::vector<std::vector<vk::net::KernelChoice>> all_candidates(const kirari::lower::Graph& graph,
                                                               const vk::net::Target& target) {
  std::vector<std::vector<vk::net::KernelChoice>> out;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k)
    out.push_back(require_value(vk::net::candidates(graph, k, target)));
  return out;
}

bool has_variant(std::span<const vk::net::KernelChoice> options, const std::string& variant) {
  return std::ranges::contains(options, variant, &vk::net::KernelChoice::variant);
}

}  // namespace

// --- Choice of a recipe in place of the table or the deduced choice ---

TEST_CASE("Vulkan recipes: replacement of the table's choice or of the deduced choice",
          "[vk_backend][tune][recipes][no_device]") {
  const kirari::lower::Graph graph = build(tail_model(64));
  vk::net::Target target = rtx_target();
  // A ResConv (64 → 64, 3 × 3): coopmat, its "_tb" twins and c64_wino.
  std::vector<vk::net::KernelChoice> options;
  for (std::size_t k = 0; k < graph.nodes.size() && options.empty(); ++k) {
    auto found = require_value(vk::net::candidates(graph, k, target));
    if (std::ranges::any_of(found, vk::net::cn_wino_choice)) options = std::move(found);
  }
  REQUIRE_FALSE(options.empty());
  REQUIRE(options.front().variant.starts_with("coopmat"));
  // The first coopmat without K split: on this small grid, a split goes first (matrix_fill_first), and a
  // split has no tiled twin.
  const auto unsplit = std::ranges::find_if(options, [](const vk::net::KernelChoice& c) {
    return c.variant.starts_with("coopmat") && vk::net::detail::matrix_tuning(c).split == 1;
  });
  REQUIRE(unsplit != options.end());
  const vk::net::KernelChoice& first = *unsplit;
  CHECK(&vk::net::recipe_choice(target, options.front(), options) == &options.front());
  // Without a recipe, nothing changes.
  CHECK(&vk::net::recipe_choice(target, first, options) == &first);
  // Weights by tiles: the twin, same settings, seventh and eighth at 1.
  target.tile_weights = true;
  const vk::net::KernelChoice& twin = vk::net::recipe_choice(target, first, options);
  REQUIRE(twin.tuning.size() == 8);
  CHECK(twin.variant == first.variant);
  CHECK(twin.tuning[6] == 1);
  CHECK(twin.tuning[7] == 1);
  std::vector<std::uint32_t> padded = first.tuning;
  padded.resize(6, 0);
  CHECK(std::ranges::equal(std::span(twin.tuning).first(6), padded));
  CHECK(&vk::net::recipe_choice(target, twin, options) == &twin);  // already by tiles
  // Vertical Winograd in float16 sums first, at 64 channels too (SPAN, fused gate), large grid included, one
  // row pair and four channel parts first.
  target.wino_cn = true;
  CHECK(vk::net::recipe_choice(target, first, options).variant == "c64_wino");
  const vk::net::KernelChoice& large = vk::net::recipe_choice(target, first, options, 1920ULL * 1088ULL);
  CHECK(large.variant == "c64_wino");
  CHECK(std::ranges::equal(large.tuning, std::array<std::uint32_t, 2>{1, 4}));
  // On a small grid, c64_wino wins there: it goes first.
  CHECK(vk::net::recipe_choice(target, first, options, 13ULL * 37ULL).variant.starts_with("c64_wino"));
  // At 48 channels, cN_wino whatever the choice; the ranks of a table, each preceded by its replacement,
  // without duplicates.
  const kirari::lower::Graph narrow = build(tail_model(48));
  std::vector<vk::net::KernelChoice> options48;
  for (std::size_t k = 0; k < narrow.nodes.size() && options48.empty(); ++k) {
    auto found = require_value(vk::net::candidates(narrow, k, target));
    if (std::ranges::any_of(found, vk::net::cn_wino_choice)) options48 = std::move(found);
  }
  REQUIRE_FALSE(options48.empty());
  const vk::net::KernelChoice& first48 = options48.front();
  REQUIRE(first48.variant.starts_with("coopmat"));
  CHECK(vk::net::recipe_choice(target, first48, options48).variant == "c48_wino");
  const std::vector<vk::net::KernelChoice> ranks{first48, options48.back()};
  const std::vector<vk::net::KernelChoice> tried = vk::net::with_recipes(target, ranks, options48);
  REQUIRE(tried.size() == 3);
  CHECK(tried[0].variant == "c48_wino");
  CHECK(tried[1] == first48);
  CHECK(tried[2] == options48.back());
  // A variant with float sums stays a matrix variant for the tables.
  CHECK(vk::net::matrix_variant({.variant = "c96_wino_f32", .tuning = {1, 3}}));
  CHECK(vk::net::cn_wino_choice({.variant = "c96_wino_f32"}));
  CHECK_FALSE(vk::net::cn_wino_choice({.variant = "coopmat"}));
}

TEST_CASE("Vulkan recipes: no cN_wino first under the checked strict gate",
          "[vk_backend][tune][recipes][no_device]") {
  vk::net::Target target = rtx_target();
  target.wino_cn = true;
  target.tile_weights = true;
  target.store16 = true;
  const auto with = [&](bool strict, bool verify) {
    return vk::net::lowering_recipe_target(target, {.strict = strict, .verify = verify});
  };
  CHECK_FALSE(with(true, true).wino_cn);
  CHECK(with(true, true).tile_weights);  // to the bit, kept
  CHECK(with(true, true).store16);
  CHECK(with(false, true).wino_cn);  // SPAN
  CHECK(with(true, false).wino_cn);  // gate off
}

// --- cN_wino at 96 channels and in float sums ---

TEST_CASE("Vulkan recipes: without cN_wino first, the earlier candidates",
          "[vk_backend][conv][recipes][no_device]") {
  for (const std::int64_t c : {48, 64, 96}) {
    INFO(c << " channels");
    const kirari::lower::Graph graph = build(tail_model(c));
    const vk::net::Target off = rtx_target();
    for (const auto& options : all_candidates(graph, off)) {
      CHECK_FALSE(std::ranges::any_of(options, [](const vk::net::KernelChoice& k) {
        return k.variant.ends_with("_wino_f32") || k.variant == "c96_wino";
      }));
    }
  }
}

TEST_CASE("Vulkan recipes: cN_wino first offers 96 channels and the float sums",
          "[vk_backend][conv][recipes][no_device]") {
  vk::net::Target target = rtx_target();
  target.wino_cn = true;
  for (const std::uint32_t c : vk::net::detail::kWinoFloatChannels) {
    INFO(c << " channels");
    const kirari::lower::Graph graph = build(tail_model(c));
    std::size_t f16 = 0;
    std::size_t f32 = 0;
    for (const auto& options : all_candidates(graph, target)) {
      f16 += has_variant(options, vk::net::detail::cn_wino_variant(c)) ? 1U : 0U;
      f32 += has_variant(options, vk::net::detail::cn_wino_variant(c, true)) ? 1U : 0U;
      for (const vk::net::KernelChoice& k : options) {
        if (!k.variant.ends_with("_wino_f32")) continue;
        CHECK_FALSE(vk::net::low_precision(k));  // kept by the strict gate
        CHECK(c / 16 / k.tuning[1] <= 2U);
        CHECK(vk::net::detail::cn_wino_shared_bytes(c, k.tuning[0], true) <= target.max_shared_memory);
      }
    }
    // The two ResConvs (at 16 channels, the first Conv too if its input arrives in Nhwc16).
    CHECK(f16 >= 2);
    CHECK(f32 >= 2);
  }
  // Float sums do not require the tiles with float16 sums.
  target.matrix_f16_acc = false;
  const kirari::lower::Graph graph = build(tail_model(96));
  std::size_t f32 = 0;
  for (const auto& options : all_candidates(graph, target)) {
    CHECK_FALSE(has_variant(options, "c96_wino"));
    f32 += has_variant(options, "c96_wino_f32") ? 1U : 0U;
  }
  CHECK(f32 == 2);
}

TEST_CASE("Vulkan recipes: names and modules of the cN_wino recipe shapes",
          "[vk_backend][conv][recipes][no_device]") {
  using namespace vk::net::detail;
  CHECK(cn_wino_variant(96) == "c96_wino");
  CHECK(cn_wino_variant(96, true) == "c96_wino_f32");
  CHECK(cn_wino_shader(96, true) == "net_conv_c96_wino_f32");
  CHECK(cn_wino_form("c96_wino") == WinoForm{.channels = 96, .float_sums = false});
  CHECK(cn_wino_form("c48_wino_f32") == WinoForm{.channels = 48, .float_sums = true});
  for (const std::string_view other : {"c80_wino_f32", "c96_wino_f16", "c096_wino_f32", "c_wino_f32"})
    CHECK_FALSE(cn_wino_form(other).has_value());
  // Shared memory counted by the host equal to that of each module.
  const auto check_module = [](std::uint32_t channels, bool float_sums) {
    const auto words = vk::net::spirv::words(cn_wino_shader(channels, float_sums));
    REQUIRE_FALSE(words.empty());
    for (const std::uint32_t pairs : {1U, 2U}) {
      INFO(channels << " channels, " << pairs << " pairs" << (float_sums ? ", float sums" : ""));
      const std::map<std::uint32_t, std::uint32_t> c{
          {30, pairs}, {31, pairs * 32}, {32, 1U}, {41, cn_wino_tile_width(channels, float_sums)}};
      CHECK(spirv_shared_bytes(words, c).value_or(0) == cn_wino_shared_bytes(channels, pairs, float_sums));
    }
  };
  check_module(96, false);
  for (const std::uint32_t c : kWinoFloatChannels) check_module(c, true);
}

TEST_CASE("Vulkan recipes: c96_wino_f32 lowered without a fused gate",
          "[vk_backend][conv][recipes][no_device]") {
  vk::net::Target target = rtx_target();
  target.wino_cn = true;
  const kirari::lower::Graph graph = build(tail_model(96));
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, target));
  std::size_t wino = 0;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto options = require_value(vk::net::candidates(graph, k, target));
    const auto found =
        std::ranges::find(options, std::string("c96_wino_f32"), &vk::net::KernelChoice::variant);
    if (found == options.end()) continue;
    choices[k] = *found;
    ++wino;
  }
  REQUIRE(wino == 2);
  const vk::net::Program program = require_value(vk::net::lower(graph, choices, target));
  CHECK(std::ranges::count(program.dispatches, std::string("net_conv_c96_wino_f32"),
                           &vk::net::Dispatch::shader) == 2);
  for (const vk::net::Dispatch& d : program.dispatches)
    if (d.shader == "net_conv_c96_wino_f32") CHECK(d.constants[35] == 0U);
}

// --- coopmat epilogue in 16-byte writes ---

TEST_CASE("Vulkan recipes: 16-byte writes add their constants to the coopmat only",
          "[vk_backend][conv][recipes][no_device]") {
  const kirari::lower::Graph graph = build(tail_model(64));
  const vk::net::Target off = rtx_target();
  vk::net::Target on = off;
  on.store16 = true;
  const std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, off));
  const vk::net::Program before = require_value(vk::net::lower(graph, choices, off));
  const vk::net::Program after = require_value(vk::net::lower(graph, choices, on));
  REQUIRE(before.dispatches.size() == after.dispatches.size());
  std::size_t coopmat = 0;
  for (std::size_t i = 0; i < before.dispatches.size(); ++i) {
    const vk::net::Dispatch& a = before.dispatches[i];
    const vk::net::Dispatch& b = after.dispatches[i];
    INFO(a.shader);
    if (!a.shader.starts_with("net_conv_coopmat")) {
      CHECK(a == b);
      continue;
    }
    ++coopmat;
    REQUIRE(a.constants.size() == 41);
    REQUIRE(b.constants.size() == 43);
    CHECK(std::ranges::equal(std::span(b.constants).first(41), a.constants));
    CHECK(b.constants[41] == 0U);  // weights in rows
    CHECK(b.constants[42] == 1U);
  }
  CHECK(coopmat > 0);
  // With the weights in columns, B_COLS stays at 1 before STORE16.
  on.weights_columns = true;
  const vk::net::Program cols = require_value(vk::net::lower(graph, choices, on));
  for (const vk::net::Dispatch& d : cols.dispatches) {
    if (!d.shader.starts_with("net_conv_coopmat")) continue;
    REQUIRE(d.constants.size() == 43);
    CHECK(d.constants[41] == 1U);
  }
}

TEST_CASE("Vulkan recipes: separate keys under a lowering recipe", "[vk_backend][recipes][no_device]") {
  vk::DeviceProfile profile{.key = "10de:2782:NVIDIA:620", .stable_key = "10de:2782:NVIDIA"};
  vk::set_lowering_recipe(profile, &vk::net::Target::wino_cn, "wino-cn");
  CHECK(profile.target.wino_cn);
  CHECK(profile.stable_key == "10de:2782:NVIDIA:wino-cn");
  CHECK(profile.key == "10de:2782:NVIDIA:620:wino-cn");
}

// --- On the device ---

// cN_wino recipe forms against the interpreter; c96_wino requires float16 sums, the float forms do not.
// Hidden, in the "coopmat" group of the hardware tests (`ctest -L gpu`), like the one below.
TEST_CASE("Vulkan recipes: cN_wino at 96 channels and with float sums against the interpreter",
          "[.coopmat][vk_backend][net][conv][recipes]") {
  NetRig rig = make_net_rig();
  if (!rig.target.matrix_units)
    SKIP("no cooperative matrices on " << rig.context->caps().device_name
                                       << ": cN_wino recipe shapes not run here");
  rig.target.wino_cn = true;
  constexpr Tolerance kSums16{.rtol = 2e-2F, .atol = 1e-2F};
  for (const std::uint32_t c : vk::net::detail::kWinoFloatChannels) {
    for (const auto& [h, w] : {std::pair<std::int64_t, std::int64_t>{13, 37}, {5, 3}, {8, 64}}) {
      INFO(c << " channels, " << h << " × " << w);
      const kirari::lower::Graph graph = build(tail_model(c, h, w));
      const std::vector<kirari::lower::NamedValue> inputs{
          {"x", test_values(kirari::lower::DataType::F16, {1, 16, h, w}, 43)}};
      const auto defaults = require_value(vk::net::default_choices(graph, rig.target));
      for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
        for (const vk::net::KernelChoice& option : require_value(vk::net::candidates(graph, k, rig.target))) {
          const bool recipe = option.variant.ends_with("_wino_f32") || option.variant == "c96_wino";
          if (!recipe) continue;
          std::vector<vk::net::KernelChoice> choices = defaults;
          choices[k] = option;
          INFO("node " << k << ": " << option.variant << " " << option.tuning[0] << "," << option.tuning[1]);
          check_graph(rig, graph, inputs, option.variant.ends_with("_f32") ? kFp16 : kSums16, choices);
        }
      }
    }
  }
}

// STORE16: each coopmat variant, output bit-identical to the one from before the recipe.
TEST_CASE("Vulkan recipes: 16-byte epilogue identical to the bit on the device",
          "[.coopmat][vk_backend][net][conv][recipes]") {
  NetRig rig = make_net_rig();
  if (!rig.target.matrix_units)
    SKIP("no cooperative matrices on " << rig.context->caps().device_name
                                       << ": 16-byte epilogue not run here");
  for (const std::int64_t c : {48, 64}) {
    INFO(c << " channels");
    const kirari::lower::Graph graph = build(tail_model(c));
    const std::vector<kirari::lower::NamedValue> inputs{
        {"x", test_values(kirari::lower::DataType::F16, {1, 16, 13, 37}, 47)}};
    vk::net::Target off = rig.target;
    off.store16 = false;
    vk::net::Target on = off;
    on.store16 = true;
    const auto defaults = require_value(vk::net::default_choices(graph, off));
    for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
      for (const vk::net::KernelChoice& option : require_value(vk::net::candidates(graph, k, off))) {
        if (!option.variant.starts_with("coopmat")) continue;
        std::vector<vk::net::KernelChoice> choices = defaults;
        choices[k] = option;
        std::string tuning;
        for (const std::uint32_t t : option.tuning) tuning += " " + std::to_string(t);
        INFO("node " << k << ": " << option.variant << tuning);
        rig.target = off;
        const auto a = run_on_device(rig, graph, inputs, choices);
        rig.target = on;
        const auto b = run_on_device(rig, graph, inputs, choices);
        REQUIRE(a.size() == b.size());
        for (std::size_t o = 0; o < a.size(); ++o) CHECK(fingerprint(a[o].f) == fingerprint(b[o].f));
      }
    }
    rig.target = off;
  }
}
