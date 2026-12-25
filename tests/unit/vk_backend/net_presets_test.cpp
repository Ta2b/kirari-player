// Preset tables of the Vulkan autotuner (tune/presets.h): choice of the tables (recorded card, another card,
// neighbour, stale version), search order (cache, card's table, default), short list of an unknown card, and
// no measurement in the default mode, counted by Autotuner::timings().
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/backend/tune/deduced.h"
#include "gpu/vulkan/backend/tune/presets.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk;
using namespace kirari::gpu::vk::test;

namespace {

// A table with a single signature whose ranks are choices: the texts that the table sees live here. card: the
// stable key of the card it was recorded on (DeviceProfile::stable_key); empty, another card.
struct OneLayerTable {
  std::vector<net::KernelChoice> choices;
  std::vector<std::string> tunings;
  std::string candidates;
  std::string cards;
  std::array<net::PresetEntry, 1> entries{};
  net::PresetTable table;

  OneLayerTable(GpuFamily family, std::uint64_t signature, std::vector<net::KernelChoice> ranks,
                std::string set, std::uint32_t lowering = net::kLoweringVersion, std::string card = {})
      : choices(std::move(ranks)), candidates(std::move(set)), cards(std::move(card)) {
    tunings.reserve(choices.size());
    entries[0].signature = signature;
    for (std::size_t i = 0; i < choices.size() && i < net::kPresetRanks; ++i) {
      tunings.push_back(net::tuning_text(choices[i]));
      entries[0].ranked[i] = {.variant = choices[i].variant,
                              .tuning = tunings.back(),
                              .relative = 1.0 + (0.1 * static_cast<double>(i))};
    }
    table = {
        .family = family, .candidates = candidates, .lowering = lowering, .entries = entries, .cards = cards};
  }
  OneLayerTable(const OneLayerTable&) = delete;
  OneLayerTable& operator=(const OneLayerTable&) = delete;
};

// A 3 × 3 Conv from 8 to 16 channels: several variants, even under lavapipe.
kirari::lower::Graph conv_graph(std::int64_t channels = 8, std::int64_t side = 16) {
  kirari::lower::test::ModelBuilder m;
  m.input("x", {1, channels, side, side});
  m.weight("w", {16, channels, 3, 3}, std::vector<float>(static_cast<std::size_t>(16 * channels * 9), 0.02F));
  m.node("Conv", {"x", "w"}, {"y"}, {kirari::lower::test::attr_ints("pads", {1, 1, 1, 1})}).output("y");
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

}  // namespace

TEST_CASE("Preset tables: recorded card, another card and stale tables",
          "[vk_backend][autotune][no_device]") {
  const std::array<net::PresetEntry, 0> none{};
  constexpr std::string_view k4070Ti = "10de:2782:NVIDIA";
  const std::array<net::PresetTable, 4> tables{{
      {.family = GpuFamily::NvidiaAda,
       .candidates = "c13",
       .lowering = 18,
       .entries = none,
       .cards = "10de:2782:NVIDIA 10de:2782:NVIDIA:ecritures-16o"},
      {.family = GpuFamily::NvidiaAda,
       .candidates = "c12",
       .lowering = 18,
       .entries = none,
       .cards = k4070Ti},
      {.family = GpuFamily::NvidiaTuring, .candidates = "c13", .lowering = 17, .entries = none},
      {.family = GpuFamily::AmdBeforeRdna3,
       .driver = DriverKind::Radv,
       .candidates = "c13",
       .lowering = 18,
       .entries = none,
       .cards = "1002:743f:radv"},
  }};
  // The recorded card, under any driver or lowering suffix: its table, without measurement.
  for (const std::string_view card : {k4070Ti, std::string_view("10de:2782:NVIDIA:ecritures-16o:poids")}) {
    const auto ada =
        net::select_presets(tables, GpuFamily::NvidiaAda, DriverKind::NvidiaProprietary, card, "c13", 18);
    CHECK(ada.own == &tables[0]);
    CHECK(ada.other_card == nullptr);
    REQUIRE(ada.ignored.size() == 1);  // that of c12
    CHECK(ada.ignored[0].find("c12") != std::string::npos);
  }
  // Another Ada card (RTX 4090, 10de:2684): the 4070 Ti's table is named, not taken.
  const auto other = net::select_presets(tables, GpuFamily::NvidiaAda, DriverKind::NvidiaProprietary,
                                         "10de:2684:NVIDIA", "c13", 18);
  CHECK(other.own == nullptr);
  CHECK(other.other_card == &tables[0]);
  CHECK(net::describe(other, GpuFamily::NvidiaAda).find("not taken") != std::string::npos);
  // Ampere and Blackwell: Ada's table does not concern them.
  for (const GpuFamily family : {GpuFamily::NvidiaAmpere, GpuFamily::NvidiaBlackwell}) {
    const auto none_here =
        net::select_presets(tables, family, DriverKind::NvidiaProprietary, "10de:2206:NVIDIA", "c13", 18);
    CHECK(none_here.own == nullptr);
    CHECK(none_here.other_card == nullptr);
    CHECK(net::describe(none_here, family).find("no preset table") != std::string::npos);
  }
  // A table of another lowering is ignored, and reported.
  const auto turing = net::select_presets(tables, GpuFamily::NvidiaTuring, DriverKind::NvidiaProprietary,
                                          "10de:1e07:NVIDIA", "c13", 18);
  CHECK(turing.own == nullptr);
  CHECK(turing.other_card == nullptr);
  CHECK(turing.ignored.size() == 1);
  // An RX 6600 (RDNA 2, 1002:73ff) does not take the RX 6500's table, recorded under RADV only.
  const auto rx6600 =
      net::select_presets(tables, GpuFamily::AmdBeforeRdna3, DriverKind::Radv, "1002:73ff:radv", "c13", 18);
  CHECK(rx6600.own == nullptr);
  CHECK(rx6600.other_card == &tables[3]);
  CHECK(net::select_presets(tables, GpuFamily::AmdBeforeRdna3, DriverKind::Radv, "1002:743f:radv", "c13", 18)
            .own == &tables[3]);
  CHECK(net::select_presets(tables, GpuFamily::AmdBeforeRdna3, DriverKind::AmdProprietary, "1002:743f:amd",
                            "c13", 18)
            .own == nullptr);
}

TEST_CASE("Preset tables: the shipped tables serve the cards they were recorded on",
          "[vk_backend][autotune][no_device]") {
  for (const net::PresetTable& table : net::preset_tables()) {
    INFO(name(table.family) << ": " << table.cards);
    CHECK_FALSE(table.cards.empty());
  }
  const net::PresetTable empty{.family = GpuFamily::NvidiaAda};
  CHECK_FALSE(net::records_card(empty, "10de:2782:NVIDIA"));
  const net::PresetTable ada{.family = GpuFamily::NvidiaAda, .cards = "10de:2782:NVIDIA"};
  CHECK(net::records_card(ada, "10de:2782:NVIDIA:615.78.08"));
  CHECK_FALSE(net::records_card(ada, "10de:2705:NVIDIA"));  // RTX 4070 Ti SUPER
  CHECK_FALSE(net::records_card(ada, "10de:27820:NVIDIA"));
  CHECK_FALSE(net::records_card(ada, ""));
}

// The shipped tables and the users' caches are looked up by signature: a change of this value loses them all,
// without another test seeing it.
TEST_CASE("Preset tables: the signature of a layer does not move", "[vk_backend][autotune][no_device]") {
  CHECK(net::layer_signature(conv_graph(), 0) == 0x7f8f4f71e72678c3ULL);
}

TEST_CASE("Preset tables: ranks of a signature among the candidates", "[vk_backend][autotune][no_device]") {
  const std::array<net::PresetEntry, 1> entries{{
      {.signature = 7, .ranked = {{{"coopmat", "64,2", 1.0}, {"absent", "", 1.1}, {"pix", "x", 1.2}}}},
  }};
  const net::PresetTable table{
      .family = GpuFamily::NvidiaAda, .candidates = "c13", .lowering = 18, .entries = entries};
  const std::vector<net::KernelChoice> candidates{{.variant = "direct", .tuning = {}},
                                                  {.variant = "coopmat", .tuning = {64, 2}},
                                                  {.variant = "pix", .tuning = {4}}};
  // The one absent from the candidates and the unreadable settings are ignored; the table's order is kept.
  const auto ranks = net::ranked_choices(table, 7, candidates);
  REQUIRE(ranks.size() == 1);
  CHECK(ranks[0] == candidates[1]);
  CHECK(net::ranked_choices(table, 8, candidates).empty());
}

TEST_CASE("Preset tables: the gain a table recorded for an announced choice",
          "[vk_backend][autotune][no_device]") {
  const std::array<net::PresetEntry, 2> entries{{
      {.signature = 7,
       .ranked = {{{"c96_wino_f32", "1,6", 1.0}, {"coopmat", "2,4,1", 1.3}, {"coopmat", "1,2", 1.2}}}},
      {.signature = 8, .ranked = {{{"coopmat_acc16", "1,2", 1.0}, {"c64_wino", "1,1", 1.1}}}},
  }};
  const net::PresetTable table{
      .family = GpuFamily::NvidiaAda, .candidates = "c13", .lowering = 18, .entries = entries};
  const net::KernelChoice wino{.variant = "c96_wino_f32", .tuning = {1, 6}};
  const auto gain = net::table_gain(table, 7, wino, net::announced_precision);
  REQUIRE(gain);
  CHECK(gain->chosen == 1.0);
  CHECK(gain->exact == 1.2);  // the best rank without float16 rounding
  // No rank without float16 rounding, or a choice the table does not rank: nothing to quantify.
  CHECK_FALSE(
      net::table_gain(table, 8, {.variant = "coopmat_acc16", .tuning = {1, 2}}, net::announced_precision));
  CHECK_FALSE(
      net::table_gain(table, 7, {.variant = "c96_wino_f32", .tuning = {2, 6}}, net::announced_precision));
  CHECK_FALSE(net::table_gain(table, 9, wino, net::announced_precision));
}

TEST_CASE("Preset tables: the variants on cooperative matrices", "[vk_backend][autotune][no_device]") {
  CHECK(net::matrix_variant({.variant = "coopmat", .tuning = {1, 8}}));
  CHECK(net::matrix_variant({.variant = "c64_wino", .tuning = {}}));
  CHECK_FALSE(net::matrix_variant({.variant = "winograd_tiles", .tuning = {}}));
  CHECK_FALSE(net::matrix_variant({.variant = "direct", .tuning = {4, 64}}));
}

TEST_CASE("Autotuner: search order without measurement", "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  const DeviceProfile profile = profile_device(*rig.context);
  const kirari::lower::Graph graph = conv_graph();
  const auto options = require_value(net::candidates(graph, 0, profile.target));
  std::vector<net::KernelChoice> floats;
  std::ranges::copy_if(options, std::back_inserter(floats), [&](const net::KernelChoice& c) {
    return c != options.front() && !net::low_precision(c);
  });
  INFO(options.size() << " candidates, " << floats.size() << " with float sums besides the first");
  REQUIRE(floats.size() >= 2);
  const std::uint64_t signature = net::layer_signature(graph, 0);
  const std::string cset = net::candidate_set(profile.target);
  const net::TunerOptions tables_only{.mode = net::TuneMode::Tables};

  // Without a table: the family's deduced choice, without timing anything.
  {
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, tables_only, {});
    const net::KernelChoice chosen = require_value(tuner.choose(graph, 0, options, "test"));
    const net::KernelChoice& deduced = net::deduced_choice(profile.target, options);
    // A mismatching deduced choice gives way to the direct kernel; lavapipe computes correctly, it stays.
    CHECK(chosen == deduced);
    CHECK(tuner.defaulted() == 1);
    CHECK(tuner.timings() == 0);
    CHECK(tuner.measured() == 0);
  }
  // "Check kernels" unchecked, under the strict gate: nothing is compared, and only float sums remain.
  {
    const net::TunerOptions unchecked{.strict = true, .verify = false, .mode = net::TuneMode::Tables};
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, unchecked, {});
    const net::KernelChoice chosen = require_value(tuner.choose(graph, 0, options, "test"));
    CHECK_FALSE(net::low_precision(chosen));
    CHECK(tuner.rejected() == 0);
    CHECK(tuner.timings() == 0);
  }
  // The family's table: its first rank, checked, without measurement.
  const OneLayerTable own(profile.family, signature, {floats[0], floats[1]}, cset, net::kLoweringVersion,
                          profile.stable_key);
  {
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, tables_only,
                         std::span(&own.table, 1));
    CHECK(require_value(tuner.choose(graph, 0, options, "test")) == floats[0]);
    CHECK(tuner.from_table() == 1);
    CHECK(tuner.reverified() == 1);
    CHECK(tuner.timings() == 0);
  }
  // The user cache goes before the table.
  const std::filesystem::path file =
      kirari::test::scratch_root() /
      std::format("kirari-presets-{}.tsv", std::chrono::steady_clock::now().time_since_epoch().count());
  {
    std::ofstream out(file);
    out << std::format("{}|test|{:016x}|{}\t{}\t{}\t{}\n", profile.stable_key, signature, cset,
                       floats[1].variant, net::tuning_text(floats[1]), profile.driver_build);
  }
  {
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, file, tables_only,
                         std::span(&own.table, 1));
    CHECK(require_value(tuner.choose(graph, 0, options, "test")) == floats[1]);
    CHECK(tuner.cached() == 1);
    CHECK(tuner.from_table() == 0);
    CHECK(tuner.timings() == 0);
  }
  std::filesystem::remove(file);
  // The card's table before any other: an Ampere recorded in its own table does not read Ada's.
  DeviceProfile ampere = profile;
  ampere.family = GpuFamily::NvidiaAmpere;
  const OneLayerTable ampere_own(GpuFamily::NvidiaAmpere, signature, {floats[1]}, cset, net::kLoweringVersion,
                                 profile.stable_key);
  const OneLayerTable ada(GpuFamily::NvidiaAda, signature, {floats[0]}, cset);
  {
    const std::array<net::PresetTable, 2> both{ada.table, ampere_own.table};
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, ampere, {}, tables_only, both);
    CHECK(require_value(tuner.choose(graph, 0, options, "test")) == floats[1]);
    CHECK(tuner.from_table() == 1);
  }
}

// prepare() foresees what choose() compares first with the direct kernel, from the deduced rule, the card's
// table or the user cache: choose() is left no pipeline to create by itself.
TEST_CASE("Autotuner: the pipelines of the layer checks are ready before the choice",
          "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const DeviceProfile profile = profile_device(*rig.context);
  kirari::lower::test::ModelBuilder m;
  m.input("x", {1, 16, 32, 32}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w", {16, 16, 3, 3}, true, 91, 0.05F);
  m.node("Conv", {"x", "w"}, {"y"}, {kirari::lower::test::attr_ints("pads", {1, 1, 1, 1})});
  m.output("y", kirari::lower::onnx::kFloat16);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  const std::array<std::vector<net::KernelChoice>, 1> options{
      require_value(net::candidates(graph, 0, profile.target))};
  std::vector<net::KernelChoice> checked;  // the direct kernel is its own reference
  std::ranges::copy_if(options[0], std::back_inserter(checked),
                       [](const net::KernelChoice& c) { return c.variant != "direct"; });
  REQUIRE(checked.size() >= 2);
  const std::uint64_t signature = net::layer_signature(graph, 0);
  const std::string cset = net::candidate_set(profile.target);
  const OneLayerTable own(profile.family, signature, {checked[0]}, cset, net::kLoweringVersion,
                          profile.stable_key);
  const std::span table(&own.table, 1);
  const std::filesystem::path file =
      kirari::test::scratch_root() /
      std::format("kirari-ready-{}.tsv", std::chrono::steady_clock::now().time_since_epoch().count());
  const auto cached_under = [&](std::string_view driver) {
    std::ofstream(file) << std::format("{}|test|{:016x}|{}\t{}\t{}\t{}\n", profile.stable_key, signature,
                                       cset, checked[1].variant, net::tuning_text(checked[1]), driver);
    return file;
  };
  // The choice, and the pipelines created before it.
  const auto chosen = [&](const std::filesystem::path& cache, std::span<const net::PresetTable> tables,
                          bool verify = true) {
    release_pipelines(rig);
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, cache,
                         {.verify = verify, .mode = net::TuneMode::Tables}, tables);
    tuner.prepare(graph, options, "test");
    const std::size_t ready = rig.pipelines->size();
    net::KernelChoice choice = require_value(tuner.choose(graph, 0, options[0], "test"));
    CHECK(tuner.rejected() == 0);
    CHECK(rig.pipelines->size() == ready);
    return std::pair(std::move(choice), ready);
  };
  const auto deduced = chosen({}, {});
  CHECK((deduced.second >= 2) == (deduced.first.variant != "direct"));
  const auto ranked = chosen({}, table);
  CHECK(ranked.first == checked[0]);
  CHECK(ranked.second >= 2);
  // Under another driver, a cached choice is checked again, but a reduced precision one is not taken back.
  const auto updated = chosen(cached_under("another driver"), table);
  CHECK(updated.first == (net::low_precision(checked[1]) ? checked[0] : checked[1]));
  CHECK(updated.second >= 2);
  // Nothing to compare: nothing to create.
  CHECK(chosen(cached_under(profile.driver_build), table) == std::pair(checked[1], std::size_t{0}));
  CHECK(chosen({}, table, false).second == 0);
  std::filesystem::remove(file);
}

// A card that no table records takes the family's rule as it is, float16 sums included: without them, SPAN
// takes twice the time on the reference card. lavapipe has no matrices: the target announces them and the
// float16 candidate goes before the real ones. Checked, the rule tries it, which counts one refusal, then
// falls back; unchecked, it takes it.
TEST_CASE("Autotuner: off the tables, the deduced choice keeps the float16 sums", "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  DeviceProfile profile = profile_device(*rig.context);
  constexpr std::int64_t kChannels = 16;
  constexpr std::int64_t kSide = 128;
  const kirari::lower::Graph graph = conv_graph(kChannels, kSide);
  auto options = require_value(net::candidates(graph, 0, profile.target));
  options.insert(options.begin(), {.variant = "coopmat_acc16", .tuning = {4, 8, 0, 0, 1, 0, 1, 1}});
  profile.target.matrix_units = true;
  REQUIRE(net::low_precision(net::deduced_choice(profile.target, options,
                                                 static_cast<std::uint64_t>(kSide * kSide), kChannels, 16)));
  net::Autotuner checked(*rig.context, *rig.memory, *rig.pipelines, profile, {},
                         net::TunerOptions{.mode = net::TuneMode::Tables}, {});
  CHECK_FALSE(net::low_precision(require_value(checked.choose(graph, 0, options, "test"))));
  CHECK(checked.rejected() == 1);
  CHECK(checked.defaulted() == 1);
  net::Autotuner unchecked(*rig.context, *rig.memory, *rig.pipelines, profile, {},
                           net::TunerOptions{.verify = false, .mode = net::TuneMode::Tables}, {});
  CHECK(require_value(unchecked.choose(graph, 0, options, "test")).variant == "coopmat_acc16");
}

// The float-sum candidates: none of the reduced precision variants, coopmat_acc16 kept only on request.
TEST_CASE("Deduced choice: float sums on a card with matrices", "[vk_backend][autotune][no_device]") {
  const net::Target target{.matrix_units = true};
  const std::vector<net::KernelChoice> candidates{
      {.variant = "coopmat_acc16", .tuning = {4, 8, 0, 0, 1, 0, 1, 1}},
      {.variant = "coopmat", .tuning = {1, 4, 0, 1, 1, 0, 1, 1}},
      {.variant = "c64_wino", .tuning = {1, 4}},
      {.variant = "direct", .tuning = {4, 64}},
  };
  CHECK(net::low_precision(net::deduced_choice(target, candidates, 960 * 540, 64)));
  const std::vector<net::KernelChoice> floats = net::float_sums(candidates);
  CHECK(std::ranges::none_of(floats, net::low_precision));
  const net::KernelChoice& deduced = net::deduced_choice(target, floats, 960 * 540, 64);
  CHECK(deduced.variant == "coopmat");
  CHECK(net::float_sums(candidates, true).front().variant == "coopmat_acc16");
}

// A depthwise Conv only has its settings, without a direct kernel to compare with: the table's rank is taken
// as is, like the deduced choice, instead of being refused ("mismatching" output) in favour of the first
// setting.
TEST_CASE("Autotuner: table of a depthwise Conv, without a direct kernel", "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  kirari::lower::test::ModelBuilder m;
  m.input("x", {2, 8, 9, 13}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w1", {16, 8, 1, 1}, true, 91, 0.2F);
  add_weight(m, "w2", {16, 1, 3, 3}, true, 93, 0.3F);
  m.node("Conv", {"x", "w1"}, {"c1"});
  m.node("Conv", {"c1", "w2"}, {"y"},
         {kirari::lower::test::attr_ints("pads", {1, 1, 1, 1}), kirari::lower::test::attr_int("group", 16)});
  m.output("y", kirari::lower::onnx::kFloat16);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  const DeviceProfile profile = profile_device(*rig.context);
  std::size_t node = graph.nodes.size();
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto c = require_value(net::candidates(graph, k, profile.target));
    if (c.front().variant == "depthwise") node = k;
  }
  REQUIRE(node < graph.nodes.size());
  const auto options = require_value(net::candidates(graph, node, profile.target));
  REQUIRE(options.size() >= 2);
  REQUIRE(std::ranges::none_of(options, [](const net::KernelChoice& c) { return c.variant == "direct"; }));
  const OneLayerTable own(profile.family, net::layer_signature(graph, node),
                          {options.back(), options.front()}, net::candidate_set(profile.target),
                          net::kLoweringVersion, profile.stable_key);
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {},
                       net::TunerOptions{.mode = net::TuneMode::Tables}, std::span(&own.table, 1));
  CHECK(require_value(tuner.choose(graph, node, options, "test")) == options.back());
  CHECK(tuner.from_table() == 1);
  CHECK(tuner.rejected() == 0);
}

TEST_CASE("Autotuner: stale table or another card's table ignored", "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  const DeviceProfile profile = profile_device(*rig.context);
  const kirari::lower::Graph graph = conv_graph();
  const auto options = require_value(net::candidates(graph, 0, profile.target));
  const auto chosen = std::ranges::find_if(
      options, [&](const net::KernelChoice& c) { return c != options.front() && !net::low_precision(c); });
  REQUIRE(chosen != options.end());
  const std::uint64_t signature = net::layer_signature(graph, 0);
  const std::string cset = net::candidate_set(profile.target);

  // A table of another lowering or another candidates version: ignored, reported in the log, and the default
  // candidate serves.
  for (const auto& [candidates, lowering] :
       {std::pair{cset, net::kLoweringVersion - 1}, std::pair{cset + "x", net::kLoweringVersion}}) {
    const OneLayerTable stale(profile.family, signature, {*chosen}, candidates, lowering, profile.stable_key);
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {},
                         net::TunerOptions{.mode = net::TuneMode::Tables}, std::span(&stale.table, 1));
    CHECK(require_value(tuner.choose(graph, 0, options, "test")) == options.front());
    CHECK(tuner.from_table() == 0);
    CHECK(tuner.defaulted() == 1);
    REQUIRE(tuner.decisions().size() == 1);
    CHECK(tuner.decisions()[0].find("ignored") != std::string::npos);
  }

  // An Ampere without a table, or an Ada card other than the recorded one, does not take Ada's table without
  // measurement: the default (the reference card's ranks may be slower elsewhere, docs/engines.md).
  const OneLayerTable ada(GpuFamily::NvidiaAda, signature, {*chosen}, cset, net::kLoweringVersion,
                          "10de:2782:NVIDIA");
  for (const GpuFamily family : {GpuFamily::NvidiaAmpere, GpuFamily::NvidiaAda, GpuFamily::NvidiaTuring}) {
    INFO(name(family));
    DeviceProfile other = profile;
    other.family = family;
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, other, {},
                         net::TunerOptions{.mode = net::TuneMode::Tables}, std::span(&ada.table, 1));
    CHECK(require_value(tuner.choose(graph, 0, options, "test")) == options.front());
    CHECK(tuner.from_table() == 0);
    CHECK(tuner.defaulted() == 1);
    CHECK(tuner.timings() == 0);
  }
}

TEST_CASE("Autotuner: a measured layer goes to the cache with its ranks", "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  const DeviceProfile profile = profile_device(*rig.context);
  const kirari::lower::Graph graph = conv_graph();
  const auto options = require_value(net::candidates(graph, 0, profile.target));
  const std::filesystem::path file =
      kirari::test::scratch_root() /
      std::format("kirari-measured-{}.tsv", std::chrono::steady_clock::now().time_since_epoch().count());
  // The full autotuner sets the card's own table aside: every candidate is timed.
  const OneLayerTable own(profile.family, net::layer_signature(graph, 0), {options.back()},
                          net::candidate_set(profile.target), net::kLoweringVersion, profile.stable_key);
  net::Autotuner tuner(
      *rig.context, *rig.memory, *rig.pipelines, profile, file,
      {.warmup = 1, .passes = 2, .repeats = 1, .keep_within = 1e9, .mode = net::TuneMode::Full},
      std::span(&own.table, 1));
  const net::KernelChoice chosen = require_value(tuner.choose(graph, 0, options, "test"));
  CHECK(tuner.measured() == 1);
  CHECK(tuner.from_table() == 0);
  CHECK(tuner.timings() >= options.size());
  // The measurement goes to the cache with its lowering and its ranks, which tools/vk/presets_from_cache.py
  // reads.
  require_ok(tuner.save());
  std::ifstream in(file);
  std::string line;
  REQUIRE(std::getline(in, line));
  std::vector<std::string> cells;
  for (const auto part : std::views::split(line, '\t')) cells.emplace_back(part.begin(), part.end());
  REQUIRE(cells.size() == 6);
  CHECK(cells[1] == chosen.variant);
  CHECK(cells[4] == std::to_string(net::kLoweringVersion));
  CHECK(cells[5].starts_with(std::format("{}/{}/", chosen.variant, net::tuning_text(chosen))));
  CHECK(std::ranges::count(cells[5], ';') <= static_cast<std::ptrdiff_t>(net::kPresetRanks) - 1);
  in.close();
  std::filesystem::remove(file);
}

TEST_CASE("Deduced choice: the family's rule without measurement", "[vk_backend][autotune][no_device]") {
  using net::KernelChoice;
  const KernelChoice direct{.variant = "direct", .tuning = {2, 64}};
  const KernelChoice packed{.variant = "direct_f16p", .tuning = {2, 64}};
  const KernelChoice packed_two{.variant = "direct_f16p", .tuning = {2, 64, 2}};
  const KernelChoice packed_four{.variant = "direct_f16p", .tuning = {2, 64, 4}};
  const KernelChoice wino{.variant = "winograd", .tuning = {1, 64}};
  const KernelChoice wino_packed{.variant = "winograd_f16p", .tuning = {1, 64}};
  const KernelChoice matrix{.variant = "coopmat", .tuning = {2, 4}};
  net::Target plain;
  // Without matrices, on a small grid (or unknown pixels): Winograd in packed fp16 first, then in float, then
  // the packed direct kernel with one pixel.
  const std::array all{direct, packed, packed_two, packed_four, wino, wino_packed};
  CHECK(net::deduced_choice(plain, all) == wino_packed);
  CHECK(net::deduced_choice(plain, all, 68 * 120) == wino_packed);
  const std::array floats{direct, wino};
  CHECK(net::deduced_choice(plain, floats) == wino);
  const std::array no_wino{direct, packed, packed_two};
  CHECK(net::deduced_choice(plain, no_wino) == packed);
  // Medium grid, or large with fewer than 64 channels: the packed direct kernel with one pixel; large with 64
  // channels and more: with four.
  CHECK(net::deduced_choice(plain, all, 136 * 240, 64) == packed);
  CHECK(net::deduced_choice(plain, all, 540 * 960, 32) == packed);
  CHECK(net::deduced_choice(plain, all, 540 * 960, 64) == packed_four);
  CHECK(net::deduced_choice(plain, no_wino, 540 * 960, 64) == packed);
  CHECK(net::deduced_choice(plain, floats, 540 * 960, 64) == direct);
  const std::array one_pixel{direct, packed};
  CHECK(net::deduced_choice(plain, one_pixel) == packed);
  const std::array only_direct{direct};
  CHECK(net::deduced_choice(plain, only_direct) == direct);
  // A family outside the tables takes them too, its direct kernel first among the candidates: each layer is
  // checked against it.
  net::Target unlisted;
  unlisted.matrix_units = true;
  const std::vector<net::KernelChoice> direct_first{
      {.variant = "direct", .tuning = {4, 64}}, {.variant = "coopmat", .tuning = {1, 4, 0, 1, 1, 0, 1, 1}}};
  CHECK(net::deduced_choice(unlisted, direct_first, 960 * 540, 64, 64).variant == "coopmat");
  // Matrix units first (Target::matrix_first): the first matrix candidate stays.
  net::Target matrices;
  matrices.matrix_first = true;
  const std::array with_matrix{matrix, direct, packed_two};
  CHECK(net::deduced_choice(matrices, with_matrix) == matrix);
  // Float sums on a large grid: the direct kernel with four pixels, two on Intel Gen12
  // (Target::direct_two_pixels), where four spill.
  const KernelChoice direct_two{.variant = "direct", .tuning = {2, 64, 2}};
  const KernelChoice direct_four{.variant = "direct", .tuning = {2, 64, 4}};
  const std::array float_pixels{direct, direct_two, direct_four};
  CHECK(net::deduced_choice(plain, float_pixels, 540 * 960, 16) == direct_four);
  net::Target gen12 = plain;
  gen12.direct_two_pixels = true;
  CHECK(net::deduced_choice(gen12, float_pixels, 540 * 960, 16) == direct_two);
  // A 1 × 1 with 32 channels and more: the tiled conv, its channels passed separately (pointwise_channels),
  // like TemporalFix (48 → 48 at 6 × 135 × 240, 64 → 64 at 6 × 34 × 60); without them, or under 32, the
  // direct kernel with eight quads. Matrices first stay in front.
  const KernelChoice eight{.variant = "direct_f16p", .tuning = {8, 64}};
  const KernelChoice tiled_wide{.variant = "tiled", .tuning = {16, 128, 2, 0, 1}};
  const KernelChoice tiled_mid{.variant = "tiled", .tuning = {8, 128, 1, 0, 1}};
  const std::array pointwise{direct, packed, eight, tiled_wide, tiled_mid};
  CHECK(net::deduced_choice(plain, pointwise, 6 * 135 * 240, 0, 48) == eight);
  CHECK(net::deduced_choice(plain, pointwise, 6 * 135 * 240, 0, 48, 48) == tiled_wide);
  CHECK(net::deduced_choice(plain, pointwise, 6 * 34 * 60, 0, 64, 64) == tiled_mid);
  CHECK(net::deduced_choice(plain, pointwise, 6 * 135 * 240, 0, 48, 16) == eight);
  // Medium grid: the tiles from 32 channels on (block 2 of DistilDRBA, 48 → 96 at 120 × 68); small grid (32 ×
  // 32 pixels at most): 64 channels and the K slices.
  const KernelChoice tiled_split{.variant = "tiled", .tuning = {4, 64, 1, 0, 8}};
  const std::array mid_grid{direct, packed, wino_packed, tiled_mid, tiled_split};
  CHECK(net::deduced_choice(plain, mid_grid, 120 * 68, 48, 96) == tiled_mid);
  CHECK(net::deduced_choice(plain, mid_grid, 6 * 60 * 34, 32, 64) == tiled_mid);
  CHECK(net::deduced_choice(plain, mid_grid, 30 * 30, 48, 96) == wino_packed);
  CHECK(net::deduced_choice(plain, mid_grid, 30 * 30, 64, 64) == tiled_split);
  // The tiled conv reads sixteen channels per step: 24 count as 32 (TemporalFix, 24 → 48). Sixteen are enough
  // for 32 outputs and more.
  CHECK(net::deduced_choice(plain, mid_grid, 120 * 68, 24, 48) == tiled_mid);
  CHECK(net::deduced_choice(plain, mid_grid, 120 * 68, 16, 96) == tiled_mid);
  CHECK(net::deduced_choice(plain, mid_grid, 120 * 68, 15, 32) == tiled_mid);
  CHECK(net::deduced_choice(plain, mid_grid, 120 * 68, 16, 16) == wino_packed);
  // A fused DepthToSpace spreads the pixels that the conv computes (DistilDRBA, end of block 0: 192 → 208 at
  // 17 × 30, stored at 68 × 120).
  CHECK(net::deduced_choice(plain, mid_grid, 68 * 120, 192, 208, 0, 1, 16) == tiled_split);
  // NVIDIA's driver (Target::nvidia_tiles): settings of its own for the 3 × 3, sixteen channels enough for
  // the encoders' 16 → 16; the 1 × 1 keep the common ones.
  net::Target nvidia = plain;
  nvidia.nvidia_tiles = true;
  const auto tiled = [](std::vector<std::uint32_t> tuning) {
    return KernelChoice{.variant = "tiled", .tuning = std::move(tuning)};
  };
  const std::vector<KernelChoice> own{direct,
                                      wino_packed,
                                      tiled({8, 64, 2, 0, 4}),
                                      tiled({8, 128, 1, 0, 1}),
                                      tiled({8, 128, 2, 0, 1}),
                                      tiled({16, 128, 2, 0, 1}),
                                      tiled({16, 128, 4, 0, 1}),
                                      tiled({8, 128, 1, 0, 1, 2}),
                                      tiled({8, 128, 2, 0, 1, 2}),
                                      tiled({16, 128, 2, 0, 1, 2})};
  struct Layer {
    std::uint64_t pixels;
    std::uint32_t channels, outputs;
    std::size_t choice;  // in own
  };
  for (const auto& [pixels, channels, outputs, choice] : {Layer{17 * 30, 192, 192, 2},      // DistilDRBA
                                                          Layer{34 * 60, 128, 128, 3},      // RIFE
                                                          Layer{68 * 120, 96, 96, 4},       //
                                                          Layer{136 * 240, 64, 64, 7},      //
                                                          Layer{136 * 240, 28, 48, 6},      //
                                                          Layer{272 * 480, 32, 32, 7},      //
                                                          Layer{544 * 960, 16, 16, 8},      //
                                                          Layer{6 * 540 * 960, 25, 32, 8},  // TemporalFix
                                                          Layer{540 * 960, 48, 48, 6},      // SPAN
                                                          Layer{540 * 960, 64, 64, 9}}) {   //
    CAPTURE(pixels, channels, outputs);
    CHECK(net::deduced_choice(nvidia, own, pixels, channels, outputs) == own[choice]);
  }
  CHECK(net::deduced_choice(nvidia, own, 540 * 960, 0, 48, 192) == own[5]);
  CHECK(net::deduced_choice(nvidia, own, 120 * 68, 16, 8) == wino_packed);
  // Under one quad of outputs (TemporalFix's confidence, 32 → 1 at 6 × 960 × 540): neither tiles nor four
  // pixels, the direct kernel with one pixel; unknown outputs, or one quad and more: the tiles.
  const KernelChoice one_quad{.variant = "direct", .tuning = {1, 64}};
  const KernelChoice one_quad_four{.variant = "direct", .tuning = {1, 64, 4}};
  const KernelChoice tiled_large{.variant = "tiled", .tuning = {8, 128, 2, 0, 1}};
  const std::array confidence{one_quad, one_quad_four, tiled_large};
  CHECK(net::deduced_choice(plain, confidence, 6 * 960 * 540, 32, 1) == one_quad);
  CHECK(net::deduced_choice(plain, confidence, 6 * 960 * 540, 32, 0) == tiled_large);
  CHECK(net::deduced_choice(plain, confidence, 6 * 960 * 540, 32, 4) == tiled_large);
  const std::array confidence_no_tiles{one_quad, one_quad_four};
  CHECK(net::deduced_choice(plain, confidence_no_tiles, 6 * 960 * 540, 32, 0) == one_quad_four);
  const std::array matrix_pointwise{matrix, direct, tiled_wide};
  CHECK(net::deduced_choice(matrices, matrix_pointwise, 6 * 135 * 240, 0, 48, 48) == matrix);
  // Large grid with matrices: the halo tiles in float16 sums, except on RDNA 3
  // (Target::matrix_f16_sums_wide), where ACO spills their registers: the same tile in float sums.
  const KernelChoice halo16{.variant = "coopmat_acc16", .tuning = {4, 8, 0, 0, 1, 0, 1, 1}};
  const KernelChoice halo32{.variant = "coopmat", .tuning = {4, 8, 0, 0, 1, 0, 1, 1}};
  const KernelChoice halo_direct{.variant = "coopmat", .tuning = {1, 4, 0, 1, 1, 0, 1, 1}};
  net::Target units;
  units.matrix_units = true;
  const std::array big{direct, halo16, halo32, halo_direct};
  CHECK(net::deduced_choice(units, big, 540 * 960, 64, 64) == halo16);
  net::Target rdna3 = units;
  rdna3.matrix_f16_sums_wide = true;
  CHECK(net::deduced_choice(rdna3, big, 540 * 960, 64, 64) == halo32);
  const std::array no_halo32{direct, halo16, halo_direct};
  CHECK(net::deduced_choice(rdna3, no_halo32, 540 * 960, 64, 64) == halo16);
  // A shared memory too small for its eight subgroups: four, before the single tile.
  const KernelChoice four16{.variant = "coopmat_acc16", .tuning = {4, 4, 0, 0, 1, 0, 1, 1}};
  const KernelChoice four32{.variant = "coopmat", .tuning = {4, 4, 0, 0, 1, 0, 1, 1}};
  const std::array narrow{direct, halo_direct, four16, four32};
  CHECK(net::deduced_choice(units, narrow, 540 * 960, 64, 64) == four16);
  CHECK(net::deduced_choice(rdna3, narrow, 540 * 960, 64, 64) == four32);
  const std::array narrow_float{direct, halo_direct, four32};
  CHECK(net::deduced_choice(units, narrow_float, 540 * 960, 64, 64) == halo_direct);
  // From 2^14 to 2^18 pixels, 16 channels at least, the 2 × 4 halo tiles in float sums (halo_tile) ahead of
  // the other rules: RIFE 4.25 at 1080p, block 3 (64 channels at 136 × 240) and block 4 (32 at 272 × 480).
  // Under 2^14 pixels (block 2, 96 at 68 × 120), the small grid rule.
  const KernelChoice tile{.variant = "coopmat", .tuning = {2, 4, 0, 0, 1, 0, 1, 1}};
  const KernelChoice small_split{.variant = "coopmat", .tuning = {2, 2, 0, 0, 0, 2}};
  const std::array tiles{direct, small_split, halo16, halo32, halo_direct, tile};
  CHECK(net::deduced_choice(units, tiles, 136 * 240, 64, 64) == tile);
  CHECK(net::deduced_choice(units, tiles, 272 * 480, 32, 32) == tile);
  CHECK(net::deduced_choice(rdna3, tiles, 272 * 480, 64, 64) == tile);
  CHECK(net::deduced_choice(units, tiles, 68 * 120, 96, 96) == small_split);
  // Beyond 2^18 pixels (TemporalFix, batches of 6 at 272 × 480), the large grid rule.
  CHECK(net::deduced_choice(units, tiles, 6 * 272 * 480, 32, 32) == halo16);
  CHECK(net::deduced_choice(rdna3, tiles, 540 * 960, 64, 64) == halo32);
  CHECK(net::deduced_choice(units, tiles, 272 * 480, 8, 8) != tile);
  // Stride 2 (block heads of RIFE and DistilDRBA): under 2^14 pixels and from 48 input channels on, the halo
  // tiles of one M tile on four subgroups, channels split when they are, otherwise whole; no stride-1 rule.
  // Elsewhere, the small grid rule, or nothing matrix-based, as before.
  const KernelChoice strided_split{.variant = "coopmat", .tuning = {1, 4, 0, 0, 1, 2}};
  const KernelChoice strided_whole{.variant = "coopmat", .tuning = {1, 4, 0, 0, 1}};
  const std::array strided{direct, small_split, halo16, tile, strided_whole, strided_split};
  CHECK(net::deduced_choice(units, strided, 34 * 60, 64, 128, 0, 2) == strided_split);
  CHECK(net::deduced_choice(units, strided, 68 * 120, 48, 96, 0, 2) == strided_split);
  CHECK(net::deduced_choice(units, strided, 68 * 120, 32, 64, 0, 2) == direct);
  CHECK(net::deduced_choice(units, strided, 136 * 240, 109, 48, 0, 2) == small_split);
  CHECK(net::deduced_choice(units, strided, 136 * 240, 109, 48) == tile);
  CHECK(net::deduced_choice(units, strided, 272 * 480, 16, 32, 0, 2) == direct);
  const std::array strided_no_split{direct, small_split, strided_whole};
  CHECK(net::deduced_choice(units, strided_no_split, 34 * 60, 64, 48, 0, 2) == strided_whole);
  const std::array strided_no_halo{direct, small_split, halo16, tile};
  CHECK(net::deduced_choice(units, strided_no_halo, 34 * 60, 64, 128, 0, 2) == small_split);
  CHECK(net::strided_halo(plain, strided, 34 * 60, 64) == nullptr);
}

TEST_CASE("Autotuner: without matrices or table, a 1 × 1 takes the tiled conv", "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  DeviceProfile profile = profile_device(*rig.context);
  profile.target.matrix_units = profile.target.matrix_first = false;
  // 3 × 3 from 8 to 64 (input in Nchw), then 1 × 1 from 64 to 64 on Nhwc16, at 40 × 40.
  kirari::lower::test::ModelBuilder m;
  m.input("x", {1, 8, 40, 40}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w1", {64, 8, 3, 3}, true, 111, 0.1F);
  add_weight(m, "w2", {64, 64, 1, 1}, true, 112, 0.1F);
  m.node("Conv", {"x", "w1"}, {"c1"}, {kirari::lower::test::attr_ints("pads", {1, 1, 1, 1})});
  m.node("Conv", {"c1", "w2"}, {"y"}).output("y", kirari::lower::onnx::kFloat16);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  const auto pointwise = std::ranges::find_if(graph.nodes, [&](const kirari::lower::Node& n) {
    const kirari::lower::Dims& w = graph.tensors[n.inputs.size() > 1 ? n.inputs[1] : n.inputs[0]].dims;
    return n.op == kirari::lower::OpKind::Conv && w.size() == 4 && w[2] * w[3] == 1;
  });
  REQUIRE(pointwise != graph.nodes.end());
  const auto node = static_cast<std::size_t>(pointwise - graph.nodes.begin());
  const auto options = require_value(net::candidates(graph, node, profile.target));
  const net::KernelChoice tiled{.variant = "tiled", .tuning = {8, 128, 1, 0, 1}};
  REQUIRE(std::ranges::contains(options, tiled));
  const net::TunerOptions tables_only{.mode = net::TuneMode::Tables};
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, tables_only, {});
  // Checked against the direct kernel: lavapipe computes correctly, it stays.
  CHECK(require_value(tuner.choose(graph, node, options, "test")) == tiled);
  CHECK(tuner.defaulted() == 1);
  CHECK(tuner.timings() == 0);
}

TEST_CASE("Autotuner: kernels not checked, no float16 sums under the strict gate", "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  DeviceProfile profile = profile_device(*rig.context);
  // A card with matrices other than RDNA 3: on a large grid, the deduced choice takes the halo tiles in
  // float16 sums (tune/deduced.h). Box unchecked, under the strict gate, no gate would send them back to
  // their float tile: they are no longer candidates. Under the reduced gate (SPAN), they stay, with or
  // without a table of the card. Nothing is compiled or measured here.
  profile.target.matrix_units = true;
  profile.target.matrix_f16_sums_wide = false;
  const kirari::lower::Graph graph = conv_graph(16, 272);
  const std::vector<net::KernelChoice> options{
      {.variant = "direct", .tuning = {4, 64}},
      {.variant = "coopmat_acc16", .tuning = {4, 8, 0, 0, 1, 0, 1, 1}},
      {.variant = "coopmat", .tuning = {1, 4, 0, 1, 1, 0, 1, 1}}};
  REQUIRE(net::deduced_choice(profile.target, options, 272 * 272, 16, 16) == options[1]);
  const OneLayerTable own(profile.family, net::layer_signature(graph, 0) + 1, {options[2]},
                          net::candidate_set(profile.target), net::kLoweringVersion, profile.stable_key);
  for (const bool strict : {true, false}) {
    INFO((strict ? "strict gate" : "reduced gate (SPAN)"));
    const net::TunerOptions unchecked{.strict = strict, .verify = false, .mode = net::TuneMode::Tables};
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, unchecked,
                         std::span(&own.table, 1));
    CHECK(require_value(tuner.choose(graph, 0, options, "test")) == options[strict ? 2 : 1]);
    CHECK(tuner.timings() == 0);
    net::Autotuner bare(*rig.context, *rig.memory, *rig.pipelines, profile, {}, unchecked, {});
    CHECK(require_value(bare.choose(graph, 0, options, "test")) == options[strict ? 2 : 1]);
  }
}

TEST_CASE("Autotuner: the stride-2 halo tiles go before the table, not the stride-1 rules",
          "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  DeviceProfile profile = profile_device(*rig.context);
  profile.target.matrix_units = true;
  // 64 → 16, 3 × 3 with stride 2, from 128 × 128 to 64 × 64 (2^12 pixels). Kernels unchecked: nothing is
  // compiled or measured here.
  kirari::lower::test::ModelBuilder m;
  m.input("x", {1, 64, 128, 128});
  m.weight("w", {16, 64, 3, 3}, std::vector<float>(static_cast<std::size_t>(16 * 64 * 9), 0.02F));
  m.node("Conv", {"x", "w"}, {"y"},
         {kirari::lower::test::attr_ints("pads", {1, 1, 1, 1}),
          kirari::lower::test::attr_ints("strides", {2, 2})})
      .output("y");
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  const net::KernelChoice halo{.variant = "coopmat", .tuning = {1, 4, 0, 0, 1}};
  const net::KernelChoice tile{.variant = "coopmat", .tuning = {2, 4, 0, 0, 1, 0, 1, 1}};
  const net::KernelChoice shared{.variant = "coopmat", .tuning = {2, 2, 1}};
  const std::vector<net::KernelChoice> options{{.variant = "direct", .tuning = {4, 64}}, shared, tile, halo};
  const OneLayerTable own(profile.family, net::layer_signature(graph, 0), {shared},
                          net::candidate_set(profile.target), net::kLoweringVersion, profile.stable_key);
  for (const bool strict : {false, true}) {
    const net::TunerOptions tables{.strict = strict, .verify = false, .mode = net::TuneMode::Tables};
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, tables,
                         std::span(&own.table, 1));
    CHECK(require_value(tuner.choose(graph, 0, options, "test")) == halo);
    CHECK(tuner.from_table() == 0);
  }
  // Without a stride-2 halo tile among the candidates, the table, even under the strict gate (halo_tile does
  // not read stride 2).
  const std::vector<net::KernelChoice> no_halo{options[0], shared, tile};
  const net::TunerOptions strict{.strict = true, .verify = false, .mode = net::TuneMode::Tables};
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, strict,
                       std::span(&own.table, 1));
  CHECK(require_value(tuner.choose(graph, 0, no_halo, "test")) == shared);
  CHECK(tuner.from_table() == 1);
}

TEST_CASE("Autotuner: under the strict gate, the 2 × 4 halo tiles go before the table",
          "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  DeviceProfile profile = profile_device(*rig.context);
  profile.target.matrix_units = true;
  // 16 → 16 at 128 × 128 (2^14 pixels). Kernels unchecked: nothing is compiled or measured here.
  const kirari::lower::Graph graph = conv_graph(16, 128);
  const net::KernelChoice tile{.variant = "coopmat", .tuning = {2, 4, 0, 0, 1, 0, 1, 1}};
  const net::KernelChoice shared{.variant = "coopmat", .tuning = {2, 2, 1}};
  const std::vector<net::KernelChoice> options{{.variant = "direct", .tuning = {4, 64}}, shared, tile};
  const OneLayerTable own(profile.family, net::layer_signature(graph, 0), {shared},
                          net::candidate_set(profile.target), net::kLoweringVersion, profile.stable_key);
  {
    const net::TunerOptions strict{.strict = true, .verify = false, .mode = net::TuneMode::Tables};
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, strict,
                         std::span(&own.table, 1));
    CHECK(require_value(tuner.choose(graph, 0, options, "test")) == tile);
    CHECK(tuner.from_table() == 0);
    CHECK(tuner.timings() == 0);
  }
  {
    const net::TunerOptions reduced{.verify = false, .mode = net::TuneMode::Tables};
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, reduced,
                         std::span(&own.table, 1));
    CHECK(require_value(tuner.choose(graph, 0, options, "test")) == shared);
    CHECK(tuner.from_table() == 1);
  }
}
