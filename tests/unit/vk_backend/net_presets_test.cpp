// Tables pré-réglées de l'autotuner Vulkan (tune/presets.h) : choix des tables (famille, voisine, version
// périmée), ordre de recherche (cache, famille, voisine, défaut), liste courte d'une carte inconnue, et
// aucune mesure dans le mode par défaut, comptée par Autotuner::timings().
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <ranges>
#include <string>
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

// Une table d'une seule signature dont les rangs sont des choix : les textes que la table voit vivent ici.
struct OneLayerTable {
  std::vector<net::KernelChoice> choices;
  std::vector<std::string> tunings;
  std::string candidates;
  std::array<net::PresetEntry, 1> entries{};
  net::PresetTable table;

  OneLayerTable(GpuFamily family, std::uint64_t signature, std::vector<net::KernelChoice> ranks,
                std::string set, std::uint32_t lowering = net::kLoweringVersion)
      : choices(std::move(ranks)), candidates(std::move(set)) {
    tunings.reserve(choices.size());
    entries[0].signature = signature;
    for (std::size_t i = 0; i < choices.size() && i < net::kPresetRanks; ++i) {
      tunings.push_back(net::tuning_text(choices[i]));
      entries[0].ranked[i] = {.variant = choices[i].variant,
                              .tuning = tunings.back(),
                              .relative = 1.0 + (0.1 * static_cast<double>(i))};
    }
    table = {.family = family, .candidates = candidates, .lowering = lowering, .entries = entries};
  }
  OneLayerTable(const OneLayerTable&) = delete;
  OneLayerTable& operator=(const OneLayerTable&) = delete;
};

// Une Conv 3 × 3 de 8 à 16 canaux : plusieurs variantes, même sous lavapipe.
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

TEST_CASE("Tables pré-réglées : famille, voisine et tables périmées", "[vk_backend][autotune]") {
  const std::array<net::PresetEntry, 0> none{};
  const std::array<net::PresetTable, 4> tables{{
      {.family = GpuFamily::NvidiaAda, .candidates = "c13", .lowering = 18, .entries = none},
      {.family = GpuFamily::NvidiaAda, .candidates = "c12", .lowering = 18, .entries = none},
      {.family = GpuFamily::NvidiaTuring, .candidates = "c13", .lowering = 17, .entries = none},
      {.family = GpuFamily::AmdBeforeRdna3,
       .driver = DriverKind::Radv,
       .candidates = "c13",
       .lowering = 18,
       .entries = none},
  }};
  const auto ada =
      net::select_presets(tables, GpuFamily::NvidiaAda, DriverKind::NvidiaProprietary, "c13", 18);
  CHECK(ada.own == &tables[0]);
  CHECK(ada.neighbour == nullptr);
  REQUIRE(ada.ignored.size() == 1);  // celle de c12
  CHECK(ada.ignored[0].find("c12") != std::string::npos);
  // Ampere et Blackwell prennent Ada ; aucune table à eux.
  for (const GpuFamily family : {GpuFamily::NvidiaAmpere, GpuFamily::NvidiaBlackwell}) {
    const auto near = net::select_presets(tables, family, DriverKind::NvidiaProprietary, "c13", 18);
    CHECK(near.own == nullptr);
    CHECK(near.neighbour == &tables[0]);
  }
  // Une table d'un autre abaissement est ignorée, et dite.
  const auto turing =
      net::select_presets(tables, GpuFamily::NvidiaTuring, DriverKind::NvidiaProprietary, "c13", 18);
  CHECK(turing.own == nullptr);
  CHECK(turing.neighbour == nullptr);
  CHECK(turing.ignored.size() == 1);
  // RDNA 3 prend RDNA 2, au pilote de la table.
  CHECK(net::select_presets(tables, GpuFamily::AmdRdna3, DriverKind::Radv, "c13", 18).neighbour ==
        &tables[3]);
  CHECK(net::select_presets(tables, GpuFamily::AmdRdna3, DriverKind::AmdProprietary, "c13", 18).neighbour ==
        nullptr);
  CHECK_FALSE(net::neighbour_family(GpuFamily::Unknown));
  CHECK_FALSE(net::neighbour_family(GpuFamily::NvidiaAda));
}

TEST_CASE("Tables pré-réglées : rangs d'une signature parmi les candidats", "[vk_backend][autotune]") {
  const std::array<net::PresetEntry, 1> entries{{
      {.signature = 7, .ranked = {{{"coopmat", "64,2", 1.0}, {"absent", "", 1.1}, {"pix", "x", 1.2}}}},
  }};
  const net::PresetTable table{
      .family = GpuFamily::NvidiaAda, .candidates = "c13", .lowering = 18, .entries = entries};
  const std::vector<net::KernelChoice> candidates{{.variant = "direct", .tuning = {}},
                                                  {.variant = "coopmat", .tuning = {64, 2}},
                                                  {.variant = "pix", .tuning = {4}}};
  // L'absent des candidats et les réglages illisibles sont ignorés ; l'ordre de la table est gardé.
  const auto ranks = net::ranked_choices(table, 7, candidates);
  REQUIRE(ranks.size() == 1);
  CHECK(ranks[0] == candidates[1]);
  CHECK(net::ranked_choices(table, 8, candidates).empty());
}

TEST_CASE("Tables pré-réglées : une voisine sans matrices ne les retire pas", "[vk_backend][autotune]") {
  // Une Radeon 860M (RDNA 3.5, matrices permises et en tête) qui n'a que la table d'une RX 6500 (RDNA 2).
  const std::vector<net::KernelChoice> matrices{{.variant = "coopmat", .tuning = {1, 8}},
                                                {.variant = "coopmat", .tuning = {2, 4}},
                                                {.variant = "direct", .tuning = {4, 64}},
                                                {.variant = "direct", .tuning = {4, 64, 2}},
                                                {.variant = "winograd", .tuning = {2, 64}}};
  const std::vector<net::KernelChoice> rdna2{matrices[4], matrices[3]};
  CHECK(net::drops_matrices(rdna2, matrices));
  CHECK(net::short_list(rdna2, matrices) ==
        std::vector<net::KernelChoice>{matrices[2], matrices[4], matrices[3], matrices[0]});
  // Une voisine qui en porte (Ada pour une Ampere) : ses rangs seuls, avec le noyau direct.
  const std::vector<net::KernelChoice> ada{matrices[1], matrices[4]};
  CHECK_FALSE(net::drops_matrices(ada, matrices));
  CHECK(net::short_list(ada, matrices) ==
        std::vector<net::KernelChoice>{matrices[2], matrices[1], matrices[4]});
  // Une carte sans matrices (la RX 6500 elle-même) : rien n'est ajouté.
  const std::vector<net::KernelChoice> plain(matrices.begin() + 2, matrices.end());
  CHECK_FALSE(net::drops_matrices(rdna2, plain));
  CHECK(net::short_list(rdna2, plain).size() == 3);
  CHECK(net::matrix_variant({.variant = "c64_wino", .tuning = {}}));
  CHECK_FALSE(net::matrix_variant({.variant = "winograd_tiles", .tuning = {}}));
}

TEST_CASE("Autotuner : ordre de recherche sans mesure", "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  const DeviceProfile profile = profile_device(*rig.context);
  const kirari::lower::Graph graph = conv_graph();
  const auto options = require_value(net::candidates(graph, 0, profile.target));
  std::vector<net::KernelChoice> floats;
  std::ranges::copy_if(options, std::back_inserter(floats), [&](const net::KernelChoice& c) {
    return c != options.front() && !net::low_precision(c);
  });
  INFO(options.size() << " candidats, " << floats.size() << " aux sommes en float hors le premier");
  REQUIRE(floats.size() >= 2);
  const std::uint64_t signature = net::layer_signature(graph, 0);
  const std::string cset = net::candidate_set(profile.target);
  const net::TunerOptions tables_only{.mode = net::TuneMode::Tables};

  // Sans table : le choix déduit de la famille, sans rien chronométrer.
  {
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, tables_only, {});
    const net::KernelChoice chosen = require_value(tuner.choose(graph, 0, options, "test"));
    const net::KernelChoice& deduced = net::deduced_choice(profile.target, options);
    // Un choix déduit discordant cède au noyau direct ; lavapipe calcule juste, il reste.
    CHECK(chosen == deduced);
    CHECK(tuner.defaulted() == 1);
    CHECK(tuner.timings() == 0);
    CHECK(tuner.measured() == 0);
  }
  // « Vérifier les noyaux » décoché : rien ne se compare, et seules les sommes en float restent.
  {
    const net::TunerOptions unchecked{.verify = false, .mode = net::TuneMode::Tables};
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, unchecked, {});
    const net::KernelChoice chosen = require_value(tuner.choose(graph, 0, options, "test"));
    CHECK_FALSE(net::low_precision(chosen));
    CHECK(tuner.rejected() == 0);
    CHECK(tuner.timings() == 0);
  }
  // La table de la famille : son premier rang, vérifié, sans mesure.
  const OneLayerTable own(profile.family, signature, {floats[0], floats[1]}, cset);
  {
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, tables_only,
                         std::span(&own.table, 1));
    CHECK(require_value(tuner.choose(graph, 0, options, "test")) == floats[0]);
    CHECK(tuner.from_table() == 1);
    CHECK(tuner.reverified() == 1);
    CHECK(tuner.timings() == 0);
  }
  // Le cache de l'utilisateur passe avant la table.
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
  // La famille avant la voisine : une Ampere qui a sa table ne lit pas celle d'Ada.
  DeviceProfile ampere = profile;
  ampere.family = GpuFamily::NvidiaAmpere;
  const OneLayerTable ampere_own(GpuFamily::NvidiaAmpere, signature, {floats[1]}, cset);
  const OneLayerTable ada(GpuFamily::NvidiaAda, signature, {floats[0]}, cset);
  {
    const std::array<net::PresetTable, 2> both{ada.table, ampere_own.table};
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, ampere, {}, tables_only, both);
    CHECK(require_value(tuner.choose(graph, 0, options, "test")) == floats[1]);
    CHECK(tuner.from_table() == 1);
    CHECK(tuner.from_neighbour() == 0);
  }
}

// Une Conv en profondeur n'a que ses réglages, sans noyau direct à qui comparer : le rang de la table se
// prend tel quel, comme le choix déduit, au lieu d'être refusé (sortie « discordante ») au profit du premier
// réglage.
TEST_CASE("Autotuner : table d'une Conv en profondeur, sans noyau direct", "[vk_backend][autotune]") {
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
                          {options.back(), options.front()}, net::candidate_set(profile.target));
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {},
                       net::TunerOptions{.mode = net::TuneMode::Tables}, std::span(&own.table, 1));
  CHECK(require_value(tuner.choose(graph, node, options, "test")) == options.back());
  CHECK(tuner.from_table() == 1);
  CHECK(tuner.rejected() == 0);
}

TEST_CASE("Autotuner : table périmée ignorée, repli sur la voisine", "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  const DeviceProfile profile = profile_device(*rig.context);
  const kirari::lower::Graph graph = conv_graph();
  const auto options = require_value(net::candidates(graph, 0, profile.target));
  const auto chosen = std::ranges::find_if(
      options, [&](const net::KernelChoice& c) { return c != options.front() && !net::low_precision(c); });
  REQUIRE(chosen != options.end());
  const std::uint64_t signature = net::layer_signature(graph, 0);
  const std::string cset = net::candidate_set(profile.target);

  // Une table d'un autre abaissement ou d'une autre version des candidats : ignorée, dite au journal, et le
  // candidat par défaut sert.
  for (const auto& [candidates, lowering] :
       {std::pair{cset, net::kLoweringVersion - 1}, std::pair{cset + "x", net::kLoweringVersion}}) {
    const OneLayerTable stale(profile.family, signature, {*chosen}, candidates, lowering);
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {},
                         net::TunerOptions{.mode = net::TuneMode::Tables}, std::span(&stale.table, 1));
    CHECK(require_value(tuner.choose(graph, 0, options, "test")) == options.front());
    CHECK(tuner.from_table() == 0);
    CHECK(tuner.defaulted() == 1);
    REQUIRE(tuner.decisions().size() == 1);
    CHECK(tuner.decisions()[0].find("ignorée") != std::string::npos);
  }

  // Une Ampere sans table prend celle d'Ada, sans mesure ; les rangs à précision réduite d'une voisine sont
  // passés.
  DeviceProfile ampere = profile;
  ampere.family = GpuFamily::NvidiaAmpere;
  std::vector<net::KernelChoice> ranks;
  if (const auto low = std::ranges::find_if(options, net::low_precision); low != options.end())
    ranks.push_back(*low);
  ranks.push_back(*chosen);
  const OneLayerTable ada(GpuFamily::NvidiaAda, signature, ranks, cset);
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, ampere, {},
                       net::TunerOptions{.mode = net::TuneMode::Tables}, std::span(&ada.table, 1));
  CHECK(require_value(tuner.choose(graph, 0, options, "test")) == *chosen);
  CHECK(tuner.from_neighbour() == 1);
  CHECK(tuner.timings() == 0);
  CHECK(tuner.measured() == 0);
  // Turing n'a pas de voisine : le défaut.
  DeviceProfile turing = profile;
  turing.family = GpuFamily::NvidiaTuring;
  net::Autotuner alone(*rig.context, *rig.memory, *rig.pipelines, turing, {},
                       net::TunerOptions{.mode = net::TuneMode::Tables}, std::span(&ada.table, 1));
  CHECK(require_value(alone.choose(graph, 0, options, "test")) == options.front());
  CHECK(alone.defaulted() == 1);
}

TEST_CASE("Autotuner : liste courte d'une carte sans table", "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  DeviceProfile profile = profile_device(*rig.context);
  profile.family = GpuFamily::NvidiaBlackwell;
  const kirari::lower::Graph graph = conv_graph();
  const auto options = require_value(net::candidates(graph, 0, profile.target));
  std::vector<net::KernelChoice> floats;
  std::ranges::copy_if(options, std::back_inserter(floats), [&](const net::KernelChoice& c) {
    return c != options.front() && !net::low_precision(c);
  });
  REQUIRE(floats.size() >= 2);
  const std::vector<net::KernelChoice> top(
      floats.begin(),
      floats.begin() + static_cast<std::ptrdiff_t>(std::min<std::size_t>(floats.size(), net::kPresetRanks)));
  const std::uint64_t signature = net::layer_signature(graph, 0);
  const OneLayerTable ada(GpuFamily::NvidiaAda, signature, top, net::candidate_set(profile.target));
  const std::filesystem::path file =
      kirari::test::scratch_root() /
      std::format("kirari-short-{}.tsv", std::chrono::steady_clock::now().time_since_epoch().count());
  const net::TunerOptions quick{.warmup = 1, .passes = 2, .repeats = 1, .keep_within = 1e9};
  net::TunerOptions shortlist = quick;
  shortlist.mode = net::TuneMode::ShortList;
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, file, shortlist,
                       std::span(&ada.table, 1));
  const net::KernelChoice chosen = require_value(tuner.choose(graph, 0, options, "test"));
  // Les rangs de la voisine et le noyau direct, référence des sorties (et le premier candidat matriciel si la
  // carte en a) : sondés puis mesurés, rien d'autre.
  const std::vector<net::KernelChoice> listed_choices = net::short_list(top, options);
  CHECK(std::ranges::contains(listed_choices, chosen));
  CHECK(tuner.measured() == 1);
  CHECK(tuner.from_neighbour() == 0);
  const std::size_t listed = listed_choices.size();
  CHECK(tuner.timings() >= listed);
  CHECK(tuner.timings() <= 3 * listed);  // sondage, mesure, reprise d'une mesure bruitée
  if (options.size() > listed) {
    net::TunerOptions full = quick;
    full.mode = net::TuneMode::Full;
    net::Autotuner everything(*rig.context, *rig.memory, *rig.pipelines, profile, {}, full,
                              std::span(&ada.table, 1));
    (void)require_value(everything.choose(graph, 0, options, "test"));
    CHECK(everything.timings() >= options.size());
  }
  // La mesure va au cache avec son abaissement et ses rangs, que tools/vk/presets_from_cache.py relit.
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

TEST_CASE("Choix déduit : la règle de la famille sans mesure", "[vk_backend][autotune]") {
  using net::KernelChoice;
  const KernelChoice direct{.variant = "direct", .tuning = {2, 64}};
  const KernelChoice packed{.variant = "direct_f16p", .tuning = {2, 64}};
  const KernelChoice packed_two{.variant = "direct_f16p", .tuning = {2, 64, 2}};
  const KernelChoice packed_four{.variant = "direct_f16p", .tuning = {2, 64, 4}};
  const KernelChoice wino{.variant = "winograd", .tuning = {1, 64}};
  const KernelChoice wino_packed{.variant = "winograd_f16p", .tuning = {1, 64}};
  const KernelChoice matrix{.variant = "coopmat", .tuning = {2, 4}};
  net::Target plain;
  // Sans matrices, sur une petite grille (ou pixels inconnus) : Winograd en fp16 empaqueté d'abord, puis en
  // float, puis le direct empaqueté à un pixel.
  const std::array all{direct, packed, packed_two, packed_four, wino, wino_packed};
  CHECK(net::deduced_choice(plain, all) == wino_packed);
  CHECK(net::deduced_choice(plain, all, 68 * 120) == wino_packed);
  const std::array floats{direct, wino};
  CHECK(net::deduced_choice(plain, floats) == wino);
  const std::array no_wino{direct, packed, packed_two};
  CHECK(net::deduced_choice(plain, no_wino) == packed);
  // Moyenne grille, ou grande à moins de 64 canaux : le direct empaqueté à un pixel ; grande à 64 canaux et
  // plus : à quatre.
  CHECK(net::deduced_choice(plain, all, 136 * 240, 64) == packed);
  CHECK(net::deduced_choice(plain, all, 540 * 960, 32) == packed);
  CHECK(net::deduced_choice(plain, all, 540 * 960, 64) == packed_four);
  CHECK(net::deduced_choice(plain, no_wino, 540 * 960, 64) == packed);
  CHECK(net::deduced_choice(plain, floats, 540 * 960, 64) == direct);
  const std::array one_pixel{direct, packed};
  CHECK(net::deduced_choice(plain, one_pixel) == packed);
  const std::array only_direct{direct};
  CHECK(net::deduced_choice(plain, only_direct) == direct);
  // Unités matricielles en tête (Target::matrix_first) : le premier candidat matriciel reste.
  net::Target matrices;
  matrices.matrix_first = true;
  const std::array with_matrix{matrix, direct, packed_two};
  CHECK(net::deduced_choice(matrices, with_matrix) == matrix);
  // Sommes en float sur une grande grille : le direct à quatre pixels, à deux sur Intel Gen12
  // (Target::direct_two_pixels), où quatre débordent.
  const KernelChoice direct_two{.variant = "direct", .tuning = {2, 64, 2}};
  const KernelChoice direct_four{.variant = "direct", .tuning = {2, 64, 4}};
  const std::array float_pixels{direct, direct_two, direct_four};
  CHECK(net::deduced_choice(plain, float_pixels, 540 * 960, 16) == direct_four);
  net::Target gen12 = plain;
  gen12.direct_two_pixels = true;
  CHECK(net::deduced_choice(gen12, float_pixels, 540 * 960, 16) == direct_two);
  // Une 1 × 1 de 32 canaux et plus : la conv par tuiles, ses canaux transmis à part (pointwise_channels),
  // comme TemporalFix (48 → 48 en 6 × 135 × 240, 64 → 64 en 6 × 34 × 60) ; sans eux, ou à moins de 32, le
  // direct à huit quads. Les matrices en tête restent devant.
  const KernelChoice eight{.variant = "direct_f16p", .tuning = {8, 64}};
  const KernelChoice tiled_wide{.variant = "tiled", .tuning = {16, 128, 2, 0, 1}};
  const KernelChoice tiled_mid{.variant = "tiled", .tuning = {8, 128, 1, 0, 1}};
  const std::array pointwise{direct, packed, eight, tiled_wide, tiled_mid};
  CHECK(net::deduced_choice(plain, pointwise, 6 * 135 * 240, 0, 48) == eight);
  CHECK(net::deduced_choice(plain, pointwise, 6 * 135 * 240, 0, 48, 48) == tiled_wide);
  CHECK(net::deduced_choice(plain, pointwise, 6 * 34 * 60, 0, 64, 64) == tiled_mid);
  CHECK(net::deduced_choice(plain, pointwise, 6 * 135 * 240, 0, 48, 16) == eight);
  // Grille moyenne : les tuiles dès 32 canaux (bloc 2 de DistilDRBA, 48 → 96 en 120 × 68) ; petite grille
  // (32 × 32 pixels au plus) : 64 canaux et les tranches de K.
  const KernelChoice tiled_split{.variant = "tiled", .tuning = {4, 64, 1, 0, 8}};
  const std::array mid_grid{direct, packed, wino_packed, tiled_mid, tiled_split};
  CHECK(net::deduced_choice(plain, mid_grid, 120 * 68, 48, 96) == tiled_mid);
  CHECK(net::deduced_choice(plain, mid_grid, 6 * 60 * 34, 32, 64) == tiled_mid);
  CHECK(net::deduced_choice(plain, mid_grid, 30 * 30, 48, 96) == wino_packed);
  CHECK(net::deduced_choice(plain, mid_grid, 30 * 30, 64, 64) == tiled_split);
  CHECK(net::deduced_choice(plain, mid_grid, 120 * 68, 16, 96) == wino_packed);
  // Sous un quad de sorties (confiance de TemporalFix, 32 → 1 en 6 × 960 × 540) : ni tuiles ni quatre pixels,
  // le direct à un pixel ; sorties inconnues, ou un quad et plus : les tuiles.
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
  // Grande grille à matrices : les tuiles à halo en sommes float16, sauf sur RDNA 3
  // (Target::matrix_f16_sums_wide), où ACO déverse leurs registres : la même tuile en sommes float.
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
  // De 2^14 à 2^18 pixels, 16 canaux au moins, les tuiles à halo 2 × 4 en sommes float (halo_tile) devant les
  // autres règles : RIFE 4.25 en 1080p, bloc 3 (64 canaux en 136 × 240) et bloc 4 (32 en 272 × 480). Sous
  // 2^14 pixels (bloc 2, 96 en 68 × 120), la règle des petites grilles.
  const KernelChoice tile{.variant = "coopmat", .tuning = {2, 4, 0, 0, 1, 0, 1, 1}};
  const KernelChoice small_split{.variant = "coopmat", .tuning = {2, 2, 0, 0, 0, 2}};
  const std::array tiles{direct, small_split, halo16, halo32, halo_direct, tile};
  CHECK(net::deduced_choice(units, tiles, 136 * 240, 64, 64) == tile);
  CHECK(net::deduced_choice(units, tiles, 272 * 480, 32, 32) == tile);
  CHECK(net::deduced_choice(rdna3, tiles, 272 * 480, 64, 64) == tile);
  CHECK(net::deduced_choice(units, tiles, 68 * 120, 96, 96) == small_split);
  // Au-delà de 2^18 pixels (TemporalFix, lots de 6 en 272 × 480), la règle des grandes grilles.
  CHECK(net::deduced_choice(units, tiles, 6 * 272 * 480, 32, 32) == halo16);
  CHECK(net::deduced_choice(rdna3, tiles, 540 * 960, 64, 64) == halo32);
  CHECK(net::deduced_choice(units, tiles, 272 * 480, 8, 8) != tile);
  // Pas 2 (têtes des blocs de RIFE et de DistilDRBA) : sous 2^14 pixels et dès 48 canaux d'entrée, les tuiles
  // à halo d'une tuile de M sur quatre sous-groupes, canaux découpés quand ils le sont, sinon entières ;
  // aucune règle de pas 1. Ailleurs, la règle des petites grilles, ou rien de matriciel, comme avant.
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

TEST_CASE("Autotuner : sans matrices ni table, une 1 × 1 prend la conv par tuiles",
          "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  DeviceProfile profile = profile_device(*rig.context);
  profile.target.matrix_units = profile.target.matrix_first = false;
  // 3 × 3 de 8 à 64 (entrée en Nchw), puis 1 × 1 de 64 à 64 sur Nhwc16, en 40 × 40.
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
  // Vérifiée contre le noyau direct : lavapipe calcule juste, elle reste.
  CHECK(require_value(tuner.choose(graph, node, options, "test")) == tiled);
  CHECK(tuner.defaulted() == 1);
  CHECK(tuner.timings() == 0);
}

TEST_CASE("Autotuner : noyaux non vérifiés, pas de sommes float16 sous la porte stricte",
          "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  DeviceProfile profile = profile_device(*rig.context);
  // Une carte à matrices hors RDNA 3 : sur une grande grille, le choix déduit prend les tuiles à halo en
  // sommes float16 (tune/deduced.h). Case décochée, sous la porte stricte, aucune porte ne les rendrait à
  // leur tuile en float : elles ne sont plus candidates. Sous la porte réduite (SPAN), elles restent. Rien ne
  // se compile ni ne se mesure ici.
  profile.target.matrix_units = true;
  profile.target.matrix_f16_sums_wide = false;
  const kirari::lower::Graph graph = conv_graph(16, 272);
  const std::vector<net::KernelChoice> options{
      {.variant = "direct", .tuning = {4, 64}},
      {.variant = "coopmat_acc16", .tuning = {4, 8, 0, 0, 1, 0, 1, 1}},
      {.variant = "coopmat", .tuning = {1, 4, 0, 1, 1, 0, 1, 1}}};
  REQUIRE(net::deduced_choice(profile.target, options, 272 * 272, 16, 16) == options[1]);
  {
    const net::TunerOptions strict{.strict = true, .verify = false, .mode = net::TuneMode::Tables};
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, strict, {});
    CHECK(require_value(tuner.choose(graph, 0, options, "test")) == options[2]);
    CHECK(tuner.timings() == 0);
  }
  {
    const net::TunerOptions reduced{.verify = false, .mode = net::TuneMode::Tables};
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, reduced, {});
    CHECK(require_value(tuner.choose(graph, 0, options, "test")) == options[1]);
    CHECK(tuner.timings() == 0);
  }
}

TEST_CASE("Autotuner : les tuiles à halo de pas 2 passent devant la table, pas les règles de pas 1",
          "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  DeviceProfile profile = profile_device(*rig.context);
  profile.target.matrix_units = true;
  // 64 → 16, 3 × 3 de pas 2, de 128 × 128 à 64 × 64 (2^12 pixels). Noyaux non vérifiés : rien ne se compile
  // ni ne se mesure ici.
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
                          net::candidate_set(profile.target));
  for (const bool strict : {false, true}) {
    const net::TunerOptions tables{.strict = strict, .verify = false, .mode = net::TuneMode::Tables};
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, tables,
                         std::span(&own.table, 1));
    CHECK(require_value(tuner.choose(graph, 0, options, "test")) == halo);
    CHECK(tuner.from_table() == 0);
  }
  // Sans tuile à halo de pas 2 parmi les candidats, la table, même sous la porte stricte (halo_tile ne lit
  // pas le pas 2).
  const std::vector<net::KernelChoice> no_halo{options[0], shared, tile};
  const net::TunerOptions strict{.strict = true, .verify = false, .mode = net::TuneMode::Tables};
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, strict,
                       std::span(&own.table, 1));
  CHECK(require_value(tuner.choose(graph, 0, no_halo, "test")) == shared);
  CHECK(tuner.from_table() == 1);
}

TEST_CASE("Autotuner : sous la porte stricte, les tuiles à halo 2 × 4 passent devant la table",
          "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  DeviceProfile profile = profile_device(*rig.context);
  profile.target.matrix_units = true;
  // 16 → 16 en 128 × 128 (2^14 pixels). Noyaux non vérifiés : rien ne se compile ni ne se mesure ici.
  const kirari::lower::Graph graph = conv_graph(16, 128);
  const net::KernelChoice tile{.variant = "coopmat", .tuning = {2, 4, 0, 0, 1, 0, 1, 1}};
  const net::KernelChoice shared{.variant = "coopmat", .tuning = {2, 2, 1}};
  const std::vector<net::KernelChoice> options{{.variant = "direct", .tuning = {4, 64}}, shared, tile};
  const OneLayerTable own(profile.family, net::layer_signature(graph, 0), {shared},
                          net::candidate_set(profile.target));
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
