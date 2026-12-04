// Familles de GPU par identifiants PCI, liste d'autorisation des unités matricielles, et leur
// sélection par l'abaissement : la variante coopmat n'est proposée que là où elle est permise
// (jamais sur lavapipe, la CI), et vient en tête là où elle l'est (RTX).
#include "gpu/vulkan/backend/device/family.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <set>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "../lower/onnx_builder.h"
#include "core/gpu_device.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "kernels/ref/half.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"

using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk;
using namespace kirari::gpu::vk::test;

TEST_CASE("Familles : identifiants PCI connus", "[vk_backend][family]") {
  CHECK(detect_family(pci::kNvidia, 0x2782, false) == GpuFamily::NvidiaAda);        // RTX 4070 Ti
  CHECK(detect_family(pci::kNvidia, 0x2684, false) == GpuFamily::NvidiaAda);        // RTX 4090
  CHECK(detect_family(pci::kNvidia, 0x2206, false) == GpuFamily::NvidiaAmpere);     // RTX 3080
  CHECK(detect_family(pci::kNvidia, 0x1E87, false) == GpuFamily::NvidiaTuring);     // RTX 2080
  CHECK(detect_family(pci::kNvidia, 0x2184, false) == GpuFamily::NvidiaTuring);     // GTX 1660
  CHECK(detect_family(pci::kNvidia, 0x1B80, false) == GpuFamily::NvidiaPascal);     // GTX 1080
  CHECK(detect_family(pci::kNvidia, 0x1C82, false) == GpuFamily::NvidiaPascal);     // GTX 1050 Ti
  CHECK(detect_family(pci::kNvidia, 0x1DB4, false) == GpuFamily::Unknown);          // Tesla V100 (Volta)
  CHECK(detect_family(pci::kNvidia, 0x2B85, false) == GpuFamily::NvidiaBlackwell);  // RTX 5090
  CHECK(detect_family(pci::kAmd, 0x744C, false) == GpuFamily::AmdRdna3);            // RX 7900 XTX
  CHECK(detect_family(pci::kAmd, 0x7550, false) == GpuFamily::AmdRdna4);            // RX 9070
  CHECK(detect_family(pci::kAmd, 0x73BF, false) == GpuFamily::AmdBeforeRdna3);      // RX 6800
  CHECK(detect_family(pci::kIntel, 0x56A0, false) == GpuFamily::IntelAlchemist);    // Arc A770
  CHECK(detect_family(pci::kIntel, 0x7D55, false) == GpuFamily::IntelXeLpg);  // Arc du Core Ultra 7 155H
  CHECK(detect_family(pci::kIntel, 0xA780, false) == GpuFamily::IntelXeLp);   // UHD 770
  CHECK(detect_family(pci::kIntel, 0xE20B, false) == GpuFamily::IntelXe2);    // Arc B580
  // AMD hors des plages : la puce que RADV nomme ; un autre pilote reste avant RDNA3.
  CHECK(detect_family(pci::kAmd, 0x7600, false, "AMD Radeon RX 9060 (RADV NAVI44)") == GpuFamily::AmdRdna4);
  CHECK(detect_family(pci::kAmd, 0x1999, false, "AMD Radeon 890M (RADV GFX1150)") == GpuFamily::AmdRdna3);
  CHECK(detect_family(pci::kAmd, 0x73BF, false, "AMD Radeon RX 6800 (RADV NAVI21)") ==
        GpuFamily::AmdBeforeRdna3);
  CHECK(detect_family(pci::kAmd, 0x1999, false, "AMD Radeon 890M") == GpuFamily::AmdBeforeRdna3);
  CHECK(detect_family(pci::kAmd, 0x1114, false, "AMD Radeon 860M") == GpuFamily::AmdRdna3);   // Krackan
  CHECK(detect_family(pci::kAmd, 0x1586, false, "AMD Radeon 8060S") == GpuFamily::AmdRdna3);  // Strix Halo
  CHECK(detect_family(pci::kNvidia, 0x2782, true) == GpuFamily::Software);
  CHECK(detect_family(pci::kApple, 0x1B0002, false) == GpuFamily::Apple);  // M4 Pro sous MoltenVK
  CHECK(detect_family(0x10005, 0, false) == GpuFamily::Unknown);
}

TEST_CASE("Familles : un AMD hors des plages se range d'après ses tuiles", "[vk_backend][family]") {
  // Pilote AMD de Windows, identifiant inconnu des tables : des tuiles FP8 n'existent qu'à partir de RDNA 4.
  const GpuFamily unlisted = detect_family(pci::kAmd, 0x7600, false, "AMD Radeon RX 9050");
  REQUIRE(unlisted == GpuFamily::AmdBeforeRdna3);
  CHECK(family_from_tiles(unlisted, "AMD Radeon RX 9050", true, true) == GpuFamily::AmdRdna4);
  // La seule tuile float16 : famille inconnue, unités proposées à l'autotuner au lieu d'être écartées.
  const GpuFamily apu = family_from_tiles(unlisted, "AMD Radeon 890M", true, false);
  CHECK(apu == GpuFamily::Unknown);
  CHECK(matrix_units_unlisted(apu, DriverKind::AmdProprietary));
  CHECK_FALSE(matrix_f8_allowed(apu));
  CHECK_FALSE(int8_graphs_allowed(apu));
  // Sans tuiles, l'INT8 par produits dot4 : RDNA 1 et 2, GTX 16 ; ni RDNA 3 (tuiles), ni famille inconnue.
  CHECK(int8_dot4_graphs_allowed(GpuFamily::AmdBeforeRdna3));
  CHECK(int8_dot4_graphs_allowed(GpuFamily::NvidiaTuring));
  CHECK(int8_dot4_graphs_allowed(GpuFamily::NvidiaPascal));
  CHECK_FALSE(int8_graphs_allowed(GpuFamily::NvidiaPascal));  // pas de tuiles
  CHECK_FALSE(int8_dot4_graphs_allowed(GpuFamily::AmdRdna3));
  CHECK_FALSE(int8_dot4_graphs_allowed(apu));
  // Sans tuile, ou une puce que RADV nomme, ou une famille déjà connue : rien ne change.
  CHECK(family_from_tiles(unlisted, "AMD Radeon RX 6800", false, false) == GpuFamily::AmdBeforeRdna3);
  CHECK(family_from_tiles(GpuFamily::AmdBeforeRdna3, "AMD Radeon RX 6800 (RADV NAVI21)", true, false) ==
        GpuFamily::AmdBeforeRdna3);
  CHECK(family_from_tiles(GpuFamily::AmdRdna3, "AMD Radeon RX 7900 XTX", true, false) == GpuFamily::AmdRdna3);
  CHECK(family_from_tiles(GpuFamily::NvidiaBlackwell, "NVIDIA GeForce RTX 5090", true, true) ==
        GpuFamily::NvidiaBlackwell);
  CHECK(family_from_tiles(GpuFamily::IntelXeLp, "Intel(R) UHD Graphics 770", true, false) ==
        GpuFamily::IntelXeLp);
}

TEST_CASE("Familles : liste d'autorisation des unités matricielles", "[vk_backend][family]") {
  CHECK(driver_kind("NVIDIA") == DriverKind::NvidiaProprietary);
  CHECK(driver_kind("radv") == DriverKind::Radv);
  CHECK(driver_kind("llvmpipe") == DriverKind::Other);
  CHECK(matrix_units_allowed(GpuFamily::NvidiaAda, DriverKind::NvidiaProprietary));
  CHECK(matrix_units_allowed(GpuFamily::NvidiaTuring, DriverKind::NvidiaProprietary));
  CHECK_FALSE(matrix_units_allowed(GpuFamily::NvidiaPascal, DriverKind::NvidiaProprietary));
  CHECK_FALSE(matrix_units_allowed(GpuFamily::NvidiaAda, DriverKind::Other));  // nouveau/NVK : à qualifier
  CHECK(matrix_units_allowed(GpuFamily::AmdRdna3, DriverKind::Radv));
  CHECK(matrix_units_allowed(GpuFamily::AmdRdna4, DriverKind::AmdProprietary));
  CHECK_FALSE(matrix_units_allowed(GpuFamily::AmdBeforeRdna3, DriverKind::AmdProprietary));
  CHECK_FALSE(matrix_units_allowed(GpuFamily::AmdRdna4, DriverKind::Other));
  CHECK_FALSE(matrix_units_allowed(GpuFamily::Software, DriverKind::Other));
  // P2.46 : Intel avec XMX permis (les tuiles annoncées décident), sans XMX exclu avec sa raison.
  CHECK(matrix_units_allowed(GpuFamily::IntelXe2, DriverKind::IntelMesa));
  CHECK(matrix_units_excluded(GpuFamily::IntelXeLp, DriverKind::IntelWindows).has_value());
  // Famille inconnue : proposée sans être par défaut, vérifiée par l'autotuner.
  CHECK(matrix_units_unlisted(GpuFamily::Unknown, DriverKind::NvidiaProprietary));
  CHECK(matrix_units_unlisted(GpuFamily::Unknown, DriverKind::Other));
  CHECK_FALSE(matrix_units_unlisted(GpuFamily::AmdBeforeRdna3, DriverKind::AmdProprietary));
  CHECK_FALSE(matrix_units_unlisted(GpuFamily::Software, DriverKind::Other));
  // Tables livrées : une famille réelle chacune, une entrée par signature, des réglages lisibles.
  for (const net::PresetTable& table : net::preset_tables()) {
    INFO(name(table.family));
    CHECK(table.family != GpuFamily::Unknown);
    CHECK(table.family != GpuFamily::Software);
    CHECK_FALSE(table.entries.empty());
    std::set<std::uint64_t> seen;
    for (const net::PresetEntry& e : table.entries) {
      INFO(std::format("{:016x} {} {}", e.signature, e.variant, e.tuning));
      CHECK(seen.insert(e.signature).second);
      CHECK_FALSE(e.variant.empty());
      CHECK_FALSE(e.tuning.empty());
      CHECK(e.tuning.find_first_not_of("0123456789,") == std::string_view::npos);
    }
  }
}

TEST_CASE("Familles : variante matricielle choisie ou écartée selon l'appareil", "[vk_backend][family]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const DeviceProfile profile = profile_device(*rig.context);
  INFO(rig.context->caps().device_name << " : famille " << name(profile.family));
  kirari::lower::test::ModelBuilder m;
  m.input("x", {1, 16, 12, 12}, kirari::lower::onnx::kFloat16);
  m.initializer(kirari::lower::test::tensor_f16("w", {16, 16, 3, 3}, std::vector<float>(16 * 16 * 9, 0.01F)));
  m.node("Relu", {"x"}, {"r"});
  m.node("Conv", {"r", "w"}, {"c"}, {kirari::lower::test::attr_ints("pads", {1, 1, 1, 1})});
  m.node("Relu", {"c"}, {"y"}).output("y", kirari::lower::onnx::kFloat16);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  const auto conv = std::ranges::find(graph.nodes, kirari::lower::OpKind::Conv, &kirari::lower::Node::op) -
                    graph.nodes.begin();
  const auto options = require_value(net::candidates(graph, static_cast<std::size_t>(conv), profile.target));
  const bool any_matrix =
      std::ranges::any_of(options, [](const net::KernelChoice& c) { return c.variant == "coopmat"; });
  if (profile.family == GpuFamily::Software) CHECK_FALSE(profile.target.matrix_units);
  CHECK(any_matrix == profile.target.matrix_units);
  if (profile.target.matrix_first) CHECK(options.front().variant == "coopmat");
  // Proposées sans être en tête (famille inconnue), puis en tête (famille connue).
  net::Target target = profile.target;
  target.matrix_units = true;
  if (target.subgroup_size == 0) target.subgroup_size = 32;
  target.matrix_first = false;
  const auto behind = require_value(net::candidates(graph, static_cast<std::size_t>(conv), target));
  REQUIRE(std::ranges::any_of(behind, [](const net::KernelChoice& c) { return c.variant == "coopmat"; }));
  CHECK(behind.front().variant != "coopmat");
  // Derrière le noyau direct ; les variantes que l'autotuner seul retient (Winograd à tuiles, FP8…) peuvent
  // suivre.
  const auto first_matrix = std::ranges::find_if(
      behind, [](const net::KernelChoice& c) { return c.variant.starts_with("coopmat"); });
  CHECK(std::ranges::any_of(behind.begin(), first_matrix,
                            [](const net::KernelChoice& c) { return c.variant == "direct"; }));
  target.matrix_first = true;
  const auto ahead = require_value(net::candidates(graph, static_cast<std::size_t>(conv), target));
  CHECK(ahead.front().variant == "coopmat");
  CHECK(ahead.size() == behind.size());
  if (profile.family == GpuFamily::NvidiaAda && profile.driver == DriverKind::NvidiaProprietary) {
    CHECK(profile.matrix_hardware);
    CHECK(profile.target.matrix_units);
  }
}

TEST_CASE("Autotuner : mesure, cache par appareil et relecture", "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  const DeviceProfile profile = profile_device(*rig.context);
  kirari::lower::test::ModelBuilder m;
  m.input("x", {1, 8, 16, 16});
  m.weight("w", {16, 8, 3, 3}, std::vector<float>(16 * 8 * 9, 0.02F));
  m.node("Conv", {"x", "w"}, {"y"}, {kirari::lower::test::attr_ints("pads", {1, 1, 1, 1})}).output("y");
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  const auto options = require_value(net::candidates(graph, 0, profile.target));
  REQUIRE(options.size() > 1);
  const std::filesystem::path file =
      std::filesystem::temp_directory_path() /
      std::format("kirari-autotune-{}.tsv", std::chrono::steady_clock::now().time_since_epoch().count());
  const net::TunerOptions quick{.warmup = 1, .passes = 3, .repeats = 2};
  net::KernelChoice best;
  {
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, file, quick);
    const net::Measured one = require_value(tuner.measure(graph, 0, options.front()));
    CHECK(one.median_us > 0.0);
    best = require_value(tuner.choose(graph, 0, options, "test"));
    CHECK(tuner.measured() == 1);
    CHECK(tuner.decisions().size() == 1);  // le choix tranché est journalisé (P2.45)
    CHECK(std::ranges::find(options, best) != options.end());
    (void)require_value(tuner.choose(graph, 0, options, "test"));
    CHECK(tuner.cached() == 1);
    require_ok(tuner.save());
  }
  net::Autotuner reread(*rig.context, *rig.memory, *rig.pipelines, profile, file, quick);
  CHECK(require_value(reread.choose(graph, 0, options, "test")) == best);
  CHECK(reread.measured() == 0);
  // Une autre résolution ou un autre modèle se mesure à part.
  (void)require_value(reread.choose(graph, 0, options, "autre"));
  CHECK(reread.measured() == 1);
  // Une autre version du même pilote : rien de remesuré, la sortie du choix revérifiée une fois. Un choix à
  // précision réduite, lui, se remesure (A45-01) : son gain de temps ne se reprend pas d'un pilote à l'autre.
  DeviceProfile updated = profile;
  updated.driver_build += "+1";
  updated.key = updated.stable_key + ":" + updated.driver_build;
  net::KernelChoice kept = best;
  {
    net::Autotuner after(*rig.context, *rig.memory, *rig.pipelines, updated, file, quick);
    kept = require_value(after.choose(graph, 0, options, "test"));
    if (net::low_precision(best)) {
      CHECK(after.measured() == 1);
      CHECK(after.reverified() == 0);
    } else {
      CHECK(kept == best);
      CHECK(after.measured() == 0);
      CHECK(after.reverified() == 1);
      CHECK(after.cached() == 1);
    }
    require_ok(after.save());
  }
  net::Autotuner settled(*rig.context, *rig.memory, *rig.pipelines, updated, file, quick);
  CHECK(require_value(settled.choose(graph, 0, options, "test")) == kept);
  CHECK(settled.reverified() == 0);
  CHECK(settled.cached() == 1);
  // Un autre pilote (ou une autre carte) se mesure à part.
  DeviceProfile other = profile;
  other.stable_key += "-autre";
  net::Autotuner elsewhere(*rig.context, *rig.memory, *rig.pipelines, other, file, quick);
  (void)require_value(elsewhere.choose(graph, 0, options, "test"));
  CHECK(elsewhere.measured() == 1);
  std::filesystem::remove(file);

  // Le sondage : tout est mesuré en entier sous un facteur immense, seul le plus rapide sous 1.
  net::Autotuner wide(*rig.context, *rig.memory, *rig.pipelines, profile, {},
                      {.warmup = 1, .passes = 2, .repeats = 1, .keep_within = 1e9});
  (void)require_value(wide.choose(graph, 0, options, "test"));
  CHECK(wide.pruned() == 0);
  net::Autotuner narrow(*rig.context, *rig.memory, *rig.pipelines, profile, {},
                        {.warmup = 1, .passes = 2, .repeats = 1, .keep_within = 1.0});
  CHECK(std::ranges::find(options, require_value(narrow.choose(graph, 0, options, "test"))) != options.end());
  CHECK(narrow.pruned() >= 1);
  CHECK(narrow.pruned() + narrow.rejected() < options.size());
}

TEST_CASE("Autotuner : table pré-réglée de la famille", "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  const DeviceProfile profile = profile_device(*rig.context);
  kirari::lower::test::ModelBuilder m;
  m.input("x", {1, 8, 16, 16});
  m.weight("w", {16, 8, 3, 3}, std::vector<float>(16 * 8 * 9, 0.02F));
  m.node("Conv", {"x", "w"}, {"y"}, {kirari::lower::test::attr_ints("pads", {1, 1, 1, 1})}).output("y");
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  const auto options = require_value(net::candidates(graph, 0, profile.target));
  REQUIRE(options.size() > 1);
  // Le dernier candidat aux sommes en float, souvent à trois ou quatre réglages : la table les porte tous.
  const auto full = std::ranges::find_last_if(options, [](const auto& c) { return !net::low_precision(c); });
  REQUIRE_FALSE(full.empty());
  const net::KernelChoice& preset = full.front();
  INFO(preset.variant << " (" << preset.tuning.size() << " réglages)");
  std::string tuning;
  for (const std::uint32_t t : preset.tuning) tuning += std::format("{}{}", tuning.empty() ? "" : ",", t);
  const std::uint64_t signature = net::layer_signature(graph, 0);
  const net::TunerOptions quick{.warmup = 1, .passes = 2, .repeats = 1};
  const auto tuner_with = [&](GpuFamily family, std::string_view text) {
    const std::array<net::PresetEntry, 1> entries{{{signature, preset.variant, text}}};
    const std::array<net::PresetTable, 1> tables{{{.family = family, .entries = entries}}};
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, quick, tables);
    const net::KernelChoice chosen = require_value(tuner.choose(graph, 0, options, "test"));
    return std::pair{chosen, tuner.measured()};
  };
  // De la table : rien de mesuré, la sortie revérifiée contre le noyau direct.
  {
    const std::array<net::PresetEntry, 1> entries{{{signature, preset.variant, tuning}}};
    const std::array<net::PresetTable, 1> tables{{{.family = profile.family, .entries = entries}}};
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, quick, tables);
    CHECK(require_value(tuner.choose(graph, 0, options, "test")) == preset);
    CHECK(tuner.measured() == 0);
    CHECK(tuner.reverified() == 1);
    CHECK(tuner.cached() == 1);
  }
  // Un choix à précision réduite lu dans la table : jamais repris sans mesure (A45-01, la table NvidiaAda
  // livrée jusqu'en novembre 2026 donnait 28 couches sur 29 en sommes float16).
  if (const auto low = std::ranges::find_if(options, net::low_precision); low != options.end()) {
    std::string text;
    for (const std::uint32_t t : low->tuning) text += std::format("{}{}", text.empty() ? "" : ",", t);
    const std::array<net::PresetEntry, 1> entries{{{signature, low->variant, text}}};
    const std::array<net::PresetTable, 1> tables{{{.family = profile.family, .entries = entries}}};
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, quick, tables);
    require_value(tuner.choose(graph, 0, options, "test"));
    CHECK(tuner.measured() == 1);
    CHECK(tuner.reverified() == 0);
  }
  // Une autre famille, des réglages qu'aucun candidat n'a, illisibles : mesuré.
  const GpuFamily other = profile.family == GpuFamily::NvidiaAda ? GpuFamily::AmdRdna4 : GpuFamily::NvidiaAda;
  CHECK(tuner_with(other, tuning).second == 1);
  CHECK(tuner_with(profile.family, tuning + ",7").second == 1);
  // Une table relevée sous un autre pilote que celui-ci : ignorée, la couche se mesure.
  {
    const std::array<net::PresetEntry, 1> entries{{{signature, preset.variant, tuning}}};
    const DriverKind elsewhere =
        profile.driver == DriverKind::Radv ? DriverKind::AmdProprietary : DriverKind::Radv;
    const std::array<net::PresetTable, 1> tables{
        {{.family = profile.family, .driver = elsewhere, .entries = entries}}};
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, quick, tables);
    require_value(tuner.choose(graph, 0, options, "test"));
    CHECK(tuner.measured() == 1);
  }
  CHECK(tuner_with(profile.family, "x").second == 1);
}

TEST_CASE("Autotuner : motif d'entrée pseudo-aléatoire et périodique", "[vk_backend][autotune]") {
  for (const auto& [type, period] : {std::pair{kirari::lower::DataType::F16, net::kPatternPeriodF16},
                                     std::pair{kirari::lower::DataType::F32, net::kPatternPeriodF32}}) {
    std::set<float> distinct;
    double mean = 0.0;
    for (std::uint64_t i = 0; i < period; ++i) {
      const float v = net::tuning_input(type, i);
      REQUIRE(v >= -1.0F);
      REQUIRE(v <= 1.0F);
      CHECK(net::tuning_input(type, i + period) == v);
      distinct.insert(v);
      mean += v;
    }
    mean /= period;
    CHECK(std::abs(mean) < 0.02);
    CHECK(distinct.size() > period / 4);
    // Un voisin, une ligne de 1920, un plan de 1920 × 1080 ne retombent pas sur la même valeur.
    std::size_t same = 0;
    for (std::uint64_t i = 0; i < 4096; ++i) {
      const float v = net::tuning_input(type, i);
      same += static_cast<std::size_t>(v == net::tuning_input(type, i + 1)) +
              static_cast<std::size_t>(v == net::tuning_input(type, i + 1920)) +
              static_cast<std::size_t>(v == net::tuning_input(type, i + (1920 * 1080)));
    }
    CHECK(same < 64);
  }
  const float h = net::tuning_input(kirari::lower::DataType::F16, 7);
  CHECK(kernels::ref::half_to_float(kernels::ref::float_to_half(h)) == h);
  CHECK(net::tuning_input(kirari::lower::DataType::I64, 3) == 0.0F);
}

// Chaque candidat d'une Conv 3 × 3 sur les entrées de tuning_input, contre le même calcul sur
// l'hôte : le motif couvre bien chaque élément, période après période (les entrées dépassent la
// période du type), et un noyau qui se tromperait de voisin y serait visible.
TEST_CASE("Autotuner : chaque candidat contre l'hôte, entrées pseudo-aléatoires", "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  const bool f16 = GENERATE(false, true);
  if (f16) require_f16(rig);
  const DeviceProfile profile = profile_device(*rig.context);
  constexpr std::int64_t kIn = 3;
  constexpr std::int64_t kOut = 4;
  constexpr std::int64_t kH = 72;
  constexpr std::int64_t kW = 88;  // 3 × 72 × 88 = 19 008 : au-delà des deux périodes
  std::vector<float> weights(kOut * kIn * 9);
  for (std::size_t k = 0; k < weights.size(); ++k)
    weights[k] = static_cast<float>(static_cast<int>((k * 7) % 11) - 5) * 0.0625F;
  kirari::lower::test::ModelBuilder m;
  m.input("x", {1, kIn, kH, kW}, f16 ? kirari::lower::onnx::kFloat16 : kirari::lower::onnx::kFloat);
  if (f16) {
    m.initializer(kirari::lower::test::tensor_f16("w", {kOut, kIn, 3, 3}, weights));
  } else {
    m.weight("w", {kOut, kIn, 3, 3}, weights);
  }
  m.node("Conv", {"x", "w"}, {"y"}, {kirari::lower::test::attr_ints("pads", {1, 1, 1, 1})})
      .output("y", f16 ? kirari::lower::onnx::kFloat16 : kirari::lower::onnx::kFloat);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  REQUIRE(graph.nodes.size() == 1);
  const kirari::lower::DataType type = f16 ? kirari::lower::DataType::F16 : kirari::lower::DataType::F32;
  std::vector<float> expected(static_cast<std::size_t>(kOut * kH * kW), 0.0F);
  float peak = 0.0F;
  for (std::int64_t o = 0; o < kOut; ++o) {
    for (std::int64_t y = 0; y < kH; ++y) {
      for (std::int64_t x = 0; x < kW; ++x) {
        double sum = 0.0;
        for (std::int64_t c = 0; c < kIn; ++c) {
          for (std::int64_t dy = -1; dy <= 1; ++dy) {
            for (std::int64_t dx = -1; dx <= 1; ++dx) {
              if (y + dy < 0 || y + dy >= kH || x + dx < 0 || x + dx >= kW) continue;
              const auto index = static_cast<std::uint64_t>((((c * kH) + y + dy) * kW) + x + dx);
              sum += static_cast<double>(
                         weights[static_cast<std::size_t>((((o * kIn) + c) * 9) + ((dy + 1) * 3) + dx + 1)]) *
                     net::tuning_input(type, index);
            }
          }
        }
        expected[static_cast<std::size_t>((((o * kH) + y) * kW) + x)] = static_cast<float>(sum);
        peak = std::max(peak, std::abs(static_cast<float>(sum)));
      }
    }
  }
  // Une sortie qui varie d'un pixel à l'autre : un motif constant la rendrait presque uniforme.
  CHECK(std::set<float>(expected.begin(), expected.end()).size() > expected.size() / 2);
  const auto options = require_value(net::candidates(graph, 0, profile.target));
  REQUIRE_FALSE(options.empty());
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {},
                       {.warmup = 0, .passes = 1, .repeats = 1});
  const float tolerance = f16 ? 4e-3F : 1e-5F;
  for (const net::KernelChoice& choice : options) {
    INFO(choice.variant);
    const net::Measured measured = require_value(tuner.measure(graph, 0, choice));
    REQUIRE(measured.output.size() == expected.size());
    std::size_t wrong = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
      const float slack = (tolerance * peak) + (tolerance * std::abs(expected[i]));
      wrong += static_cast<std::size_t>(!(std::abs(measured.output[i] - expected[i]) <= slack));
    }
    CHECK(wrong == 0);
    CHECK(measured.median_us > 0.0);
  }
}

TEST_CASE("Familles : pas de tuiles FP8 sur une RTX 50 sans mesure", "[vk_backend][family]") {
  // Intention du produit : RTX 50, pas de FP8 tant qu'aucune mesure ne le justifie (B45-08).
  CHECK_FALSE(vk::matrix_f8_allowed(vk::GpuFamily::NvidiaBlackwell));
  CHECK(vk::matrix_f8_allowed(vk::GpuFamily::NvidiaAda));
  // C45-05 : une famille inconnue (un RTX 50 à l'identifiant hors des tables) n'a pas de FP8 non plus.
  CHECK_FALSE(vk::matrix_f8_allowed(vk::GpuFamily::Unknown));
}

// C45-06 : des estampilles égales (petit nœud, horloge grossière) n'accusent pas l'horloge ; à l'envers, oui.
TEST_CASE("Autotuner : les estampilles égales allongent la passe, celles à l'envers accusent l'horloge",
          "[vk_backend][autotune]") {
  using vk::net::check_stamps;
  using vk::net::StampCheck;
  CHECK(check_stamps(std::vector<std::uint64_t>{10, 20, 35}) == StampCheck::Ok);
  CHECK(check_stamps(std::vector<std::uint64_t>{10, 10, 35}) == StampCheck::Flat);
  CHECK(check_stamps(std::vector<std::uint64_t>{10, 20, 20}) == StampCheck::Flat);
  CHECK(check_stamps(std::vector<std::uint64_t>{10, 30, 20}) == StampCheck::Backwards);
  CHECK(check_stamps(std::vector<std::uint64_t>{10, 10, 5}) == StampCheck::Backwards);
  CHECK(check_stamps(std::vector<std::uint64_t>{}) == StampCheck::Ok);
  // Les dispatchs par passe quadruplent jusqu'au plafond, jamais au-delà.
  CHECK(vk::net::longer_repeats(3) == 12);
  CHECK(vk::net::longer_repeats(12) == 48);
  CHECK(vk::net::longer_repeats(48) == 192);
  CHECK(vk::net::longer_repeats(192) == vk::net::kMaxStampRepeats);
  CHECK(vk::net::longer_repeats(0) == 4);
}
