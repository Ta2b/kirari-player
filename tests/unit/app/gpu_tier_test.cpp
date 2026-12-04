#include "chain/plan/gpu_tier.h"

#include <algorithm>
#include <array>

#include <catch2/catch_test_macros.hpp>

#include "app/play/engines/engine_install.h"
#include "app/play/engines/nvidia_generations.h"
#include "app/play/ui/chain_labels.h"
#include "french_ui.h"

using namespace kirari;
using namespace kirari::app::play;

namespace {

constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;

TierEstimate of(std::string name, GpuVendor vendor, std::uint64_t vram_gib = 8, bool tensor = false,
                bool wmma = false) {
  return estimate_tier(GpuFacts{.name = std::move(name),
                                .vendor = vendor,
                                .vram_bytes = vram_gib * kGiB,
                                .tensor_cores = tensor,
                                .wmma = wmma});
}

}  // namespace

TEST_CASE("la table embarquée se lit et couvre les quatre fabricants", "[gpu_tier]") {
  kirari::app::play::FrenchUi french;
  const TierTable& table = builtin_tier_table();
  REQUIRE(table.rules.size() > 50);
  for (const GpuVendor vendor : {GpuVendor::Nvidia, GpuVendor::Amd, GpuVendor::Intel, GpuVendor::Apple}) {
    CHECK(std::ranges::any_of(table.rules, [&](const TierRule& rule) { return rule.vendor == vendor; }));
  }
}

TEST_CASE("des cartes connues tombent dans la tranche attendue", "[gpu_tier]") {
  kirari::app::play::FrenchUi french;
  CHECK(of("NVIDIA GeForce RTX 4090", GpuVendor::Nvidia, 24, true).tier == Tier::Ultra);
  CHECK(of("NVIDIA GeForce RTX 4070 Ti", GpuVendor::Nvidia, 12, true).tier == Tier::Quality);
  CHECK(of("NVIDIA GeForce RTX 3060", GpuVendor::Nvidia, 12, true).tier == Tier::Fast);
  CHECK(of("NVIDIA GeForce GTX 1060 6GB", GpuVendor::Nvidia, 6).tier == Tier::Economy);
  CHECK(of("NVIDIA GeForce GT 1030", GpuVendor::Nvidia, 2).tier == Tier::Economy);
  CHECK(of("AMD Radeon RX 7900 XTX (RADV NAVI31)", GpuVendor::Amd, 24, false, true).tier == Tier::Quality);
  CHECK(of("AMD Radeon RX 6600", GpuVendor::Amd, 8).tier == Tier::Fast);
  CHECK(of("AMD Radeon RX 580 Series", GpuVendor::Amd, 8).tier == Tier::Economy);
  CHECK(of("Intel(R) Arc(tm) A770 Graphics", GpuVendor::Intel, 16).tier == Tier::Normal);
  CHECK(of("Intel(R) UHD Graphics 630", GpuVendor::Intel, 1).tier == Tier::Economy);
  CHECK(of("Apple M3 Pro", GpuVendor::Apple, 18).tier == Tier::Quality);
  CHECK(of("Apple M2", GpuVendor::Apple, 8).tier == Tier::Normal);
  // P3.14 : les portables une tranche sous la carte de bureau ; « RTX A » pris modèle par modèle.
  CHECK(of("NVIDIA GeForce RTX 4090 Laptop GPU", GpuVendor::Nvidia, 16, true).tier == Tier::Quality);
  CHECK(of("NVIDIA GeForce RTX 4070 Laptop GPU", GpuVendor::Nvidia, 8, true).tier == Tier::Normal);
  CHECK(of("NVIDIA RTX A500 Laptop GPU", GpuVendor::Nvidia, 4, true).tier == Tier::Fast);
  CHECK(of("NVIDIA RTX A6000", GpuVendor::Nvidia, 48, true).tier == Tier::Quality);
}

TEST_CASE("les iGPU sont signalés", "[gpu_tier]") {
  kirari::app::play::FrenchUi french;
  CHECK(of("AMD Radeon Graphics (RADV GFX1103_R1)", GpuVendor::Amd, 1).integrated);
  CHECK(of("Intel(R) Iris(R) Xe Graphics", GpuVendor::Intel, 1).integrated);
  CHECK_FALSE(of("NVIDIA GeForce RTX 4070 Ti", GpuVendor::Nvidia, 12, true).integrated);
}

TEST_CASE("les RTX portables sans règle à leur nom passent sous la carte de bureau (A07-08)", "[gpu_tier]") {
  kirari::app::play::FrenchUi french;
  const auto nvidia = [](std::string name) { return of(std::move(name), GpuVendor::Nvidia, 8, true).tier; };
  CHECK(nvidia("NVIDIA GeForce RTX 4060") == Tier::Fast);
  CHECK(nvidia("NVIDIA GeForce RTX 4060 Laptop GPU") == Tier::Fast);
  CHECK(nvidia("NVIDIA GeForce RTX 4050 Laptop GPU") == Tier::Fast);
  CHECK(nvidia("NVIDIA GeForce RTX 3060 Laptop GPU") == Tier::Fast);
  CHECK(nvidia("NVIDIA GeForce RTX 2070 Laptop GPU") == Tier::Fast);
  CHECK(nvidia("NVIDIA GeForce RTX 4070 Laptop GPU") == Tier::Normal);  // sa règle nommée reste devant
  CHECK(nvidia("NVIDIA GeForce RTX 4090 Laptop GPU") == Tier::Quality);
  // Les portables RTX 20 disent « Max-Q », pas « Laptop » (A37-04).
  CHECK(nvidia("NVIDIA GeForce RTX 2080 with Max-Q Design") == Tier::Normal);
  CHECK(nvidia("NVIDIA GeForce RTX 2070 with Max-Q Design") == Tier::Fast);
  // Turing et Ampere hors 3090 et 3080 Ti : Normal, faute de mesure en Qualité (B07-04).
  CHECK(nvidia("NVIDIA GeForce RTX 2080") == Tier::Normal);
  CHECK(nvidia("NVIDIA GeForce RTX 3070") == Tier::Normal);
  CHECK(nvidia("NVIDIA GeForce RTX 3080 Ti") == Tier::Quality);
  CHECK(nvidia("NVIDIA GeForce RTX 3090") == Tier::Quality);
  // Le README range ces cartes dans la même colonne (C38-01) : le tableau doit suivre ces classements.
  CHECK(nvidia("NVIDIA GeForce RTX 3080") == Tier::Normal);
  CHECK(nvidia("NVIDIA GeForce RTX 4070") == Tier::Quality);
  CHECK(nvidia("NVIDIA GeForce RTX 5070") == Tier::Quality);
  // La Quadro RTX 6000 (Turing) n'est pas la RTX 6000 Ada ; la RTX A400 n'est pas une RTX A4000.
  CHECK(nvidia("NVIDIA Quadro RTX 6000") == Tier::Normal);
  // C37-09 : la RTX 3050 de bureau rejoint la portable ; les Quadro RTX 4000 et 5000 prennent leur règle.
  CHECK(nvidia("NVIDIA GeForce RTX 3050") == Tier::Fast);
  CHECK(nvidia("NVIDIA GeForce RTX 3060") == Tier::Fast);
  // Classées par puissance pour kirari, pas par date : la 2080 Ti au-dessus de la 3060, la 1080 Ti (sans
  // cœurs Tensor) sous la 2060, les GTX en Économe (le grade seul).
  CHECK(nvidia("NVIDIA GeForce RTX 2080 Ti") == Tier::Normal);
  CHECK(nvidia("NVIDIA GeForce RTX 3060 Ti") == Tier::Normal);
  CHECK(nvidia("NVIDIA GeForce RTX 2070 SUPER") == Tier::Normal);
  CHECK(nvidia("NVIDIA GeForce RTX 2060 SUPER") == Tier::Fast);
  CHECK(nvidia("NVIDIA GeForce GTX 1080 Ti") == Tier::Fast);
  CHECK(nvidia("NVIDIA GeForce GTX 1080") == Tier::Economy);
  CHECK(nvidia("NVIDIA GeForce GTX 1660 SUPER") == Tier::Economy);
  CHECK(nvidia("NVIDIA GeForce GTX 1650 with Max-Q Design") == Tier::Economy);
  CHECK(nvidia("NVIDIA GeForce RTX 4070 Ti SUPER") == Tier::Ultra);
  CHECK(nvidia("NVIDIA GeForce RTX 4060 Ti") == Tier::Normal);
  CHECK(nvidia("NVIDIA Quadro RTX 4000") == Tier::Fast);
  CHECK(nvidia("NVIDIA Quadro RTX 5000") == Tier::Normal);
  CHECK(nvidia("NVIDIA RTX 6000 Ada Generation") == Tier::Ultra);
  CHECK(nvidia("NVIDIA RTX A400") == Tier::Economy);
  CHECK(nvidia("NVIDIA RTX A4000") == Tier::Normal);
  CHECK(nvidia("NVIDIA RTX A4500") == Tier::Normal);
}

// A37-12 : une table par famille NVIDIA, la tranche, l'architecture présumée et le FP8 présumé (moteur,
// et SPAN FP8) ensemble : un nom qui change de règle ou d'architecture se voit ici. RTX 50 (sm120) : pas de
// FP8 tant qu'aucune mesure ne le justifie (B21-01).
TEST_CASE("les décisions par famille NVIDIA, du nom à la tranche et au FP8 (A37-12)", "[gpu_tier]") {
  kirari::app::play::FrenchUi french;
  struct Row {
    const char* name;
    Tier tier;
    const char* arch;
    bool fp8;
    bool span_fp8;
  };
  constexpr std::array kRows{
      Row{"NVIDIA GeForce RTX 2060", Tier::Fast, "sm75", false, false},
      Row{"NVIDIA GeForce RTX 2070 with Max-Q Design", Tier::Fast, "sm75", false, false},
      Row{"NVIDIA GeForce RTX 2050", Tier::Economy, "sm86", false, false},
      Row{"NVIDIA GeForce RTX 3050 Laptop GPU", Tier::Fast, "sm86", false, false},
      Row{"NVIDIA GeForce RTX 3050 A Laptop GPU", Tier::Fast, "sm89", true, true},
      Row{"NVIDIA GeForce RTX 3080", Tier::Normal, "sm86", false, false},
      Row{"NVIDIA GeForce RTX 4060 Laptop GPU", Tier::Fast, "sm89", true, true},
      Row{"NVIDIA GeForce RTX 4070 Ti", Tier::Quality, "sm89", true, true},
      Row{"NVIDIA GeForce RTX 4090", Tier::Ultra, "sm89", true, true},
      Row{"NVIDIA GeForce RTX 5070 Laptop GPU", Tier::Normal, "sm120", false, false},
      Row{"NVIDIA GeForce RTX 5090", Tier::Ultra, "sm120", false, false},
      Row{"NVIDIA RTX A2000", Tier::Fast, "sm86", false, false},
      Row{"NVIDIA RTX 4000 Ada Generation", Tier::Normal, "sm89", true, true},
      Row{"NVIDIA RTX PRO 6000 Blackwell Workstation Edition", Tier::Ultra, "sm120", false, false},
      Row{"NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", Tier::Ultra, "sm120", false, false},
      Row{"NVIDIA RTX PRO 4000 Blackwell", Tier::Quality, "sm120", false, false},
      Row{"NVIDIA RTX PRO 2000 Blackwell", Tier::Normal, "sm120", false, false},
      Row{"NVIDIA RTX PRO 5000 Blackwell Generation Laptop GPU", Tier::Quality, "sm120", false, false},
      Row{"NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU", Tier::Fast, "sm120", false, false},
  };
  for (const Row& row : kRows) {
    INFO(row.name);
    const TierEstimate estimate = of(row.name, GpuVendor::Nvidia, 8, true);
    CHECK(estimate.matched);
    CHECK(estimate.tier == row.tier);
    CHECK(cuda_arch_from_name(row.name) == row.arch);
    CHECK(fp8_presumed(row.name) == row.fp8);
    CHECK(span_fp8_presumed(row.name) == row.span_fp8);
  }
}

TEST_CASE("une carte inconnue reçoit une estimation par ses faits", "[gpu_tier]") {
  kirari::app::play::FrenchUi french;
  const TierEstimate rtx = of("NVIDIA GeForce RTX 9999", GpuVendor::Nvidia, 32, true);
  CHECK_FALSE(rtx.matched);
  CHECK(rtx.tier == Tier::Quality);
  CHECK(of("NVIDIA Future 1", GpuVendor::Nvidia, 8, true).tier == Tier::Normal);
  CHECK(of("Mystery GPU", GpuVendor::Other, 8).tier == Tier::Fast);
  CHECK(of("Mystery GPU", GpuVendor::Other, 1).tier == Tier::Economy);
}

TEST_CASE("une règle plus précise passe avant une plus générale", "[gpu_tier]") {
  kirari::app::play::FrenchUi french;
  const auto table = parse_tier_table(R"(rules = [
    { vendor = "nvidia", contains = ["rtx 4070"], tier = 3 },
    { vendor = "nvidia", contains = ["rtx 40"], tier = 2 } ])");
  REQUIRE(table);
  const GpuFacts gpu{.name = "NVIDIA GeForce RTX 4070", .vendor = GpuVendor::Nvidia};
  CHECK(estimate_tier(*table, gpu).tier == Tier::Quality);
  CHECK(
      estimate_tier(*table, GpuFacts{.name = "NVIDIA GeForce RTX 4060", .vendor = GpuVendor::Nvidia}).tier ==
      Tier::Normal);
}

TEST_CASE("un gpu_tiers.toml invalide est refusé", "[gpu_tier]") {
  kirari::app::play::FrenchUi french;
  CHECK_FALSE(parse_tier_table("rules = ["));
  CHECK_FALSE(parse_tier_table("version = 1"));
  CHECK_FALSE(parse_tier_table(R"(rules = [ { vendor = "matrox", contains = ["x"], tier = 1 } ])"));
  CHECK_FALSE(parse_tier_table(R"(rules = [ { vendor = "amd", contains = ["x"], tier = 9 } ])"));
  CHECK_FALSE(parse_tier_table(R"(rules = [ { vendor = "amd", contains = [], tier = 1 } ])"));
}

TEST_CASE("les noms de tranche", "[gpu_tier]") {
  kirari::app::play::FrenchUi french;
  CHECK(tier_label(Tier::Economy) == "Économe");
  CHECK(tier_label(Tier::Ultra) == "Ultra");
  // Les noms du menu : Tier::Quality est le niveau Qualité, Tier::Fast le niveau Rapide.
  CHECK(tier_label(Tier::Quality) == "Qualité");
  CHECK(tier_label(Tier::Fast) == "Rapide");
}

namespace kirari::app::play {
namespace {

TEST_CASE("Générations NVIDIA : une ligne par génération, seule l'Ada mesurée", "[app][gpu_tier]") {
  int measured = 0;
  for (const GenerationRow& row : nvidia_generations()) {
    CHECK_FALSE(row.archs.empty());
    CHECK_FALSE(row.deduced.empty());
    if (row.measured != "rien") ++measured;
    for (const std::string_view arch : row.archs)
      CHECK(generation_of_arch(arch)->generation == row.generation);
  }
  CHECK(measured == 1);
  CHECK(generation_of_arch("sm89")->generation == NvidiaGeneration::Ada);
  CHECK(generation_of_arch("sm120")->span_native);
  CHECK(generation_of_arch("sm86")->span_native);
  CHECK(generation_of_arch("sm75")->span_native);
  CHECK_FALSE(generation_of_arch("sm75")->fp8);
  CHECK_FALSE(generation_of_arch("sm86")->fp8);
  CHECK_FALSE(generation_of_arch("sm61"));
}

}  // namespace
}  // namespace kirari::app::play
