#include "chain/plan/gpu_tier.h"

#include <algorithm>
#include <array>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "app/play/engines/cuda_arch.h"
#include "app/play/engines/nvidia_generations.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/chain_labels.h"
#include "chain/plan/gpu_facts.h"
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

TEST_CASE("the embedded table reads and covers the four vendors", "[gpu_tier]") {
  kirari::app::play::FrenchUi french;
  const TierTable& table = builtin_tier_table();
  REQUIRE(table.rules.size() > 50);
  for (const GpuVendor vendor : {GpuVendor::Nvidia, GpuVendor::Amd, GpuVendor::Intel, GpuVendor::Apple}) {
    CHECK(std::ranges::any_of(table.rules, [&](const TierRule& rule) { return rule.vendor == vendor; }));
  }
}

TEST_CASE("known cards fall into the expected tier", "[gpu_tier]") {
  kirari::app::play::FrenchUi french;
  CHECK(of("NVIDIA GeForce RTX 4090", GpuVendor::Nvidia, 24, true).tier == Tier::Ultra);
  CHECK(of("NVIDIA GeForce RTX 4070 Ti", GpuVendor::Nvidia, 12, true).tier == Tier::Quality);
  CHECK(of("NVIDIA GeForce RTX 3060", GpuVendor::Nvidia, 12, true).tier == Tier::Fast);
  CHECK(of("NVIDIA GeForce GTX 1060 6GB", GpuVendor::Nvidia, 6).tier == Tier::Economy);
  CHECK(of("NVIDIA GeForce GT 1030", GpuVendor::Nvidia, 2).tier == Tier::Economy);
  CHECK(of("AMD Radeon RX 7900 XTX (RADV NAVI31)", GpuVendor::Amd, 24, false, true).tier == Tier::Quality);
  CHECK(of("AMD Radeon RX 6600", GpuVendor::Amd, 8).tier == Tier::Fast);
  CHECK(of("AMD Radeon RX 580 Series", GpuVendor::Amd, 8).tier == Tier::Economy);
  // Arc and RDNA 2: no matrix units used by the Vulkan backend by default, Fast until a measurement.
  CHECK(of("Intel(R) Arc(tm) A770 Graphics", GpuVendor::Intel, 16).tier == Tier::Fast);
  CHECK(of("Intel(R) Arc(TM) B580 Graphics", GpuVendor::Intel, 12).tier == Tier::Fast);
  CHECK(of("AMD Radeon RX 6800 XT", GpuVendor::Amd, 16).tier == Tier::Fast);
  CHECK(of("AMD Radeon RX 6900 XT", GpuVendor::Amd, 16).tier == Tier::Fast);
  CHECK(of("Intel(R) UHD Graphics 630", GpuVendor::Intel, 1).tier == Tier::Economy);
  CHECK(of("Apple M3 Pro", GpuVendor::Apple, 18).tier == Tier::Quality);
  CHECK(of("Apple M2", GpuVendor::Apple, 8).tier == Tier::Normal);
  // Laptops one tier below the desktop card; "RTX A" taken model by model.
  CHECK(of("NVIDIA GeForce RTX 4090 Laptop GPU", GpuVendor::Nvidia, 16, true).tier == Tier::Quality);
  CHECK(of("NVIDIA GeForce RTX 4070 Laptop GPU", GpuVendor::Nvidia, 8, true).tier == Tier::Normal);
  CHECK(of("NVIDIA RTX A500 Laptop GPU", GpuVendor::Nvidia, 4, true).tier == Tier::Fast);
  CHECK(of("NVIDIA RTX A6000", GpuVendor::Nvidia, 48, true).tier == Tier::Quality);
}

TEST_CASE("Strix Halo takes the same tier under RADV and under Windows", "[gpu_tier]") {
  kirari::app::play::FrenchUi french;
  const Tier radv = of("AMD Radeon 8050S Graphics (RADV GFX1151)", GpuVendor::Amd, 32, false, true).tier;
  CHECK(radv == Tier::Normal);
  CHECK(of("AMD Radeon(TM) 8050S Graphics", GpuVendor::Amd, 32, false, true).tier == radv);
  CHECK(of("AMD Radeon(TM) 8040S Graphics", GpuVendor::Amd, 32, false, true).tier == radv);
  CHECK(of("AMD Radeon(TM) 8060S Graphics", GpuVendor::Amd, 32, false, true).tier == radv);
}

TEST_CASE("iGPUs are flagged", "[gpu_tier]") {
  kirari::app::play::FrenchUi french;
  CHECK(of("AMD Radeon Graphics (RADV GFX1103_R1)", GpuVendor::Amd, 1).integrated);
  CHECK(of("Intel(R) Iris(R) Xe Graphics", GpuVendor::Intel, 1).integrated);
  CHECK_FALSE(of("NVIDIA GeForce RTX 4070 Ti", GpuVendor::Nvidia, 12, true).integrated);
}

TEST_CASE("an unknown iGPU is told by its device type, not its shared memory", "[gpu_tier]") {
  kirari::app::play::FrenchUi french;
  // Mesa announces the system memory as the DEVICE_LOCAL heap of a recent Intel iGPU, under a generic name.
  GpuFacts raptor{.name = "Intel(R) Graphics (RPL-S)", .vendor = GpuVendor::Intel, .vram_bytes = 16 * kGiB};
  raptor.integrated = true;
  const TierEstimate estimate = estimate_tier(raptor);
  CHECK(estimate.tier == Tier::Economy);
  CHECK(estimate.integrated);
  // An unknown dedicated card with matrix units keeps its estimate; XMX counts as matrix units.
  CHECK(estimate_tier(GpuFacts{.name = "Intel(R) Arc(TM) B990",
                               .vendor = GpuVendor::Intel,
                               .vram_bytes = 16 * kGiB,
                               .xmx = true})
            .tier != Tier::Economy);
  CHECK(estimate_tier(GpuFacts{.name = "Intel(R) Xe Future",
                               .vendor = GpuVendor::Intel,
                               .vram_bytes = 16 * kGiB,
                               .xmx = true})
            .tier == Tier::Quality);
}

TEST_CASE("broad name rules no longer catch dedicated cards", "[gpu_tier]") {
  kirari::app::play::FrenchUi french;
  // "r9" was for the R9 290/390; "arc", "graphics" for the Meteor Lake iGPU.
  CHECK(of("AMD Radeon AI PRO R9700", GpuVendor::Amd, 32, false, true).tier >= Tier::Quality);
  const TierEstimate b60 = of("Intel(R) Arc(TM) Pro B60 Graphics", GpuVendor::Intel, 24);
  CHECK(b60.tier == Tier::Fast);
  CHECK_FALSE(b60.integrated);
  CHECK(of("Intel(R) Arc(TM) Pro A60 Graphics", GpuVendor::Intel, 12).tier == Tier::Fast);
  CHECK_FALSE(of("Intel(R) Arc(TM) Pro A40 Graphics", GpuVendor::Intel, 6).integrated);
  CHECK(of("AMD Radeon Graphics (RADV GFX1201)", GpuVendor::Amd, 16, false, true).tier != Tier::Economy);
  CHECK(of("AMD Radeon Graphics (RADV GFX1200)", GpuVendor::Amd, 16, false, true).tier == Tier::Normal);
  // The Meteor Lake iGPU under Windows stays an Economy iGPU.
  const TierEstimate meteor = of("Intel(R) Arc(TM) Graphics", GpuVendor::Intel, 16);
  CHECK(meteor.tier == Tier::Economy);
  CHECK(meteor.integrated);
}

// A name takes the rank of its chip: a rule for a longer or a shorter name must not put a card above one that
// has as many units, or more.
TEST_CASE("cards of the same chip, or a smaller one, do not rank above", "[gpu_tier]") {
  kirari::app::play::FrenchUi french;
  const auto amd = [](std::string name, bool wmma = false) {
    return of(std::move(name), GpuVendor::Amd, 8, false, wmma);
  };
  // Navi 33, whatever the product: the RX 7600's.
  const Tier navi33 = amd("AMD Radeon RX 7600", true).tier;
  CHECK(navi33 == Tier::Fast);
  for (const char* name : {"AMD Radeon RX 7700S", "AMD Radeon RX 7650 GRE", "AMD Radeon RX 7400",
                           "AMD Radeon RX 7300", "AMD Radeon RX 7700S (RADV NAVI33)"}) {
    INFO(name);
    CHECK(amd(name, true).tier == navi33);
  }
  CHECK(amd("AMD Radeon RX 7700 XT", true).tier == Tier::Normal);
  // The Radeon 700M and 800M by their units: 12 on the 780M and the 880M, fewer on the others.
  const Tier radeon_780m = amd("AMD Radeon 780M Graphics").tier;
  for (const char* name : {"AMD Radeon(TM) 820M Graphics", "AMD Radeon 840M Graphics",
                           "AMD Radeon(TM) 860M Graphics", "AMD Radeon 880M Graphics"}) {
    INFO(name);
    const TierEstimate estimate = amd(name);
    CHECK(estimate.tier == radeon_780m);
    CHECK(estimate.integrated);
  }
  // Panther Lake (12 and 10 Xe3 cores) and the Arc 130T (7) against the Arc 140V (8) and 130V (7).
  const auto intel = [](std::string name) { return of(std::move(name), GpuVendor::Intel, 16); };
  CHECK(intel("Intel(R) Arc(TM) 140V GPU (16GB)").tier == Tier::Fast);
  for (const char* name :
       {"Intel(R) Arc(TM) B390 GPU", "Intel(R) Arc(TM) B370 Graphics", "Intel(R) Arc(TM) Pro B390 GPU",
        "Intel(R) Arc(TM) 130V GPU", "Intel(R) Arc(TM) 130T GPU", "Intel(R) Arc(TM) 140T GPU"}) {
    INFO(name);
    CHECK(intel(name).tier == Tier::Fast);
    CHECK(intel(name).integrated);
  }
  // The professional laptops go with the GeForce laptop of as many cores.
  const auto laptop = [](std::string name) { return of(std::move(name), GpuVendor::Nvidia, 12, true).tier; };
  struct Pair {
    const char* professional;
    const char* geforce;
  };
  for (const Pair& pair : {
           Pair{"NVIDIA RTX 5000 Ada Generation Laptop GPU", "NVIDIA GeForce RTX 4090 Laptop GPU"},
           Pair{"NVIDIA RTX 4000 Ada Generation Laptop GPU", "NVIDIA GeForce RTX 4080 Laptop GPU"},
           Pair{"NVIDIA RTX 3000 Ada Generation Laptop GPU", "NVIDIA GeForce RTX 4070 Laptop GPU"},
           Pair{"NVIDIA RTX 2000 Ada Generation Laptop GPU", "NVIDIA GeForce RTX 4060 Laptop GPU"},
           Pair{"NVIDIA RTX PRO 5000 Blackwell Generation Laptop GPU", "NVIDIA GeForce RTX 5090 Laptop GPU"},
           Pair{"NVIDIA RTX PRO 4000 Blackwell Generation Laptop GPU", "NVIDIA GeForce RTX 5080 Laptop GPU"},
           Pair{"NVIDIA RTX PRO 3000 Blackwell Generation Laptop GPU",
                "NVIDIA GeForce RTX 5070 Ti Laptop GPU"},
           Pair{"NVIDIA RTX PRO 2000 Blackwell Generation Laptop GPU", "NVIDIA GeForce RTX 5060 Laptop GPU"},
           Pair{"NVIDIA RTX A5500 Laptop GPU", "NVIDIA GeForce RTX 3080 Ti Laptop GPU"},
           Pair{"NVIDIA RTX A5000 Laptop GPU", "NVIDIA GeForce RTX 3080 Laptop GPU"},
           Pair{"NVIDIA RTX A4500 Laptop GPU", "NVIDIA GeForce RTX 3070 Ti Laptop GPU"},
       }) {
    INFO(pair.professional << " / " << pair.geforce);
    CHECK(laptop(pair.professional) == laptop(pair.geforce));
  }
  // 5120 cores: between the RTX 4070 Laptop's 4608 and the RTX 4080 Laptop's 7424.
  CHECK(laptop("NVIDIA RTX 3500 Ada Generation Laptop GPU") == Tier::Normal);
  // 48 units of RDNA 4, as in the RX 9070 GRE.
  const Tier rx9070gre = amd("AMD Radeon RX 9070 GRE", true).tier;
  for (const char* name :
       {"AMD Radeon AI PRO R9600D", "AMD Radeon AI PRO R9600", "AMD Radeon AI PRO R9600D (RADV GFX1201)"}) {
    INFO(name);
    CHECK(amd(name, true).tier == rx9070gre);
    CHECK(amd_matrix_cores(name));
  }
  // Mesa names Lunar Lake after its generation: the Arc 140V or 130V of Windows.
  const TierEstimate lunar = intel("Intel(R) Graphics (LNL)");
  CHECK(lunar.tier == intel("Intel(R) Arc(TM) 140V GPU (16GB)").tier);
  CHECK(lunar.integrated);
  // TU117, as in the GTX 1650, without Tensor cores.
  const auto turing = [](std::string name) { return of(std::move(name), GpuVendor::Nvidia, 4).tier; };
  CHECK(turing("NVIDIA GeForce GTX 1650") == Tier::Economy);
  for (const char* name :
       {"Quadro T1000", "Quadro T2000", "NVIDIA T400 4GB", "NVIDIA T500", "NVIDIA T550 Laptop GPU",
        "NVIDIA T600 Laptop GPU", "NVIDIA T1000 8GB", "NVIDIA T1200 Laptop GPU"}) {
    INFO(name);
    CHECK(turing(name) == Tier::Economy);
  }
  // The Tesla T4 (TU104) has them: no rule of the T series takes it.
  CHECK(of("NVIDIA T4", GpuVendor::Nvidia, 16, true).tier > Tier::Economy);
}

TEST_CASE("laptop RTX cards without a rule for their name go under the desktop card (A07-08)", "[gpu_tier]") {
  kirari::app::play::FrenchUi french;
  const auto nvidia = [](std::string name) { return of(std::move(name), GpuVendor::Nvidia, 8, true).tier; };
  CHECK(nvidia("NVIDIA GeForce RTX 4060") == Tier::Fast);
  CHECK(nvidia("NVIDIA GeForce RTX 4060 Laptop GPU") == Tier::Fast);
  CHECK(nvidia("NVIDIA GeForce RTX 4050 Laptop GPU") == Tier::Fast);
  CHECK(nvidia("NVIDIA GeForce RTX 3060 Laptop GPU") == Tier::Fast);
  CHECK(nvidia("NVIDIA GeForce RTX 2070 Laptop GPU") == Tier::Fast);
  CHECK(nvidia("NVIDIA GeForce RTX 4070 Laptop GPU") == Tier::Normal);  // its named rule stays in front
  CHECK(nvidia("NVIDIA GeForce RTX 4090 Laptop GPU") == Tier::Quality);
  // RTX 20 laptops say "Max-Q", not "Laptop".
  CHECK(nvidia("NVIDIA GeForce RTX 2080 with Max-Q Design") == Tier::Normal);
  CHECK(nvidia("NVIDIA GeForce RTX 2070 with Max-Q Design") == Tier::Fast);
  // Turing and Ampere except the 3090 and 3080 Ti: Normal, for lack of a measurement in Quality.
  CHECK(nvidia("NVIDIA GeForce RTX 2080") == Tier::Normal);
  CHECK(nvidia("NVIDIA GeForce RTX 3070") == Tier::Normal);
  CHECK(nvidia("NVIDIA GeForce RTX 3080 Ti") == Tier::Quality);
  CHECK(nvidia("NVIDIA GeForce RTX 3090") == Tier::Quality);
  // The README puts these cards in the same column: the table must follow these rankings.
  CHECK(nvidia("NVIDIA GeForce RTX 3080") == Tier::Normal);
  CHECK(nvidia("NVIDIA GeForce RTX 4070") == Tier::Quality);
  CHECK(nvidia("NVIDIA GeForce RTX 5070") == Tier::Quality);
  // The Quadro RTX 6000 (Turing) is not the RTX 6000 Ada; the RTX A400 is not an RTX A4000.
  CHECK(nvidia("NVIDIA Quadro RTX 6000") == Tier::Normal);
  // The desktop RTX 3050 joins the laptop one; the Quadro RTX 4000 and 5000 take their own rule.
  CHECK(nvidia("NVIDIA GeForce RTX 3050") == Tier::Fast);
  CHECK(nvidia("NVIDIA GeForce RTX 3060") == Tier::Fast);
  // Ranked by power for kirari, not by date: the 2080 Ti above the 3060, the 1080 Ti (without Tensor cores)
  // below the 2060, the GTX cards in Economy (the grade alone).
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

// One table per NVIDIA family, with the tier, the presumed architecture and the presumed FP8 (engine, and
// SPAN FP8) together: a name that changes rule or architecture shows here. RTX 50 (sm120): no FP8 as long as
// no measurement justifies it.
TEST_CASE("the decisions per NVIDIA family, from the name to the tier and the architecture (A37-12)",
          "[gpu_tier]") {
  kirari::app::play::FrenchUi french;
  struct Row {
    const char* name;
    Tier tier;
    const char* arch;
  };
  constexpr std::array kRows{
      Row{"NVIDIA GeForce RTX 2060", Tier::Fast, "sm75"},
      Row{"NVIDIA GeForce RTX 2070 with Max-Q Design", Tier::Fast, "sm75"},
      Row{"NVIDIA GeForce RTX 2050", Tier::Economy, "sm86"},
      Row{"NVIDIA GeForce RTX 3050 Laptop GPU", Tier::Fast, "sm86"},
      Row{"NVIDIA GeForce RTX 3050 A Laptop GPU", Tier::Fast, "sm89"},
      Row{"NVIDIA GeForce RTX 3080", Tier::Normal, "sm86"},
      Row{"NVIDIA GeForce RTX 4060 Laptop GPU", Tier::Fast, "sm89"},
      Row{"NVIDIA GeForce RTX 4070 Ti", Tier::Quality, "sm89"},
      Row{"NVIDIA GeForce RTX 4090", Tier::Ultra, "sm89"},
      Row{"NVIDIA GeForce RTX 5070 Laptop GPU", Tier::Normal, "sm120"},
      Row{"NVIDIA GeForce RTX 5090", Tier::Ultra, "sm120"},
      Row{"NVIDIA RTX A2000", Tier::Fast, "sm86"},
      Row{"NVIDIA RTX 4000 Ada Generation", Tier::Normal, "sm89"},
      Row{"NVIDIA RTX PRO 6000 Blackwell Workstation Edition", Tier::Ultra, "sm120"},
      Row{"NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", Tier::Ultra, "sm120"},
      Row{"NVIDIA RTX PRO 4000 Blackwell", Tier::Quality, "sm120"},
      Row{"NVIDIA RTX PRO 2000 Blackwell", Tier::Normal, "sm120"},
      Row{"NVIDIA RTX PRO 5000 Blackwell Generation Laptop GPU", Tier::Quality, "sm120"},
      Row{"NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU", Tier::Fast, "sm120"},
  };
  for (const Row& row : kRows) {
    INFO(row.name);
    const TierEstimate estimate = of(row.name, GpuVendor::Nvidia, 8, true);
    CHECK(estimate.matched);
    CHECK(estimate.tier == row.tier);
    CHECK(cuda_arch_from_name(row.name) == row.arch);
  }
}

TEST_CASE("an unknown card receives an estimate from its facts", "[gpu_tier]") {
  kirari::app::play::FrenchUi french;
  const TierEstimate rtx = of("NVIDIA GeForce RTX 9999", GpuVendor::Nvidia, 32, true);
  CHECK_FALSE(rtx.matched);
  CHECK(rtx.tier == Tier::Quality);
  CHECK(of("NVIDIA Future 1", GpuVendor::Nvidia, 8, true).tier == Tier::Normal);
  CHECK(of("Mystery GPU", GpuVendor::Other, 8).tier == Tier::Fast);
  CHECK(of("Mystery GPU", GpuVendor::Other, 1).tier == Tier::Economy);
}

TEST_CASE("a more precise rule goes before a more general one", "[gpu_tier]") {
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

TEST_CASE("an invalid gpu_tiers.toml is refused", "[gpu_tier]") {
  kirari::app::play::FrenchUi french;
  CHECK_FALSE(parse_tier_table("rules = ["));
  CHECK_FALSE(parse_tier_table("version = 1"));
  CHECK_FALSE(parse_tier_table(R"(rules = [ { vendor = "matrox", contains = ["x"], tier = 1 } ])"));
  CHECK_FALSE(parse_tier_table(R"(rules = [ { vendor = "amd", contains = ["x"], tier = 9 } ])"));
  CHECK_FALSE(parse_tier_table(R"(rules = [ { vendor = "amd", contains = [], tier = 1 } ])"));
}

TEST_CASE("the tier names", "[gpu_tier]") {
  kirari::app::play::FrenchUi french;
  CHECK(tier_label(Tier::Economy) == "Économe");
  CHECK(tier_label(Tier::Ultra) == "Ultra");
  // The menu's names: Tier::Quality is the Quality tier, Tier::Fast the Fast tier.
  CHECK(tier_label(Tier::Quality) == "Qualité");
  CHECK(tier_label(Tier::Fast) == "Rapide");
}

namespace kirari::app::play {
namespace {

TEST_CASE("NVIDIA generations: one line per generation", "[app][gpu_tier]") {
  for (const std::string_view arch : {"sm75", "sm80", "sm86", "sm87", "sm89", "sm90", "sm100", "sm120"}) {
    REQUIRE(generation_of_arch(arch));
    CHECK(std::ranges::find(generation_of_arch(arch)->archs, arch) != generation_of_arch(arch)->archs.end());
  }
  CHECK(generation_of_arch("sm120")->span_native);
  CHECK(generation_of_arch("sm86")->span_native);
  CHECK(generation_of_arch("sm75")->span_native);
  CHECK_FALSE(generation_of_arch("sm90")->span_native);
  CHECK_FALSE(generation_of_arch("sm80")->span_native);
  CHECK_FALSE(generation_of_arch("sm100")->span_native);
  CHECK_FALSE(generation_of_arch("sm61"));
}

TEST_CASE("F37-04: the level summary gives the working resolution Auto takes on this display",
          "[app][gpu_tier]") {
  const PlaySettings every;
  CHECK(tier_summary(Tier::Fast, 1080, every, true).find("480p") != std::string::npos);
  CHECK(tier_summary(Tier::Normal, 1080, every, true).find("540p") != std::string::npos);
  CHECK(tier_summary(Tier::Normal, 2160, every, true)
            .find(resolution_text(level_work_height(Tier::Normal, 2160))) != std::string::npos);
}

TEST_CASE("The level summary only names what Auto plays with the choices made", "[app][gpu_tier]") {
  PlaySettings chosen;
  CHECK(tier_summary(Tier::Fast, 1080, chosen, true) ==
        "Auto plays: HDR grade, upscaling from 480p, interpolation up to the display refresh rate.");
  // An SDR screen does not get the grade, whatever its box says.
  CHECK_FALSE(tier_summary(Tier::Fast, 1080, chosen, false).contains("HDR"));
  chosen.temporal_fix = TemporalFix::Normal;
  CHECK(tier_summary(Tier::Quality, 1080, chosen, false).contains("temporal stabilization"));
  chosen.auto_smoother = false;
  CHECK_FALSE(tier_summary(Tier::Quality, 1080, chosen, false).contains("interpolation"));
  chosen.auto_sharper = false;
  chosen.temporal_fix = TemporalFix::Off;
  CHECK(tier_summary(Tier::Quality, 1080, chosen, false).empty());
  // At the Economy level, Auto plays neither stage, ticked or not.
  CHECK(tier_summary(Tier::Economy, 1080, PlaySettings{}, false) ==
        "Upscaling and interpolation stay off: the card keeps up with any video.");
  CHECK(tier_summary(Tier::Economy, 1080, PlaySettings{}, true).starts_with("Auto plays: HDR grade. "));
}

}  // namespace
}  // namespace kirari::app::play

TEST_CASE("with several cards the RTX renders, unless a discrete one is stronger", "[gpu_tier]") {
  const GpuFacts uhd{.name = "Intel(R) UHD Graphics 770", .vendor = GpuVendor::Intel, .integrated = true};
  const GpuFacts rtx3050{.name = "NVIDIA GeForce RTX 3050", .vendor = GpuVendor::Nvidia};
  const GpuFacts rtx4070{.name = "NVIDIA GeForce RTX 4070", .vendor = GpuVendor::Nvidia};
  const GpuFacts rx9070{.name = "AMD Radeon RX 9070 XT", .vendor = GpuVendor::Amd};
  const GpuFacts rx6600{.name = "AMD Radeon RX 6600", .vendor = GpuVendor::Amd};
  const GpuFacts gtx{.name = "NVIDIA GeForce GTX 1660", .vendor = GpuVendor::Nvidia};
  const auto chosen = [](std::vector<GpuFacts> cards) { return preferred_card(cards); };
  // A laptop, whichever comes first: the system often gives the iGPU.
  CHECK(chosen({uhd, rtx4070}) == rtx4070.name);
  CHECK(chosen({rtx4070, uhd}) == rtx4070.name);
  // An old RTX kept for encoding does not take over a card of a higher tier.
  CHECK(chosen({rx9070, rtx3050}) == rx9070.name);
  CHECK(chosen({rtx3050, rx9070}) == rx9070.name);
  CHECK(chosen({rx6600, rtx3050}) == rtx3050.name);  // the same tier: CUDA decides
  CHECK(chosen({rx6600, rtx4070}) == rtx4070.name);
  CHECK(chosen({rtx3050, rtx4070}) == rtx4070.name);
  // Left to libplacebo: a single card, or no RTX.
  CHECK(chosen({rtx4070}).empty());
  CHECK(chosen({uhd, rx9070}).empty());
  CHECK(chosen({gtx, rx6600}).empty());
}
