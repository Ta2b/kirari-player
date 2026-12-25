// Pure rules of the chain plan (src/chain/plan), linked without the player: HDR output, the interpolation
// factor, the SPAN-only height of a source that is not interpolated, the tier for the engine, the working
// size without upscaling and its 4K bound, the calibrated Auto on an Economy card, the Auto tastes in the
// menu.
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include <catch2/catch_test_macros.hpp>

#include "chain/plan/auto_config.h"
#include "chain/plan/factor.h"
#include "chain/plan/gpu_facts.h"
#include "chain/plan/gpu_tier.h"
#include "chain/plan/hdr_output.h"
#include "chain/plan/model_choice.h"
#include "chain/plan/source_fit.h"
#include "chain/plan/work_size.h"

using namespace kirari;
using namespace kirari::app::play;

TEST_CASE("plan: HDR output Auto, On and Off", "[chain_plan]") {
  CHECK(hdr_wanted(HdrMode::On, false, 300.0));  // On takes HDR below the Auto threshold
  CHECK_FALSE(hdr_wanted(HdrMode::Auto, false, 300.0));
  CHECK(hdr_wanted(HdrMode::Auto, false, 400.0));
  CHECK_FALSE(hdr_wanted(HdrMode::Auto, true, 1000.0));  // --sdr
  CHECK_FALSE(hdr_wanted(HdrMode::Off, false, 1000.0));
  CHECK_FALSE(hdr_wanted(HdrMode::On, false, std::nullopt));
  CHECK(system_hdr(kMinHdrPeakNits));
  CHECK_FALSE(system_hdr(std::nullopt));
  CHECK(auto_peak_nits(150.0) == 200);  // the automatic peak's floor
  CHECK(auto_peak_nits(std::nullopt) == 1000);
}

TEST_CASE("plan: interpolation factors, whole or half", "[chain_plan]") {
  CHECK(parse_factor("2,5") == Factor{.num = 5, .den = 2});
  CHECK(parse_factor("2.5") == Factor{.num = 5, .den = 2});
  CHECK(parse_factor("3") == Factor{.num = 3, .den = 1});
  CHECK_FALSE(parse_factor("10,5"));
  CHECK_FALSE(parse_factor("2,4"));
  CHECK_FALSE(parse_factor("x"));
}

TEST_CASE("plan: anime frame rates only are interpolated", "[chain_plan]") {
  CHECK(anime_rate(23.976));
  CHECK(anime_rate(25.0));
  CHECK(anime_rate(25.17));  // an episode that mixes 23.976 and 29.97
  CHECK_FALSE(anime_rate(59.94));
  CHECK(anime_rate(0.0));  // unknown: nothing changes
}

TEST_CASE("plan: a variable 24/30 fps source is interpolated in Auto", "[chain_plan]") {
  ChainSettings quality;
  quality.preset = Preset::Quality;
  Machine cuda{.tier = Tier::Quality, .display_height = 1080, .display_hz = 144.0};
  cuda.on_cuda = true;
  CHECK(apply_preset(quality, cuda, {.width = 1920, .height = 1080, .fps = 25.17}).rife_factor == 5);
  CHECK(apply_preset(quality, cuda, {.width = 1920, .height = 1080, .fps = 50.0}).rife_factor == 0);
}

TEST_CASE("plan: a 50 fps source keeps the height SPAN alone holds", "[chain_plan]") {
  ChainSettings quality;
  quality.preset = Preset::Quality;
  const core::SourceInfo pal50{.width = 1920, .height = 1080, .fps = 50.0};
  Machine cuda{.tier = Tier::Quality, .display_height = 1440, .display_hz = 144.0};
  cuda.on_cuda = true;
  CHECK(apply_preset(quality, cuda, pal50).work_height == 1080);
  // Calibrated: SPAN alone under the same rule as the estimate, never above the measured height (F09-02).
  // Before, the whole chain held at 24 fps bounded SPAN alone: 720, below the estimate.
  Machine calibrated = cuda;
  calibrated.calibrated = CalibratedChain{.span = true, .rife = true, .height = 1080};
  ChainSettings automatic;
  CHECK(apply_preset(automatic, calibrated, pal50).work_height == 1080);
  calibrated.calibrated->height = 720;
  CHECK(apply_preset(automatic, calibrated, pal50).work_height == 720);
}

TEST_CASE("plan: a source between two steps is not reduced when a taller one is kept whole", "[chain_plan]") {
  const ChainSettings automatic;
  const double fps = 60000.0 / 1001.0;
  Machine cuda{.tier = Tier::Quality, .display_height = 2160, .display_hz = 144.0};
  cuda.on_cuda = true;
  for (const auto& [width, height] :
       {std::pair{1920, 1078}, std::pair{1920, 1036}, std::pair{1920, 800}, std::pair{1280, 718}}) {
    CAPTURE(width, height);
    CHECK(apply_preset(automatic, cuda, {.width = width, .height = height, .fps = fps}).work_height ==
          height);
  }
  CHECK(apply_preset(automatic, cuda, {.width = 720, .height = 576, .fps = 50.0}).work_height == 576);
  // Without matrix units, the level's 1080 lines at 24 fps are worth 763 at 59.94: a source under that is
  // whole, one above goes down to the step below.
  Machine plain = cuda;
  plain.on_cuda = false;
  plain.matrices = false;
  CHECK(apply_preset(automatic, plain, {.width = 1280, .height = 720, .fps = fps}).work_height == 720);
  CHECK(apply_preset(automatic, plain, {.width = 1280, .height = 718, .fps = fps}).work_height == 718);
  CHECK(apply_preset(automatic, plain, {.width = 1920, .height = 800, .fps = fps}).work_height == 720);
  // The same under a calibration that held 1080 lines at 24 fps.
  plain.calibrated = CalibratedChain{.span = true, .rife = true, .height = 1080};
  CHECK(apply_preset(automatic, plain, {.width = 1000, .height = 750, .fps = fps}).work_height == 750);
  CHECK(apply_preset(automatic, plain, {.width = 1920, .height = 800, .fps = fps}).work_height == 720);
}

TEST_CASE("plan: the working height does not drop at the edge of the anime rates", "[chain_plan]") {
  const ChainSettings automatic;
  const Machine machine{.tier = Tier::Quality, .display_height = 1080, .display_hz = 144.0};
  for (const double fps : {30.0, 30.05, 30.14}) {
    CAPTURE(fps);
    REQUIRE(anime_rate(fps));
    CHECK(apply_preset(automatic, machine, {.width = 1920, .height = 1080, .fps = fps}).work_height == 1080);
  }
}

namespace {

// The machine the player builds (player_machine.cpp: machine_playing): the tier for the engine that plays,
// and whether it was lowered for Vulkan.
Machine playing_on(const GpuFacts& gpu, bool on_cuda) {
  Machine machine{.tier = estimate_for_engine(gpu, on_cuda), .display_height = 1440, .display_hz = 144.0};
  machine.on_cuda = on_cuda;
  machine.vulkan_lowered = lowered_under_vulkan(estimate_tier(gpu));
  return machine;
}

}  // namespace

TEST_CASE("plan: an RTX under Vulkan keeps the height SPAN alone holds (F09-01)", "[chain_plan]") {
  // estimate_for_engine already lowers an RTX by one tier under Vulkan: the Vulkan time is not counted again.
  const core::SourceInfo source{.width = 1920, .height = 1080, .fps = 60000.0 / 1001.0};
  const ChainSettings automatic;
  const GpuFacts rtx4090{.name = "NVIDIA GeForce RTX 4090",
                         .vendor = GpuVendor::Nvidia,
                         .vram_bytes = std::uint64_t{24} << 30U,
                         .tensor_cores = true};
  CHECK(apply_preset(automatic, playing_on(rtx4090, false), source).work_height == 1080);  // before: 720
  CHECK(apply_preset(automatic, playing_on(rtx4090, true), source).work_height == 1080);
  const GpuFacts rtx4070ti{.name = "NVIDIA GeForce RTX 4070 Ti",
                           .vendor = GpuVendor::Nvidia,
                           .vram_bytes = std::uint64_t{12} << 30U,
                           .tensor_cores = true};
  CHECK(apply_preset(automatic, playing_on(rtx4070ti, false), source).work_height == 720);  // before: 540
  // An AMD card is ranked on its own throughput: the Vulkan time is its own, nothing changes.
  const GpuFacts amd{.name = "AMD Radeon RX 7900 XTX (RADV NAVI31)",
                     .vendor = GpuVendor::Amd,
                     .vram_bytes = std::uint64_t{24} << 30U,
                     .wmma = true};
  REQUIRE_FALSE(lowered_under_vulkan(estimate_tier(amd)));
}

TEST_CASE("plan: Auto does not ask a source outside the anime rates to be interpolated (F09-03)",
          "[chain_plan]") {
  const ChainSettings automatic;
  const Machine machine{.tier = Tier::Quality, .display_height = 1080, .display_hz = 144.0};
  const ChainSettings sixty = apply_preset(automatic, machine, {.width = 1920, .height = 1080, .fps = 60.0});
  CHECK_FALSE(sixty.rife_auto);
  CHECK(sixty.rife_factor == 0);
  CHECK_FALSE(motion_off_for_rate(sixty, 60.0));  // no notice at opening
  const ChainSettings gif = apply_preset(automatic, machine, {.width = 640, .height = 480, .fps = 15.0});
  CHECK(gif.rife_factor == 0);
  const ChainSettings anime =
      apply_preset(automatic, machine, {.width = 1920, .height = 1080, .fps = 23.976});
  CHECK(anime.rife_factor >= 2);
}

TEST_CASE("plan: a display move that keeps the same chain does not reopen it (F09-04)", "[chain_plan]") {
  // 60 Hz to 144 Hz: a 60 fps source is never interpolated, Economy never interpolates.
  const auto to_144hz = [](Tier tier, double hz, double fps) {
    const Machine opened{.tier = tier, .display_height = 1080, .display_hz = hz};
    Machine now = opened;
    now.display_hz = 144.0;
    return display_moves_chain({}, {.machine = opened, .source = {.fps = fps}}, now);
  };
  CHECK_FALSE(to_144hz(Tier::Quality, 60.0, 60.0));
  CHECK_FALSE(to_144hz(Tier::Economy, 30.0, 23.976));
  // An anime source from ×1 to ×2 or more on an interpolating level: reopened.
  CHECK(to_144hz(Tier::Normal, 24.0, 23.976));
}

TEST_CASE("plan: a level without a working height does not reopen on another display", "[chain_plan]") {
  const core::SourceInfo source{.width = 1920, .height = 1080, .fps = 24000.0 / 1001.0};
  const auto to_1440p = [&](Tier tier, const ChainSettings& settings) {
    const Machine opened{.tier = tier, .display_height = 1080, .display_hz = 60.0};
    Machine now = opened;
    now.display_height = 1440;
    return display_moves_chain(settings, {.machine = opened, .source = source}, now);
  };
  ChainSettings settings;
  REQUIRE(to_1440p(Tier::Normal, settings));  // 540 then 720 lines
  CHECK_FALSE(to_1440p(Tier::Economy, settings));
  settings.auto_sharper = false;
  CHECK_FALSE(to_1440p(Tier::Normal, settings));
  settings.preset = Preset::Economy;
  CHECK_FALSE(to_1440p(Tier::Normal, settings));
}

TEST_CASE("plan: a calibrated Economy card reopens when the display starts to show interpolation",
          "[chain_plan]") {
  const core::SourceInfo source{.width = 1920, .height = 1080, .fps = 30000.0 / 1001.0};
  const PresetFit slow{.preset = Preset::Auto,
                       .machine = {.tier = Tier::Economy,
                                   .display_height = 1080,
                                   .display_hz = 50.0,
                                   .calibrated = CalibratedChain{.span = false, .rife = true}},
                       .source = source};
  Machine fast = slow.machine;
  fast.display_hz = 120.0;
  const ChainSettings automatic;
  REQUIRE(apply_preset(automatic, slow.machine, source).rife_factor == 0);
  REQUIRE(apply_preset(automatic, fast, source).rife_factor == 4);
  CHECK(display_moves_chain(automatic, slow, fast));
}

TEST_CASE("plan: a display with another calibration reopens the Auto chain it changes", "[chain_plan]") {
  // One card, two displays measured apart: 1080p at 144 Hz holds SPAN at 1080p and RIFE, 4K at 60 Hz holds
  // SPAN at 720p without RIFE. At Quality the level's height is the same on both, and both are at ×2 or more.
  const core::SourceInfo source{.width = 1920, .height = 1080, .fps = 24000.0 / 1001.0};
  const PresetFit desk{.preset = Preset::Auto,
                       .machine = {.tier = Tier::Quality,
                                   .display_height = 1080,
                                   .display_hz = 144.0,
                                   .calibrated = CalibratedChain{.span = true, .rife = true, .height = 1080}},
                       .source = source};
  Machine tv = desk.machine;
  tv.display_height = 2160;
  tv.display_hz = 60.0;
  tv.calibrated = CalibratedChain{.span = true, .rife = false, .height = 720};
  const ChainSettings automatic;
  PresetFit estimated = desk;
  estimated.machine.calibrated.reset();
  Machine estimated_tv = tv;
  estimated_tv.calibrated.reset();
  REQUIRE_FALSE(display_moves_chain(automatic, estimated, estimated_tv));
  CHECK(display_moves_chain(automatic, desk, tv));
  CHECK(display_moves_chain(automatic, {.machine = tv, .source = source}, desk.machine));

  // A display never measured plays the estimate: here RIFE, which the television did not hold.
  Machine unmeasured = tv;
  unmeasured.calibrated.reset();
  CHECK(display_moves_chain(automatic, {.machine = tv, .source = source}, unmeasured));

  // Only the multiplier differs: Auto follows the display without reopening.
  Machine slower = desk.machine;
  slower.display_hz = 60.0;
  slower.calibrated->rife_model = kLightRifeModel;  // the one an empty name stands for
  CHECK_FALSE(display_moves_chain(automatic, desk, slower));
  slower.calibrated->height = 720;
  CHECK(display_moves_chain(automatic, desk, slower));

  // Two profiles that give this source the same chain.
  Machine alike = desk.machine;
  alike.calibrated->height = 720;
  const core::SourceInfo small{.width = 1280, .height = 720, .fps = source.fps};
  CHECK_FALSE(display_moves_chain(automatic, {.machine = desk.machine, .source = small}, alike));

  // The profile is Auto's: the other presets and Custom do not follow it.
  for (const Preset preset : {Preset::Quality, Preset::Custom}) {
    ChainSettings chosen;
    chosen.preset = preset;
    CHECK_FALSE(display_moves_chain(chosen, desk, tv));
  }
  // A display that says nothing (turned off, waking up) moves nothing.
  Machine asleep = tv;
  asleep.display_height = 0;
  CHECK_FALSE(display_moves_chain(automatic, desk, asleep));
}

TEST_CASE("plan: without Restore line art, the Source height keeps a tall source as is (F09-05)",
          "[chain_plan]") {
  CHECK_FALSE(span_runs(true, false, 1440, 0));
  CHECK(chain_work_size(true, false, 2560, 1440, 0) == WorkSize{2560, 1440});
  // With Restore line art, downscaled to half of 4K then doubled, as before.
  CHECK(span_runs(true, true, 1440, 0));
  CHECK(chain_work_size(true, true, 2560, 1440, 0) == WorkSize{1920, 1080});
  // A source within half of 4K: SPAN runs either way.
  CHECK(span_runs(true, false, 1080, 0));
}

TEST_CASE("plan: without SPAN the working size stays within 4K (F09-06)", "[chain_plan]") {
  CHECK(chain_work_size(false, true, 7680, 4320, 0) == WorkSize{3840, 2160});
  CHECK(chain_work_size(false, true, 3840, 2160, 0) == WorkSize{3840, 2160});
  const WorkSize wide = chain_work_size(false, true, 10240, 4320, 0);
  CHECK(wide.width <= kMaxOutputWidth);
  CHECK(wide.height <= kMaxOutputHeight);
}

TEST_CASE("plan: matrix units of an RDNA3 card that RADV names by its GFX number (F09-08)", "[chain_plan]") {
  CHECK(amd_matrix_cores("AMD Radeon RX 7900 XTX (RADV NAVI31)"));
  CHECK(amd_matrix_cores("AMD Radeon RX 7900 XTX (RADV GFX1100)"));
  CHECK_FALSE(amd_matrix_cores("AMD Radeon 780M (RADV GFX1103_R1)"));  // Phoenix stays without
  CHECK_FALSE(amd_matrix_cores("AMD Radeon RX 6800 XT (RADV NAVI21)"));
}

TEST_CASE("plan: a tier table flag of another type is refused (F09-09)", "[chain_plan]") {
  CHECK(parse_tier_table(
      R"(rules = [{ vendor = "nvidia", contains = ["gtx 1080"], tier = 1, vulkan = true }])"));
  CHECK_FALSE(parse_tier_table(
      R"(rules = [{ vendor = "nvidia", contains = ["gtx 1080"], tier = 1, vulkan = "true" }])"));
  CHECK_FALSE(
      parse_tier_table(R"(rules = [{ vendor = "amd", contains = ["780m"], tier = 0, integrated = 1 }])"));
}

namespace {

constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;

}  // namespace

TEST_CASE("plan: the Vulkan rows of NVIDIA cards are not lowered under Vulkan (E58-01)", "[chain_plan]") {
  const GpuFacts gtx{
      .name = "NVIDIA GeForce GTX 1080 Ti", .vendor = GpuVendor::Nvidia, .vram_bytes = 11 * kGiB};
  CHECK(estimate_tier(gtx).tier == Tier::Fast);
  CHECK(estimate_for_engine(gtx, false) == Tier::Fast);
  CHECK(estimate_for_engine(gtx, true) == Tier::Fast);
  const GpuFacts titan{.name = "NVIDIA TITAN Xp", .vendor = GpuVendor::Nvidia, .vram_bytes = 12 * kGiB};
  CHECK(estimate_for_engine(titan, false) == Tier::Fast);
  // A row ranked by its CUDA throughput goes one tier lower under Vulkan, down to Fast: Economy would turn
  // off the upscaling and the interpolation the GTX 1080 Ti keeps there.
  const GpuFacts rtx4070ti{.name = "NVIDIA GeForce RTX 4070 Ti",
                           .vendor = GpuVendor::Nvidia,
                           .vram_bytes = 12 * kGiB,
                           .tensor_cores = true};
  CHECK(estimate_for_engine(rtx4070ti, true) == Tier::Quality);
  CHECK(estimate_for_engine(rtx4070ti, false) == Tier::Normal);
  const GpuFacts rtx{.name = "NVIDIA GeForce RTX 3060",
                     .vendor = GpuVendor::Nvidia,
                     .vram_bytes = 12 * kGiB,
                     .tensor_cores = true};
  CHECK(estimate_for_engine(rtx, true) == Tier::Fast);
  CHECK(estimate_for_engine(rtx, false) == Tier::Fast);
  // An unknown NVIDIA card: lowered when its estimate comes from its Tensor cores, not otherwise.
  const GpuFacts unknown_rtx{.name = "NVIDIA GeForce RTX 9090",
                             .vendor = GpuVendor::Nvidia,
                             .vram_bytes = 16 * kGiB,
                             .tensor_cores = true};
  CHECK(estimate_tier(TierTable{}, unknown_rtx).cuda_ranked);
  CHECK(estimate_for_engine(TierTable{}, unknown_rtx, false) == Tier::Normal);
  const GpuFacts unknown_gtx{
      .name = "NVIDIA GeForce GTX 9090", .vendor = GpuVendor::Nvidia, .vram_bytes = 8 * kGiB};
  CHECK(estimate_for_engine(TierTable{}, unknown_gtx, false) == Tier::Fast);
  // AMD and Intel are left as they are.
  const GpuFacts amd{
      .name = "AMD Radeon RX 7900 XTX", .vendor = GpuVendor::Amd, .vram_bytes = 24 * kGiB, .wmma = true};
  CHECK(estimate_for_engine(amd, false) == estimate_tier(amd).tier);
}

TEST_CASE("plan: an RTX ranked Fast keeps upscaling and interpolation under Vulkan", "[chain_plan]") {
  const GpuFacts rtx4060{.name = "NVIDIA GeForce RTX 4060",
                         .vendor = GpuVendor::Nvidia,
                         .vram_bytes = 8 * kGiB,
                         .tensor_cores = true};
  const Machine vulkan = playing_on(rtx4060, false);
  const ChainSettings automatic;
  const ChainSettings out =
      apply_preset(automatic, vulkan, {.width = 1920, .height = 1080, .fps = 24000.0 / 1001.0});
  CHECK(out.upscale);
  CHECK(out.rife_factor >= 2);
  // Not lowered, it pays Vulkan's time for SPAN alone at 60 fps, unlike a card lowered to the same tier.
  const core::SourceInfo sixty{.width = 1920, .height = 1080, .fps = 60000.0 / 1001.0};
  CHECK(apply_preset(automatic, vulkan, sixty).work_height == 480);
  CHECK(apply_preset(automatic, playing_on(rtx4060, true), sixty).work_height == 540);
}

TEST_CASE("plan: a discrete card whose VRAM is unread is not taken for an iGPU (E09-09)", "[chain_plan]") {
  const GpuFacts amd{.name = "AMD Radeon Unknown", .vendor = GpuVendor::Amd, .vram_bytes = 0};
  const TierEstimate estimate = estimate_tier(TierTable{}, amd);
  CHECK_FALSE(estimate.integrated);
  CHECK(estimate.tier == Tier::Fast);
  const GpuFacts small{.name = "AMD Radeon Unknown", .vendor = GpuVendor::Amd, .vram_bytes = kGiB / 2};
  CHECK(estimate_tier(TierTable{}, small).tier == Tier::Economy);
}

TEST_CASE("plan: without upscaling the source keeps its size, or takes the one asked for (E09-02)",
          "[chain_plan]") {
  // The menu's "Upscaling: Off" under Auto Normal (540p) leaves Custom at the source's size.
  ChainSettings off;
  off.preset = Preset::Custom;
  off.upscale = false;
  off.work_height = 540;
  CHECK(chain_work_size(off, 1920, 1080) == WorkSize{1920, 1080});
  // A height of its own, never enlarged, whatever "Restore line art" says.
  for (const bool restore_lines : {false, true}) {
    off.restore_lines = restore_lines;
    off.work_height_off = 720;
    CHECK_FALSE(span_runs(off, 1080));
    CHECK(chain_work_size(off, 1920, 1080) == WorkSize{1280, 720});
    CHECK(chain_work_size(off, 3840, 2160) == WorkSize{1280, 720});
    CHECK(chain_work_size(off, 7680, 4320) == WorkSize{1280, 720});
    CHECK(chain_work_size(off, 854, 480) == WorkSize{854, 480});
  }
  // A height beyond 4K stays within it.
  off.work_height_off = 4320;
  CHECK(chain_work_size(off, 7680, 4320) == WorkSize{3840, 2160});
  // Upscaling on again: its own height, reduced then doubled.
  off.upscale = true;
  CHECK(chain_work_size(off, 1920, 1080) == WorkSize{960, 540});
}

TEST_CASE("plan: an Economy card calibrated with RIFE alone interpolates (E09-01)", "[chain_plan]") {
  const core::SourceInfo source{.width = 1920, .height = 1080, .fps = 23.976};
  Machine machine{.tier = Tier::Economy, .display_height = 1080, .display_hz = 60.0};
  machine.calibrated = CalibratedChain{.span = false, .rife = true};
  const ChainSettings automatic;
  REQUIRE(covers(*machine.calibrated, automatic));
  const ChainSettings out = apply_preset(automatic, machine, source);
  CHECK(out.rife_auto);
  CHECK(out.rife_factor == 2);
  CHECK_FALSE(out.upscale);
  CHECK(chain_work_size(out, source.width, source.height) == WorkSize{1920, 1080});
  // The same card without a calibration plays Economy: neither SPAN nor RIFE.
  machine.calibrated.reset();
  const ChainSettings economy = apply_preset(automatic, machine, source);
  CHECK_FALSE(economy.upscale);
  CHECK(economy.rife_factor == 0);
  // SPAN alone wanted under a calibration that kept RIFE alone: not covered, Economy's estimate.
  machine.calibrated = CalibratedChain{.span = false, .rife = true};
  ChainSettings sharper_only;
  sharper_only.auto_smoother = false;
  const ChainSettings bounded = apply_preset(sharper_only, machine, source);
  CHECK_FALSE(bounded.upscale);
  CHECK(bounded.rife_factor == 0);
}

TEST_CASE("plan: a level where the Auto tastes change nothing says so", "[chain_plan]") {
  const core::SourceInfo source{.width = 1920, .height = 1080, .fps = 23.976};
  // Does Auto upscale or interpolate under one of the tastes?
  const auto plays_a_stage = [&](const Machine& machine) {
    for (const bool sharper : {true, false}) {
      for (const bool smoother : {true, false}) {
        ChainSettings settings;
        settings.auto_sharper = sharper;
        settings.auto_smoother = smoother;
        const ChainSettings out = apply_preset(settings, machine, source);
        if (out.upscale || out.rife_factor > 0) return true;
      }
    }
    return false;
  };
  for (int level = 0; level < kTierCount; ++level) {
    CAPTURE(level);
    Machine machine{.tier = static_cast<Tier>(level), .display_height = 1080, .display_hz = 144.0};
    CHECK(auto_plays_source(machine) == !plays_a_stage(machine));
    CHECK(auto_plays_source(machine) == (level == 0));
    // A calibration that held a stage gives the tastes their effect back.
    for (const auto& [span, rife] : {std::pair{true, true}, std::pair{true, false}, std::pair{false, true}}) {
      machine.calibrated = CalibratedChain{.span = span, .rife = rife, .height = span ? 720 : 0};
      CHECK_FALSE(auto_plays_source(machine));
      CHECK(plays_a_stage(machine));
    }
  }
}

TEST_CASE("plan: the Auto tastes keep the Auto preset (E36-01)", "[chain_plan]") {
  const core::SourceInfo source{.width = 1920, .height = 1080, .fps = 23.976};
  const Machine machine{.tier = Tier::Normal, .display_height = 1080, .display_hz = 60.0};
  const ChainSettings before = apply_preset(ChainSettings{}, machine, source);
  REQUIRE(before.preset == Preset::Auto);
  // Unticking "Auto: sharper picture" rebuilds the chain (with_preset_chain): still Auto.
  ChainSettings unticked = before;
  unticked.auto_sharper = false;
  unticked = apply_preset(unticked, machine, source);
  REQUIRE(preset_chain_differs(before, unticked));
  CHECK(preset_after_edit(before, unticked) == Preset::Auto);
  ChainSettings smoother = before;
  smoother.auto_smoother = false;
  smoother = apply_preset(smoother, machine, source);
  CHECK(preset_after_edit(before, smoother) == Preset::Auto);
  // A chain setting by hand: Custom.
  ChainSettings by_hand = before;
  by_hand.upscale = false;
  CHECK(preset_after_edit(before, by_hand) == Preset::Custom);
  // Another preset chosen, or nothing changed: kept.
  ChainSettings quality = before;
  quality.preset = Preset::Quality;
  quality.upscale = false;
  CHECK(preset_after_edit(before, quality) == Preset::Quality);
  CHECK(preset_after_edit(before, before) == Preset::Auto);
}

TEST_CASE("plan: Custom keeps nothing that a preset fitted to the open source", "[chain_plan]") {
  const core::SourceInfo episode{.width = 1920, .height = 1080, .fps = 23.976};
  const Machine machine{.tier = Tier::Quality, .display_height = 1440, .display_hz = 144.0, .on_cuda = true};
  const auto edited = [&](Preset preset, const core::SourceInfo& source, const auto& edit) {
    ChainSettings settings;
    settings.preset = preset;
    const ChainSettings before = apply_preset(settings, machine, source);
    ChainSettings after = before;
    edit(after);
    after.preset = preset_after_edit(before, after);
    REQUIRE(after.preset == Preset::Custom);
    // The next episode opens with what is kept: Custom, nothing derives it again.
    return apply_preset(without_source_fit(after, {preset, machine, source}), machine, episode);
  };
  const auto model = [](ChainSettings& s) { s.model = std::string(kSpanCatalogue[0]); };
  // A DVD, then its model changed: the next 1080p episode is not reduced to 480 lines.
  const core::SourceInfo dvd{.width = 720, .height = 480, .fps = 23.976};
  for (const Preset preset : {Preset::Auto, Preset::Quality, Preset::Ultra}) {
    const ChainSettings kept = edited(preset, dvd, model);
    CHECK(kept.model == kSpanCatalogue[0]);
    CHECK(kept.work_height == 1080);
    CHECK(kept.rife_auto);
  }
  // A 59.94 fps clip: the next episode is interpolated.
  const core::SourceInfo clip{.width = 1920, .height = 1080, .fps = 60000.0 / 1001.0};
  const ChainSettings after_clip = edited(Preset::Auto, clip, model);
  CHECK(after_clip.rife_auto);
  CHECK(after_clip.rife_factor >= 2);
  // What the edit itself chose stays, next to what the preset had fitted.
  const ChainSettings height = edited(Preset::Auto, dvd, [](ChainSettings& s) { s.work_height = 540; });
  CHECK(height.work_height == 540);
  const ChainSettings still = edited(Preset::Auto, dvd, [](ChainSettings& s) {
    s.rife_auto = false;
    s.rife_factor = 0;
  });
  CHECK(still.work_height == 1080);
  CHECK(still.rife_factor == 0);
  // Interpolation chosen off in Auto stays off, whatever the source.
  ChainSettings steady;
  steady.auto_smoother = false;
  const ChainSettings before = apply_preset(steady, machine, dvd);
  CHECK(without_source_fit(before, {Preset::Auto, machine, dvd}).rife_factor == 0);
  // A Custom chain that no preset derived is left alone.
  ChainSettings own;
  own.preset = Preset::Custom;
  own.work_height = 480;
  own.rife_auto = false;
  own.rife_factor = 0;
  CHECK(without_source_fit(own, {Preset::Custom, machine, dvd}) == own);
}

TEST_CASE("plan: SPAN never doubles beyond 4K, whatever the source", "[chain_plan]") {
  struct Source {
    int width;
    int height;
  };
  for (const auto [width, height] :
       {Source{3840, 2160}, Source{4096, 2160}, Source{3440, 1440}, Source{2560, 1440}, Source{7680, 4320},
        Source{1920, 1081}, Source{5120, 1440}, Source{1440, 1080}}) {
    for (const int work_height : {0, 720, 1080, 2160}) {
      CAPTURE(width, height, work_height);
      const WorkSize work = chain_work_size(true, true, width, height, work_height);
      CHECK(work.width * kSpanFactor <= kMaxOutputWidth);
      CHECK(work.height * kSpanFactor <= kMaxOutputHeight);
      if (work.height == height) continue;  // kept as is: already within half of 4K
      CHECK(work.width % 2 == 0);
      // The aspect ratio holds to the even rounding of the width.
      CHECK(std::abs(work.width - static_cast<double>(width) * work.height / height) <= 2.0);
    }
  }
  CHECK(span_height_cap(3840, 2160) == 1080);
  CHECK(span_height_cap(1920, 1081) == 1080);  // not one line above half of 4K
  CHECK(span_height_cap(1280, 719) == 1080);   // within half of 4K: no cut, even for an odd height
}
