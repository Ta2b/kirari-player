// Pure rules of the chain plan (src/chain/plan), linked without the player: HDR output, the interpolation
// factor, the SPAN-only height of a source that is not interpolated, the tier for the engine, the working
// size without upscaling and its 4K bound, the calibrated Auto on an Economy card, the Auto tastes in the
// menu.
#include <cmath>
#include <cstdint>
#include <optional>

#include <catch2/catch_test_macros.hpp>

#include "chain/plan/auto_config.h"
#include "chain/plan/factor.h"
#include "chain/plan/gpu_tier.h"
#include "chain/plan/hdr_output.h"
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
  CHECK_FALSE(anime_rate(24.5));
  CHECK_FALSE(anime_rate(59.94));
  CHECK(anime_rate(0.0));  // unknown: nothing changes
}

TEST_CASE("plan: a 50 fps source keeps the height SPAN alone holds", "[chain_plan]") {
  ChainSettings quality;
  quality.preset = Preset::Quality;
  const core::SourceInfo pal50{.width = 1920, .height = 1080, .fps = 50.0};
  Machine cuda{.tier = Tier::Quality, .display_height = 1440, .display_hz = 144.0};
  cuda.on_cuda = true;
  CHECK(apply_preset(quality, cuda, pal50).work_height == 1080);
  // Calibrated: the whole chain held at 24 fps bounds SPAN alone (not measured at 50 fps).
  Machine calibrated = cuda;
  calibrated.calibrated = CalibratedChain{.span = true, .rife = true, .height = 1080};
  ChainSettings automatic;
  CHECK(apply_preset(automatic, calibrated, pal50).work_height == 720);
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
  // A row ranked by its CUDA throughput goes one tier lower under Vulkan.
  const GpuFacts rtx{.name = "NVIDIA GeForce RTX 3060",
                     .vendor = GpuVendor::Nvidia,
                     .vram_bytes = 12 * kGiB,
                     .tensor_cores = true};
  CHECK(estimate_for_engine(rtx, true) == Tier::Fast);
  CHECK(estimate_for_engine(rtx, false) == Tier::Economy);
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

TEST_CASE("plan: a discrete card whose VRAM is unread is not taken for an iGPU (E09-09)", "[chain_plan]") {
  const GpuFacts amd{.name = "AMD Radeon Unknown", .vendor = GpuVendor::Amd, .vram_bytes = 0};
  const TierEstimate estimate = estimate_tier(TierTable{}, amd);
  CHECK_FALSE(estimate.integrated);
  CHECK(estimate.tier == Tier::Fast);
  const GpuFacts small{.name = "AMD Radeon Unknown", .vendor = GpuVendor::Amd, .vram_bytes = kGiB / 2};
  CHECK(estimate_tier(TierTable{}, small).tier == Tier::Economy);
}

TEST_CASE("plan: without upscaling the source keeps its size (E09-02)", "[chain_plan]") {
  CHECK(chain_work_size(false, true, 1920, 1080, 540) == WorkSize{1920, 1080});
  CHECK(chain_work_size(false, false, 1920, 1080, 720) == WorkSize{1920, 1080});
  CHECK(chain_work_size(false, true, 3840, 2160, 720) == WorkSize{3840, 2160});
  // With SPAN: reduced then doubled, as before.
  CHECK(chain_work_size(true, true, 1920, 1080, 540) == WorkSize{960, 540});
  // The menu's "Upscaling: Off" under Auto Normal (540p) leaves Custom at the source's size.
  ChainSettings off;
  off.preset = Preset::Custom;
  off.upscale = false;
  off.work_height = 540;
  CHECK(chain_work_size(off, 1920, 1080) == WorkSize{1920, 1080});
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
  CHECK(out.work_height == 0);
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
