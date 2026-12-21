// Pure rules of the chain plan (src/chain/plan), linked without the player: HDR output, the interpolation
// factor, the SPAN-only height of a source that is not interpolated, the 4K bound of the working size.
#include <cmath>
#include <optional>

#include <catch2/catch_test_macros.hpp>

#include "chain/plan/auto_config.h"
#include "chain/plan/factor.h"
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
