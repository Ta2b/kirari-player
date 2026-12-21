// The flash limiter at ingestion (media/live_scenes.h): the scenes and gains of the images the chain analyzes
// while the pre-analysis has not passed.
#include "media/live_scenes.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "kernels/image.h"
#include "kernels/ref/frame_stats.h"
#include "kernels/spec/frame_stats.h"
#include "media/flash_cells.h"
#include "media/flash_guard.h"
#include "media/shot_cutter.h"

namespace {

using kirari::kernels::FrameStats;
using kirari::kernels::FrameTransfer;
using kirari::media::LiveScenes;

constexpr std::int64_t kFrameUs = 41'667;  // 24 fps

FrameStats gray(float code) {
  const auto counts =
      kirari::kernels::ref::frame_counts(kirari::kernels::RgbImage(64, 36, code), FrameTransfer::Sdr);
  REQUIRE(counts);
  return kirari::kernels::ref::frame_stats_of(*counts);
}

// Black and white at 4 Hz: one transition every eighth of a second.
bool white_at(std::int64_t pts_us) {
  return (pts_us / 125'000) % 2 == 1;
}

}  // namespace

TEST_CASE("live scenes: a repeated pts does not forget the flashes", "[live_scenes]") {
  // Every seventh image carries the timestamp of the one before it. It used to pass for a jump: the limiter,
  // the scenes and the gains started over, and the sequence was never dimmed.
  const FrameStats black = gray(0.0F);
  const FrameStats white = gray(1.0F);
  LiveScenes live;
  for (int i = 1; i < 72; ++i) {
    const std::int64_t pts = (i % 7 == 0 ? i - 1 : i) * kFrameUs;
    live.push(pts, white_at(i * kFrameUs) ? white : black);
  }
  const std::int64_t late = 70 * kFrameUs;
  REQUIRE(live.at(late));
  CHECK(live.at(late)->flashing);
  REQUIRE(live.dim_at(late));
  CHECK(live.dim_at(late)->gains.at(0) < 0.5F);
}

TEST_CASE("live scenes: a lost analysis inside a sequence keeps the dimming", "[live_scenes]") {
  // Three analyses lost in a row (a late GPU readback, 125 ms): their images used to be shown at full light
  // in the middle of a dimmed sequence.
  const FrameStats black = gray(0.0F);
  const FrameStats white = gray(1.0F);
  LiveScenes live;
  for (int i = 0; i < 72; ++i) {
    const std::int64_t pts = i * kFrameUs;
    if (i >= 48 && i < 51) {
      live.missed(pts);
      continue;
    }
    live.push(pts, white_at(pts) ? white : black);
  }
  REQUIRE(live.dim_at(47 * kFrameUs));
  for (int i = 48; i < 51; ++i) {
    CAPTURE(i);
    const auto dim = live.dim_at(i * kFrameUs);
    REQUIRE(dim);
    CHECK(dim->gains.at(0) <= live.dim_at(47 * kFrameUs)->gains.at(0) + 0.001F);
    REQUIRE(live.at(i * kFrameUs));
    CHECK(live.at(i * kFrameUs)->flashing);
  }
  // Between two of them as well.
  CHECK(live.dim_at((48 * kFrameUs) + 20'000));
}

TEST_CASE("live scenes: a dark SDR flash is measured with IRIS's sRGB curve, like the pre-analysis",
          "[live_scenes]") {
  // Codes 0.10 and 0.32 at 5 Hz: 2.0 and 17.0 cd/m² under the sRGB curve (difference 14.9, over the
  // threshold), 0.8 and 13.2 under a 2.4 gamma (12.4, under it). The pre-analysis already used the sRGB
  // curve; the zones of the ingestion did not, and missed the flash on a first viewing.
  const FrameStats dark = gray(0.10F);
  const FrameStats light = gray(0.32F);
  LiveScenes live;
  bool flashing = false;
  for (int i = 0; i < 48; ++i) {
    const std::int64_t pts = i * kFrameUs;
    live.push(pts, (pts / 100'000) % 2 == 1 ? light : dark);
    flashing = live.at(pts)->flashing || flashing;
  }
  CHECK(flashing);
}

TEST_CASE("live scenes: the zones of a flat SDR frame have the light of the pre-analysis cells",
          "[live_scenes]") {
  namespace fs = kirari::kernels::frame_stats;
  constexpr std::size_t kPoints = static_cast<std::size_t>(fs::kGridW) * fs::kGridH;
  for (const float code : {0.05F, 0.1F, 0.2F, 0.5F, 0.9F}) {
    CAPTURE(code);
    const kirari::media::ShotFrame frame = kirari::media::shot_frame_of(0, gray(code), FrameTransfer::Sdr);
    const auto zones = kirari::media::zone_nits_of(frame);
    const std::vector<float> plane(kPoints, code);
    const kirari::media::FlashCells cells =
        kirari::media::flash_cells_of(plane, plane, plane, FrameTransfer::Sdr, frame.light.apl_nits);
    REQUIRE_FALSE(cells.empty());
    CHECK(zones.at(5) == Catch::Approx(cells.nits.at(20)).epsilon(0.02).margin(0.01));
  }
}

TEST_CASE("live scenes: a jump forward opens a scene (F29-05)", "[live_scenes]") {
  const FrameStats near = gray(0.5F);
  LiveScenes live;
  live.push(0, near);
  live.push(kFrameUs, near);
  live.push(kFrameUs + 10'000'000, near);  // same picture, ten seconds further
  REQUIRE(live.at(kFrameUs));
  REQUIRE(live.at(kFrameUs + 10'000'000));
  CHECK(live.at(kFrameUs + 10'000'000)->serial != live.at(kFrameUs)->serial);
}
