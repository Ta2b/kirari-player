#include "media/flash_dimmer.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "kernels/spec/frame_stats.h"
#include "media/flash_cells.h"
#include "media/flash_guard.h"

namespace {

using kirari::media::FlashCells;
using kirari::media::FlashDim;
using kirari::media::FlashDimmer;
using kirari::media::FlashGuard;

constexpr std::int64_t kFrameUs = 41'708;  // 23,976 i/s

// A video of `frames` images: the left half of the screen (cells 0 to 7) alternates between 0 and 400 cd/m²
// at `transitions` transitions per second (6 flashes for 12) from flash_from to flash_to (in images), the
// rest is a fixed background at 300 cd/m². The limiter and the pre-analysis dimming read it as the timeline
// would; returns the gains per image.
std::map<std::int64_t, FlashDim> run(int frames, int flash_from, int flash_to, std::int64_t delay_us,
                                     double transitions = 12.0, const std::vector<int>& cuts = {}) {
  FlashGuard guard;
  FlashDimmer dimmer(delay_us);
  std::map<std::int64_t, FlashDim> out;
  const auto keep = [&] {
    for (FlashDim& dim : dimmer.take()) out[dim.pts_us] = dim;
  };
  for (int i = 0; i < frames; ++i) {
    const std::int64_t pts = i * kFrameUs;
    FlashCells cells =
        kirari::media::flat_cells(kirari::media::kFlashCellsW, kirari::media::kFlashCellsH, 300.0F);
    const bool flashing = i >= flash_from && i < flash_to;
    const bool on = flashing && static_cast<int>((i - flash_from) * kFrameUs / 1e6 * transitions) % 2 == 0;
    for (int y = 0; y < cells.h; ++y) {
      for (int x = 0; x < 8; ++x)
        cells.nits.at(static_cast<std::size_t>((y * cells.w) + x)) = on ? 400.0F : 0.0F;
    }
    const bool danger = guard.push(pts, cells);
    dimmer.push(pts, cells, danger ? guard.danger_from() : std::nullopt, guard.limited_until());
    if (std::ranges::contains(cuts, i)) dimmer.cut(pts);
    keep();
  }
  dimmer.finish();
  keep();
  return out;
}

float gain_at(const FlashDim& dim, int x, int y) {
  return dim.gains.at(static_cast<std::size_t>((y * dim.w) + x));
}

}  // namespace

TEST_CASE("attenuation: the whole frame drops by the same gain, capped above the bottom of the sequence",
          "[flash_dimmer]") {
  // 3 s of flashes in the middle of 8 s.
  const auto dims = run(192, 72, 144, kirari::media::kDimDelayUs);
  REQUIRE_FALSE(dims.empty());
  // In the middle of the sequence, a bright image: its average of 350 cd/m² (half at 400, the background at
  // 300). The 200 cd/m² difference asks for more than the lowest scene gain: the ceiling, the sequence's low
  // (150) times this gain, plus 10. A single cell: the whole screen.
  const std::int64_t middle = 100 * kFrameUs;
  const auto found = std::ranges::find_if(
      dims, [&](const auto& kv) { return kv.first >= middle && gain_at(kv.second, 0, 0) < 0.9F; });
  REQUIRE(found != dims.end());
  CHECK(found->second.w == 1);
  CHECK(found->second.h == 1);
  CHECK(gain_at(found->second, 0, 0) ==
        Catch::Approx(((kirari::media::kDimSceneFloor * 150.0) + 10.0) / 350.0).margin(0.01));
  // Before and after: nothing (ramps included).
  CHECK(dims.begin()->first >= 72 * kFrameUs - kirari::media::kDimLeadUs - kFrameUs);
  CHECK(dims.rbegin()->first <= 144 * kFrameUs + kirari::media::kFlashHoldUs + kirari::media::kDimReleaseUs);
}

TEST_CASE("attenuation: the pre-analysis starts before the first flash, the ingestion after",
          "[flash_dimmer]") {
  // With the pre-analysis lookahead, the sequence's first bright image is already dimmed.
  const auto ahead = run(192, 72, 144, kirari::media::kDimDelayUs);
  REQUIRE(ahead.contains(72 * kFrameUs));
  CHECK(gain_at(ahead.at(72 * kFrameUs), 0, 0) < 0.6F);
  // Without lookahead, the dimming waits for detection (seven transitions): the first image passes.
  const auto live = run(192, 72, 144, 0);
  CHECK_FALSE(live.contains(72 * kFrameUs));
  REQUIRE_FALSE(live.empty());
  CHECK(live.begin()->first > 72 * kFrameUs);
}

TEST_CASE("attenuation: a long sequence is attenuated from its start (BT.1702, IRIS)", "[flash_dimmer]") {
  // 2.5 flashes per second (5 transitions) for 7 s: under the three-flash rule, dangerous by its duration. It
  // is only recognized after four seconds; the pre-analysis waits until then before returning its images, and
  // the first bright image is already dimmed.
  const auto dims = run(240, 24, 192, kirari::media::kDimDelayUs, 5.0);
  REQUIRE(dims.contains(24 * kFrameUs));
  CHECK(gain_at(dims.at(24 * kFrameUs), 0, 0) < 0.6F);
}

TEST_CASE("attenuation: two close bursts, a single gain, without rising in between", "[flash_dimmer]") {
  // Two 2 s bursts at 6 flashes per second, separated by 1.5 s of bright background: a single sequence. The
  // background of the pause stays under the ceiling set by the first burst, and the gain never comes back up.
  FlashGuard guard;
  FlashDimmer dimmer(kirari::media::kDimDelayUs);
  std::map<std::int64_t, FlashDim> out;
  const auto burst = [](int i) { return (i >= 24 && i < 72) || (i >= 108 && i < 156); };
  for (int i = 0; i < 240; ++i) {
    const std::int64_t pts = i * kFrameUs;
    const bool on = burst(i) ? static_cast<int>(i * kFrameUs / 1e6 * 12.0) % 2 == 0 : (i >= 72 && i < 108);
    const FlashCells cells = kirari::media::flat_cells(kirari::media::kFlashCellsW,
                                                       kirari::media::kFlashCellsH, on ? 200.0F : 5.0F);
    const bool danger = guard.push(pts, cells);
    dimmer.push(pts, cells, danger ? guard.danger_from() : std::nullopt, guard.limited_until());
    for (FlashDim& dim : dimmer.take()) out[dim.pts_us] = dim;
  }
  dimmer.finish();
  for (FlashDim& dim : dimmer.take()) out[dim.pts_us] = dim;
  // The bright background of the pause is dimmed like the flashes: 200 cd/m² brought down to the ceiling, the
  // low (5) times the scene gain, plus 10.
  const double ceiling = (kirari::media::kDimSceneFloor * 5.0) + 10.0;
  for (int i = 80; i < 100; ++i) {
    REQUIRE(out.contains(i * kFrameUs));
    CHECK(gain_at(out.at(i * kFrameUs), 0, 0) == Catch::Approx(ceiling / 200.0).margin(0.01));
  }
  // All images of both bursts and the pause, dark ones included: under the scene gain, no rise.
  for (int i = 40; i < 150; ++i) {
    REQUIRE(out.contains(i * kFrameUs));
    CHECK(gain_at(out.at(i * kFrameUs), 0, 0) <= kirari::media::kDimSceneFloor + 0.001);
  }
}

TEST_CASE("attenuation: the whole scene, from the cut before to the cut after", "[flash_dimmer]") {
  // Flashes from image 72 to 144; cuts at images 60 (0.5 s before) and 200 (2.3 s after the end of the
  // sequence): the whole shot is dimmed, without a ramp, and nothing around it.
  const auto dims = run(260, 72, 144, kirari::media::kDimDelayUs, 12.0, {60, 200});
  CHECK_FALSE(dims.contains(59 * kFrameUs));
  CHECK_FALSE(dims.contains(200 * kFrameUs));
  for (int i = 60; i < 200; ++i) {
    REQUIRE(dims.contains(i * kFrameUs));
    CHECK(gain_at(dims.at(i * kFrameUs), 0, 0) <= kirari::media::kDimSceneFloor + 0.001);
  }
}

TEST_CASE("attenuation: nothing without a dangerous sequence", "[flash_dimmer]") {
  // A single flash (an explosion): the sequence is not dangerous, the image does not change.
  CHECK(run(192, 72, 76, kirari::media::kDimDelayUs).empty());
}

TEST_CASE("attenuation: an intermediate frame takes the lowest of its two sources", "[flash_dimmer]") {
  using kirari::media::dim_in;
  const std::vector<FlashDim> dims{{.pts_us = 0, .w = 2, .h = 1, .gains = {0.5F, 1.0F}},
                                   {.pts_us = 41'708, .w = 2, .h = 1, .gains = {0.8F, 0.2F}},
                                   {.pts_us = 500'000, .w = 2, .h = 1, .gains = {0.1F, 0.1F}}};
  const auto mid = dim_in(dims, 20'000);
  REQUIRE(mid);
  CHECK(mid->gains == std::vector<float>{0.5F, 0.2F});
  REQUIRE(dim_in(dims, 41'708));
  CHECK(dim_in(dims, 41'708)->gains == std::vector<float>{0.8F, 0.2F});
  // Between two distant sources (an undimmed source between them), or outside the list: nothing.
  CHECK_FALSE(dim_in(dims, 200'000));
  CHECK_FALSE(dim_in(dims, -1));
  CHECK_FALSE(dim_in(dims, 600'000));
}

TEST_CASE("attenuation: the cells are measured in light, not in code", "[flash_dimmer]") {
  namespace fs = kirari::kernels::frame_stats;
  constexpr std::size_t kPoints = static_cast<std::size_t>(fs::kGridW) * fs::kGridH;
  // Cell (0, 0) half white, half black; the rest gray at mid-code.
  std::vector<float> r(kPoints, 0.5F);
  for (int gy = 0; gy < 8; ++gy) {
    for (int gx = 0; gx < 8; ++gx)
      r.at(static_cast<std::size_t>((gy * fs::kGridW) + gx)) = gx < 4 ? 1.0F : 0.0F;
  }
  const std::vector<float>& g = r;
  const std::vector<float>& b = r;
  const FlashCells cells =
      kirari::media::flash_cells_of(r, g, b, kirari::kernels::FrameTransfer::Sdr, 100.0F);
  REQUIRE(cells.w == kirari::media::kFlashCellsW);
  REQUIRE(cells.has_red());
  // The light of the half-white cell is half of white, much more than that of the average code 0.5 under
  // IRIS's sRGB curve (0.214), the gray of the other cells; in cd/m², SDR white at 203.
  const double grey = std::pow((0.5 + 0.055) / 1.055, 2.4);
  CHECK(cells.nits.at(0) / cells.nits.at(1) == Catch::Approx(0.5 / grey).epsilon(0.01));
  CHECK(cells.nits.at(0) == Catch::Approx(0.5 * 203.0).epsilon(0.01));
}
