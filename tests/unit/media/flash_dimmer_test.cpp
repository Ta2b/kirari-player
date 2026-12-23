#include "media/flash_dimmer.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "core/frame.h"
#include "kernels/ref/transfer.h"
#include "kernels/spec/frame_stats.h"
#include "kernels/spec/transfer.h"
#include "media/flash_cells.h"
#include "media/flash_guard.h"
#include "media/shot_timeline.h"

namespace {

using kirari::media::FlashCells;
using kirari::media::FlashDim;
using kirari::media::FlashDimmer;
using kirari::media::FlashGuard;

constexpr std::int64_t kFrameUs = 41'708;  // 23,976 i/s

// A video of `frames` images: the left half of the screen (cells 0 to 7) is at 400 cd/m² while phase(i), the
// transitions since the flashes started, is even, at 0 otherwise and outside the flashes (no phase); the rest
// is a fixed background at 300 cd/m². The limiter and the pre-analysis dimming read it as the timeline would;
// returns the gains per image.
template <class Phase>
std::map<std::int64_t, FlashDim> run_phase(int frames, std::int64_t delay_us, Phase phase,
                                           const std::vector<int>& cuts = {},
                                           const std::vector<int>& lost = {}) {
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
    const std::optional<double> at = phase(i);
    const bool on = at && static_cast<int>(*at) % 2 == 0;
    for (int y = 0; y < cells.h; ++y) {
      for (int x = 0; x < 8; ++x)
        cells.nits.at(static_cast<std::size_t>((y * cells.w) + x)) = on ? 400.0F : 0.0F;
    }
    if (std::ranges::contains(lost, i)) cells = FlashCells{};  // the analysis of this image is missing
    const bool danger = guard.push(pts, cells);
    dimmer.push(pts, cells, danger ? guard.danger_from() : std::nullopt, guard.limited_until(),
                guard.danger_red());
    if (std::ranges::contains(cuts, i)) dimmer.cut(pts);
    keep();
  }
  dimmer.finish();
  keep();
  return out;
}

// Flashes at `transitions` transitions per second (6 flashes for 12) from flash_from to flash_to (in images).
std::map<std::int64_t, FlashDim> run(int frames, int flash_from, int flash_to, std::int64_t delay_us,
                                     double transitions = 12.0, const std::vector<int>& cuts = {}) {
  return run_phase(
      frames, delay_us,
      [&](int i) -> std::optional<double> {
        if (i < flash_from || i >= flash_to) return std::nullopt;
        return static_cast<double>(i - flash_from) * static_cast<double>(kFrameUs) / 1e6 * transitions;
      },
      cuts);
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

TEST_CASE("attenuation: a strobe that speeds up is attenuated from its slow start (IRIS, E30-01)",
          "[flash_dimmer]") {
  // The IRIS case of an extended sequence: 2.5 flashes per second (5 transitions) for 4 s, under the
  // three-flash rule, then 4 flashes per second (8 transitions) for 2 s. The short rule concludes first,
  // about half a second after the change, with a start 1 s back; the long one concludes after, with a start
  // at the first flash. IRIS marks the whole sequence from its first flash: its first bright image is dimmed.
  constexpr int kStart = 24;
  const auto seconds = [](int i) {
    return static_cast<double>(i - kStart) * static_cast<double>(kFrameUs) / 1e6;
  };
  const auto dims = run_phase(260, kirari::media::kDimDelayUs, [&](int i) -> std::optional<double> {
    const double t = seconds(i);
    if (t < 0.0 || t >= 6.0) return std::nullopt;
    return t < 4.0 ? t * 5.0 : 20.0 + ((t - 4.0) * 8.0);
  });
  REQUIRE(dims.contains(kStart * kFrameUs));
  CHECK(gain_at(dims.at(kStart * kFrameUs), 0, 0) < 0.6F);
  // Two seconds in, still at the slow rate: dimmed as well.
  const int two_s = kStart + 48;
  REQUIRE(dims.contains(two_s * kFrameUs));
  CHECK(gain_at(dims.at(two_s * kFrameUs), 0, 0) < 0.9F);
}

TEST_CASE("attenuation: lost analyses in a sequence do not start it over (E30-06)", "[flash_dimmer]") {
  // 3 s at 6 flashes per second; the analyses of three images in the middle are missing. The light does not
  // come back after them: the same gains as without the loss, on the images that have one.
  const std::vector<int> lost{100, 101, 102};
  const auto whole = run(192, 72, 144, kirari::media::kDimDelayUs);
  const auto holed = run_phase(
      192, kirari::media::kDimDelayUs,
      [](int i) -> std::optional<double> {
        if (i < 72 || i >= 144) return std::nullopt;
        return static_cast<double>(i - 72) * static_cast<double>(kFrameUs) / 1e6 * 12.0;
      },
      {}, lost);
  for (int i = 103; i < 120; ++i) {
    CAPTURE(i);
    const std::int64_t pts = i * kFrameUs;
    if (!whole.contains(pts)) continue;  // an image without a gain under 1
    REQUIRE(holed.contains(pts));
    CHECK(gain_at(holed.at(pts), 0, 0) <= gain_at(whole.at(pts), 0, 0) + 0.05F);
  }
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
    dimmer.push(pts, cells, danger ? guard.danger_from() : std::nullopt, guard.limited_until(),
                guard.danger_red());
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

TEST_CASE("attenuation: the scene after the flashes is left alone", "[flash_dimmer]") {
  // The cut falls at the last flash: the light comes back with the next shot, not a second later.
  const auto dims = run(300, 72, 144, kirari::media::kDimDelayUs, 12.0, {72, 144, 240});
  REQUIRE(dims.contains(72 * kFrameUs));
  CHECK(dims.rbegin()->first < 144 * kFrameUs);
  // What the screen shows, its return to full light included, is not dangerous.
  FlashGuard shown;
  for (int i = 0; i < 300; ++i) {
    const bool on = i >= 72 && i < 144 && static_cast<int>((i - 72) * kFrameUs / 1e6 * 12.0) % 2 == 0;
    const double gain = dims.contains(i * kFrameUs) ? gain_at(dims.at(i * kFrameUs), 0, 0) : 1.0;
    CAPTURE(i);
    CHECK_FALSE(shown.push(i * kFrameUs, (on ? 350.0 : 150.0) * gain));
  }
  // Flashes that go on after a cut keep the sequence whole, up to the cut that follows the last of them.
  const auto across = run(300, 72, 144, kirari::media::kDimDelayUs, 12.0, {72, 108, 150});
  for (int i = 72; i < 144; ++i) {
    CAPTURE(i);
    REQUIRE(across.contains(i * kFrameUs));
  }
  CHECK(across.rbegin()->first < 150 * kFrameUs);
  // Without a cut, the image stays down for the hold, then comes back up slowly.
  const auto held = run(300, 72, 144, kirari::media::kDimDelayUs, 12.0, {72});
  CHECK(held.rbegin()->first > 144 * kFrameUs + kirari::media::kFlashHoldUs);
  // Without lookahead, a cut in the middle of a strobe looks like the last one: the hold stays.
  const auto live = run(300, 72, 144, 0, 12.0, {72, 144});
  CHECK(live.contains(150 * kFrameUs));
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

// An episode whose doubled images were removed keeps its 23.976 fps tag: its drawings on threes are 125 ms
// apart, and the interpolation fills the pair as long as it is no longer than kMaxPairGapUs.
TEST_CASE("attenuation: an intermediate frame of the longest interpolated pair", "[flash_dimmer]") {
  for (const std::int64_t gap : {std::int64_t{125'000}, kirari::kMaxPairGapUs}) {
    CAPTURE(gap);
    const std::vector<FlashDim> pair{{.pts_us = 0, .w = 1, .h = 1, .gains = {0.2F}},
                                     {.pts_us = gap, .w = 1, .h = 1, .gains = {0.3F}}};
    const auto middle = kirari::media::dim_in(pair, gap / 2);
    REQUIRE(middle);
    CHECK(middle->gains.at(0) == 0.2F);
  }
}

TEST_CASE("attenuation: the frames interpolated between far images do not flash", "[flash_dimmer]") {
  // 60 and 100 cd/m² at each image, one image every 125 ms: a long sequence. Then a still scene, held dimmed.
  constexpr std::int64_t kFarUs = 125'000;
  constexpr int kImages = 120;
  const auto nits = [](int i) { return i >= 16 && i < 72 && i % 2 == 0 ? 100.0 : 60.0; };
  FlashGuard guard;
  FlashDimmer dimmer(kirari::media::kDimDelayUs);
  for (int i = 0; i < kImages; ++i) {
    const FlashCells cells = kirari::media::flat_cells(4, 4, static_cast<float>(nits(i)));
    const bool danger = guard.push(i * kFarUs, cells);
    dimmer.push(i * kFarUs, cells, danger ? guard.danger_from() : std::nullopt, guard.limited_until(),
                guard.danger_red());
  }
  dimmer.finish();
  const std::vector<FlashDim> dims = dimmer.take();
  REQUIRE_FALSE(dims.empty());
  FlashGuard shown;
  for (int k = 0; k < 2 * (kImages - 1); ++k) {
    const std::int64_t pts = k * kFarUs / 2;
    const double source = (nits(k / 2) + nits((k + 1) / 2)) / 2.0;
    const auto dim = kirari::media::dim_in(dims, pts);
    CAPTURE(k);
    CHECK_FALSE(shown.push(pts, source * (dim ? dim->gains.at(0) : 1.0F)));
  }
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
  const FlashCells cells = kirari::media::flash_cells_of(r, g, b, kirari::kernels::FrameTransfer::Sdr);
  REQUIRE(cells.w == kirari::media::kFlashCellsW);
  REQUIRE(cells.has_red());
  // The light of the half-white cell is half of white, much more than that of the average code 0.5 under
  // IRIS's sRGB curve (0.214), the gray of the other cells; in cd/m², SDR white at 203.
  const double grey = std::pow((0.5 + 0.055) / 1.055, 2.4);
  CHECK(cells.nits.at(0) / cells.nits.at(1) == Catch::Approx(0.5 / grey).epsilon(0.01));
  CHECK(cells.nits.at(0) == Catch::Approx(0.5 * 203.0).epsilon(0.01));
}

TEST_CASE("attenuation: a long sequence is attenuated from the cut before it", "[flash_dimmer]") {
  // 2.5 flashes per second from image 72, a cut 0.96 s before (image 49). The long sequence is only concluded
  // about 4.6 s after its first transition, and its start goes back to the cut: the pre-analysis must hold
  // its images longer than that, otherwise the start of the shot is returned at full light before the
  // sequence is known.
  const auto dims = run(400, 72, 300, kirari::media::kDimDelayUs, 5.0, {49});
  CHECK_FALSE(dims.contains(48 * kFrameUs));
  for (int i = 49; i < 300; ++i) {
    CAPTURE(i);
    REQUIRE(dims.contains(i * kFrameUs));
  }
}

TEST_CASE("attenuation: a repeated or slightly late pts is skipped, a jump starts over", "[flash_dimmer]") {
  // The sequence's gains do not depend on a repeated timestamp in the middle of it.
  FlashDimmer dimmer(0);
  std::map<std::int64_t, FlashDim> out;
  for (int i = 0; i < 48; ++i) {
    const std::int64_t pts = i * kFrameUs;
    const FlashCells cells = kirari::media::flat_cells(
        kirari::media::kFlashCellsW, kirari::media::kFlashCellsH, i % 3 == 0 ? 200.0F : 5.0F);
    dimmer.push(pts, cells, std::optional<std::int64_t>{0}, 10'000'000, false);
    if (i == 24) dimmer.push(pts - 10'000, cells, std::optional<std::int64_t>{0}, 10'000'000, false);
    for (FlashDim& dim : dimmer.take()) out[dim.pts_us] = dim;
  }
  CHECK_FALSE(out.contains((24 * kFrameUs) - 10'000));
  REQUIRE(out.contains(30 * kFrameUs));
  CHECK(gain_at(out.at(30 * kFrameUs), 0, 0) <= kirari::media::kDimSceneFloor + 0.001);
  // A jump back of more than half a second returns what was waiting and starts over, cuts included.
  FlashDimmer ahead(kirari::media::kDimDelayUs);
  const auto flat = [](float nits) {
    return kirari::media::flat_cells(kirari::media::kFlashCellsW, kirari::media::kFlashCellsH, nits);
  };
  ahead.push(0, flat(200.0F), std::optional<std::int64_t>{0}, 2'000'000, false);
  ahead.push(kFrameUs, flat(5.0F), std::optional<std::int64_t>{0}, 2'000'000, false);
  REQUIRE(ahead.pending_from() == 0);
  ahead.push(-1'000'000, flat(5.0F), std::nullopt, 0, false);
  CHECK(ahead.take().size() == 2);
  CHECK(ahead.pending_from() == -1'000'000);
}

TEST_CASE("attenuation: saturated red is measured in light, in PQ and HLG too", "[flash_dimmer]") {
  namespace fs = kirari::kernels::frame_stats;
  namespace ref = kirari::kernels::ref;
  using kirari::kernels::FrameTransfer;
  constexpr std::size_t kPoints = static_cast<std::size_t>(fs::kGridW) * fs::kGridH;
  // BT.709 red at SDR white, in BT.2020 primaries, encoded in PQ and in HLG (at 1,000 cd/m², SDR white at
  // 75 % of the signal): the same red as an SDR (1, 0, 0), IRIS's 320.
  const auto red_of = [&](float r, float g, float b, FrameTransfer transfer) {
    const std::vector<float> rp(kPoints, r), gp(kPoints, g), bp(kPoints, b);
    const FlashCells cells = kirari::media::flash_cells_of(rp, gp, bp, transfer);
    REQUIRE(cells.has_red());
    return cells.red.at(0);
  };
  CHECK(red_of(1.0F, 0.0F, 0.0F, FrameTransfer::Sdr) == Catch::Approx(320.0F));
  const kirari::kernels::Rgb wide =
      ref::convert_primaries({.r = 1.0F, .g = 0.0F, .b = 0.0F}, kirari::kernels::kBt709ToBt2020);
  const float white = kirari::kernels::frame_stats::kSdrWhiteNits;
  const auto pq = [&](float l) { return ref::pq_inverse_eotf(l * white); };
  CHECK(red_of(pq(wide.r), pq(wide.g), pq(wide.b), FrameTransfer::Pq) == Catch::Approx(320.0F).epsilon(0.03));
  // HLG: the display light of a channel is (inverse OETF)^1.2 of 1,000 cd/m².
  const auto hlg = [&](float l) { return ref::hlg_oetf(std::pow(l * white / 1000.0F, 1.0F / 1.2F)); };
  CHECK(red_of(hlg(wide.r), hlg(wide.g), hlg(wide.b), FrameTransfer::Hlg) ==
        Catch::Approx(320.0F).epsilon(0.03));
  // A gray is not red, in any transfer.
  CHECK(red_of(0.5F, 0.5F, 0.5F, FrameTransfer::Pq) == 0.0F);
  CHECK(red_of(0.5F, 0.5F, 0.5F, FrameTransfer::Hlg) == 0.0F);
}

// A telecine at 29.97 fps whose analysis drops one image in five, always the last of a drawing held three
// images: playback, which drops others, shows it.
TEST_CASE("attenuation: a duplicate the analysis drops keeps the gain of its drawing", "[flash_dimmer]") {
  constexpr std::int64_t kVideoUs = 33'367;
  constexpr int kImages = 330;
  const auto strobe = [](int i) { return i >= 90 && i < 180; };
  const auto dropped = [](int i) { return i % 15 == 2 || i % 15 == 8 || i % 15 == 14; };
  REQUIRE(dropped(179));  // the last image of the sequence
  FlashGuard guard;
  FlashDimmer dimmer(kirari::media::kDimDelayUs, kVideoUs);
  std::vector<FlashDim> dims;
  const auto keep = [&] { std::ranges::copy(dimmer.take(), std::back_inserter(dims)); };
  for (int i = 0; i < kImages; ++i) {
    if (dropped(i)) continue;
    const std::int64_t pts = i * kVideoUs;
    const FlashCells cells =
        kirari::media::flat_cells(kirari::media::kFlashCellsW, kirari::media::kFlashCellsH,
                                  strobe(i) ? ((i / 3) % 2 == 0 ? 300.0F : 0.0F) : 100.0F);
    const bool danger = guard.push(pts, cells);
    dimmer.push(pts, cells, danger ? guard.danger_from() : std::nullopt, guard.limited_until(),
                guard.danger_red());
    if (i == 90 || i == 180) dimmer.cut(pts);  // the sequence is a shot: its gain stops clean at both ends
    keep();
  }
  dimmer.finish();
  keep();
  CHECK(std::ranges::is_sorted(dims, {}, &FlashDim::pts_us));
  const auto gain = [&](std::int64_t pts_us) {
    const auto dim = kirari::media::dim_in(dims, pts_us);
    return dim ? dim->gains.at(0) : 1.0F;
  };
  // Matroska rounds the instants to the millisecond: playback reads the same ones as the analysis, a
  // duplicate comes up to one early or late.
  for (const std::int64_t shift : {std::int64_t{-1'000}, std::int64_t{0}, std::int64_t{1'000}}) {
    for (int i = 0; i < kImages; ++i) {
      if (shift != 0 && !dropped(i)) continue;
      CAPTURE(i, shift);
      const float shown = gain(i * kVideoUs + shift);
      const bool white = strobe(i) && (i / 3) % 2 == 0;
      CHECK((shown < 1.0F) == strobe(i));
      if (white) CHECK(shown < 0.6F);
    }
  }
}

TEST_CASE("attenuation: gains not yet returned by the pre-analysis fall back on the ingestion",
          "[flash_dimmer]") {
  using kirari::media::darkest;
  const FlashDim half{.pts_us = 0, .w = 1, .h = 1, .gains = {0.5F}};
  const FlashDim fifth{.pts_us = 0, .w = 1, .h = 1, .gains = {0.2F}};
  CHECK_FALSE(darkest(std::nullopt, std::nullopt));
  CHECK(darkest(half, std::nullopt)->gains.at(0) == 0.5F);
  CHECK(darkest(std::nullopt, fifth)->gains.at(0) == 0.2F);
  CHECK(darkest(half, fifth)->gains.at(0) == 0.2F);
  // The timeline knows from which instant the pre-analysis still holds images back.
  kirari::media::ShotTimeline timeline;
  CHECK(timeline.dims_settled(5'000'000));
  timeline.set_dims_pending(3'000'000);
  CHECK(timeline.dims_settled(2'999'999));
  CHECK_FALSE(timeline.dims_settled(3'000'000));
  timeline.set_dims_pending(std::nullopt);
  CHECK(timeline.dims_settled(3'000'000));
}

TEST_CASE("attenuation: a still red picture after a luminance strobe is not crushed (F30-02)",
          "[flash_dimmer]") {
  // Two seconds of black and white flashes at 6 per second without red, then, in the same scene, a still red
  // picture at 43 cd/m² (IRIS red 320). The red cap only holds for a sequence the red rule marked.
  FlashGuard guard;
  FlashDimmer dimmer(kirari::media::kDimDelayUs);
  std::map<std::int64_t, FlashDim> out;
  for (int i = 0; i < 160; ++i) {
    const std::int64_t pts = i * kFrameUs;
    const bool strobe = i < 48;
    const bool on = strobe && static_cast<int>(i * kFrameUs / 1e6 * 12.0) % 2 == 0;
    FlashCells cells = kirari::media::flat_cells(kirari::media::kFlashCellsW, kirari::media::kFlashCellsH,
                                                 strobe ? (on ? 203.0F : 0.0F) : 43.0F);
    cells.red.assign(cells.nits.size(), strobe ? 0.0F : 320.0F);
    const bool danger = guard.push(pts, cells);
    dimmer.push(pts, cells, danger ? guard.danger_from() : std::nullopt, guard.limited_until(),
                guard.danger_red());
    for (FlashDim& dim : dimmer.take()) out[dim.pts_us] = dim;
  }
  dimmer.finish();
  for (FlashDim& dim : dimmer.take()) out[dim.pts_us] = dim;
  for (int i = 80; i < 110; ++i) {
    CAPTURE(i);
    if (!out.contains(i * kFrameUs)) continue;  // no gain under 1
    CHECK(gain_at(out.at(i * kFrameUs), 0, 0) >= kirari::media::kDimSceneFloor - 0.001F);
  }
}

namespace {

// A picture of a full-screen strobe: its light and its saturated red (IRIS scale).
struct Lit {
  float nits = 0.0F;
  float red = 0.0F;
};

// The largest steps of light and of red left between two consecutive images of a 3 s strobe at 6 flashes per
// second, once dimmed, and whether the limiter still finds that light, or what is shown whole, dangerous.
struct Dimmed {
  double step = 0.0;
  double red_step = 0.0;
  bool dangerous = false;
  bool dangerous_red = false;
  float lowest = 1.0F;  // the lowest gain
};

// The gains of a video of full-screen pictures, as the pre-analysis finds them.
template <class Picture>
std::map<std::int64_t, float> gains_of(int frames, Picture picture, const std::vector<int>& cuts = {}) {
  FlashGuard guard;
  FlashDimmer dimmer(kirari::media::kDimDelayUs);
  std::map<std::int64_t, float> gains;
  const auto keep = [&] {
    for (const FlashDim& dim : dimmer.take()) gains[dim.pts_us] = dim.gains.at(0);
  };
  for (int i = 0; i < frames; ++i) {
    const std::int64_t pts = i * kFrameUs;
    FlashCells cells =
        kirari::media::flat_cells(kirari::media::kFlashCellsW, kirari::media::kFlashCellsH, picture(i).nits);
    cells.red.assign(cells.nits.size(), picture(i).red);
    const bool danger = guard.push(pts, cells);
    dimmer.push(pts, cells, danger ? guard.danger_from() : std::nullopt, guard.limited_until(),
                guard.danger_red());
    if (std::ranges::contains(cuts, i)) dimmer.cut(pts);
    keep();
  }
  dimmer.finish();
  keep();
  return gains;
}

Dimmed dimmed_strobe(Lit a, Lit b) {
  constexpr int kFrames = 180;
  const auto picture = [&](int i) { return i >= 24 && i < 96 && (i / 2) % 2 == 0 ? a : b; };
  const std::map<std::int64_t, float> gains = gains_of(kFrames, picture);
  REQUIRE_FALSE(gains.empty());
  Dimmed out;
  FlashGuard after, after_red;
  double last = 0.0, last_red = 0.0;
  for (int i = 0; i < kFrames; ++i) {
    const auto found = gains.find(i * kFrameUs);
    const float gain = found != gains.end() ? found->second : 1.0F;
    out.lowest = std::min(out.lowest, gain);
    const double nits = double{picture(i).nits} * gain;
    // A gain on the light weighs its power 1/2.4 on the red, measured in sRGB codes.
    const double red = picture(i).red * std::pow(double{gain}, 1.0 / 2.4);
    if (i > 24 && i < 96) {
      out.step = std::max(out.step, std::abs(nits - last));
      out.red_step = std::max(out.red_step, std::abs(red - last_red));
    }
    last = nits;
    last_red = red;
    out.dangerous = after.push(i * kFrameUs, nits) || out.dangerous;
    FlashCells shown = kirari::media::flat_cells(kirari::media::kFlashCellsW, kirari::media::kFlashCellsH,
                                                 static_cast<float>(nits));
    shown.red.assign(shown.nits.size(), static_cast<float>(red));
    out.dangerous_red = after_red.push(i * kFrameUs, shown) || out.dangerous_red;
  }
  return out;
}

}  // namespace

TEST_CASE("attenuation: the light left by a red strobe is under the threshold", "[flash_dimmer]") {
  // The red image goes down to the red cap, far under the sequence's gain: what flashes against it goes down
  // with it.
  constexpr float kRed = 320.0F;
  const auto [red, other] = GENERATE(std::pair{Lit{43.0F, kRed}, Lit{203.0F, 0.0F}},   // white
                                     std::pair{Lit{43.0F, kRed}, Lit{188.0F, 0.0F}},   // yellow
                                     std::pair{Lit{43.0F, kRed}, Lit{43.0F, 0.0F}},    // gray, same light
                                     std::pair{Lit{100.0F, kRed}, Lit{400.0F, 0.0F}},  // HDR source
                                     std::pair{Lit{150.0F, kRed}, Lit{600.0F, 0.0F}},
                                     std::pair{Lit{200.0F, kRed}, Lit{600.0F, 0.0F}});  // no dark image
  CAPTURE(red.nits, other.nits);
  const Dimmed left = dimmed_strobe(red, other);
  CHECK_FALSE(left.dangerous);
  CHECK(left.step <= kirari::media::kDimStepNits + 0.01);
}

TEST_CASE("attenuation: the red left by a red strobe is under the threshold", "[flash_dimmer]") {
  // Two pictures that both have red: each cap lowers one of them, and the other has to follow.
  const auto [one, other] =
      GENERATE(std::pair{Lit{43.0F, 320.0F}, Lit{80.0F, 160.0F}},     // half of a brighter picture in red
               std::pair{Lit{43.0F, 320.0F}, Lit{60.0F, 240.0F}},     //
               std::pair{Lit{20.0F, 220.0F}, Lit{120.0F, 120.0F}},    //
               std::pair{Lit{43.0F, 320.0F}, Lit{43.0F, 200.0F}},     // the same light, the red alone flashes
               std::pair{Lit{43.0F, 320.0F}, Lit{25.0F, 250.0F}},     // two saturated reds
               std::pair{Lit{100.0F, 300.0F}, Lit{300.0F, 220.0F}});  // HDR source
  CAPTURE(one.nits, one.red, other.nits, other.red);
  const Dimmed left = dimmed_strobe(one, other);
  REQUIRE(left.lowest > kirari::media::kDimFloor);  // at the floor, the red of a pure red stays above it
  CHECK_FALSE(left.dangerous);
  CHECK_FALSE(left.dangerous_red);
  CHECK(left.step <= kirari::media::kDimStepNits + 0.01);
  CHECK(left.red_step <= kirari::media::kDimRedStep + 0.05);
}

TEST_CASE("attenuation: a sequence does not take the gain of the next one", "[flash_dimmer]") {
  // Two seconds of soft flashes, 40 and 60 cd/m², then a strong strobe, black and white, too far to be the
  // same sequence but within the lookahead. The still scene between the two is at 50 cd/m².
  const int gap = GENERATE(108, 120, 144);  // 4.5, 5 and 6 s
  // The strong strobe is another shot, or the same one.
  const bool cut = GENERATE(false, true);
  CAPTURE(gap, cut);
  constexpr int kSoftEnd = 72;
  const int strong = kSoftEnd + gap;
  const auto soft_only = [&](int i) {
    if (i < 24 || i >= kSoftEnd) return Lit{50.0F, 0.0F};
    return Lit{(i / 2) % 2 == 0 ? 60.0F : 40.0F, 0.0F};
  };
  const auto both = [&](int i) {
    if (i < strong || i >= strong + 48) return soft_only(i);
    return Lit{(i / 2) % 2 == 0 ? 200.0F : 0.0F, 0.0F};
  };
  const int frames = strong + 240;
  const std::vector<int> cuts = cut ? std::vector{strong} : std::vector<int>{};
  const auto alone = gains_of(frames, soft_only, {});
  const auto dims = gains_of(frames, both, cuts);
  REQUIRE_FALSE(alone.empty());
  CHECK(alone.at(48 * kFrameUs) == Catch::Approx(0.5).margin(0.01));
  // Up to the cut the strong sequence starts from, or its ramp, the soft one keeps its own gain.
  FlashGuard after;
  for (int i = 0; i < frames; ++i) {
    const std::int64_t pts = i * kFrameUs;
    CAPTURE(i);
    const auto found = dims.find(pts);
    const float gain = found != dims.end() ? found->second : 1.0F;
    if (i < kSoftEnd + 24) CHECK(gain == (alone.contains(pts) ? alone.at(pts) : 1.0F));
    if (i >= strong && i < strong + 48) CHECK(gain <= 0.2F);
    CHECK_FALSE(after.push(pts, double{both(i).nits} * gain));
  }
}
