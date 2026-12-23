#include "media/flash_guard.h"

#include <array>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

namespace {

// Two seconds of black and white alternation at `hz` flashes per second, at 60 frames per second; true if the
// ceiling held at some point.
bool limited_at(double hz) {
  kirari::media::FlashGuard guard;
  bool limited = false;
  for (int i = 0; i < 120; ++i) {
    const double t = i / 60.0;
    const bool white = static_cast<int>(t * hz * 2.0) % 2 == 1;
    limited = guard.push(i * 16'667, white ? 203.0 : 0.0) || limited;
  }
  return limited;
}

}  // namespace

TEST_CASE("flashes: ceiling beyond three per second (BT.1702-2, P3.51)", "[flash_guard]") {
  CHECK_FALSE(limited_at(3.0));
  CHECK(limited_at(6.0));
  CHECK(limited_at(10.0));
  // A weak variation does not count, even a fast one.
  kirari::media::FlashGuard guard;
  bool limited = false;
  for (int i = 0; i < 120; ++i) limited = guard.push(i * 16'667, i % 2 == 0 ? 100.0 : 110.0) || limited;
  CHECK_FALSE(limited);
}

namespace {

using kirari::media::FlashGuard;
using kirari::media::kFlashZones;

// `lit` zones alternate between low and high at hz flashes per second, the others stay at low; 60 fps.
// Returns the instant of the first ceiling, in microseconds.
std::optional<std::int64_t> first_limit(FlashGuard& guard, int lit, float low, float high, double hz,
                                        bool starts_high = false) {
  for (int i = 0; i < 180; ++i) {
    const bool on = (static_cast<int>(i / 60.0 * hz * 2.0) % 2 == 1) != starts_high;
    std::array<float, kFlashZones> zones{};
    zones.fill(low);
    for (int z = 0; z < lit; ++z) zones.at(static_cast<std::size_t>(z)) = on ? high : low;
    if (guard.push(i * std::int64_t{16'667}, zones)) return i * std::int64_t{16'667};
  }
  return std::nullopt;
}

}  // namespace

TEST_CASE("flashes: a quarter of the screen (BT.1702, IRIS)", "[flash_guard]") {
  // A quarter of the screen from black to white, four times per second: the average moves by 50 cd/m².
  FlashGuard quarter;
  CHECK(first_limit(quarter, 4, 0.0F, 203.0F, 4.0));
  // Three zones out of sixteen: under the quarter, nothing.
  FlashGuard three;
  CHECK_FALSE(first_limit(three, 3, 0.0F, 203.0F, 4.0));
  // A quarter of the screen from 20 to 60 cd/m²: the average only moves by 10, under the IRIS threshold.
  FlashGuard faint;
  CHECK_FALSE(first_limit(faint, 4, 20.0F, 60.0F, 4.0));
}

namespace {

using kirari::media::FlashCells;
using kirari::media::kFlashCellsH;
using kirari::media::kFlashCellsW;

// The pre-analysis cells (16 × 9): `lit` ones alternate between 0 and 203 cd/m² at 5 flashes per second, over
// 2 s at 48 fps. True if the sequence is judged dangerous.
bool cells_flash(const std::vector<std::pair<int, int>>& lit) {
  FlashGuard guard;
  for (int i = 0; i < 96; ++i) {
    const bool on = static_cast<int>(i / 48.0 * 10.0) % 2 == 1;
    FlashCells cells = kirari::media::flat_cells(kFlashCellsW, kFlashCellsH, 0.0F);
    for (const auto& [x, y] : lit)
      cells.nits.at(static_cast<std::size_t>((y * kFlashCellsW) + x)) = on ? 203.0F : 0.0F;
    if (guard.push(i * std::int64_t{20'833}, cells)) return true;
  }
  return false;
}

}  // namespace

TEST_CASE("flashes: a bright moving object is not a flash", "[flash_guard]") {
  // A quarter of the screen only flashes at 36 cells out of 144; a 3 × 3 cell object does not get there, even
  // blinking. The motion of a bright object on a dark background (one cell lights up in front, one goes out
  // behind) passed for a flash under the 10° field rule.
  CHECK_FALSE(cells_flash({{6, 3}, {7, 3}, {8, 3}, {6, 4}, {7, 4}, {8, 4}, {6, 5}, {7, 5}, {8, 5}}));
  std::vector<std::pair<int, int>> quarter;
  for (int y = 0; y < 9; ++y) {
    for (int x = 0; x < 4; ++x) quarter.emplace_back(x, y);
  }
  CHECK(cells_flash(quarter));
  // A bright 2 × 2 cell ball crossing the screen, one cell per image.
  FlashGuard guard;
  bool limited = false;
  for (int i = 0; i < 96; ++i) {
    FlashCells cells = kirari::media::flat_cells(kFlashCellsW, kFlashCellsH, 10.0F);
    const int x = i % (kFlashCellsW - 1);
    for (int dy = 0; dy < 2; ++dy) {
      for (int dx = 0; dx < 2; ++dx)
        cells.nits.at(static_cast<std::size_t>(((3 + dy) * kFlashCellsW) + x + dx)) = 203.0F;
    }
    limited = guard.push(i * std::int64_t{20'833}, cells) || limited;
  }
  CHECK_FALSE(limited);
}

TEST_CASE("flashes: saturated red counts at equal luminance (WCAG 2.2, IRIS)", "[flash_guard]") {
  using kirari::media::red_saturation;
  CHECK(red_saturation(0.9F, 0.05F, 0.05F) == Catch::Approx(0.8F * 320.0F));
  CHECK(red_saturation(0.5F, 0.4F, 0.1F) == 0.0F);  // orange: not saturated
  CHECK(red_saturation(0.0F, 0.0F, 0.0F) == 0.0F);
  // Red and blue of the same luminance alternating at 6 Hz over the whole screen (the 1997 case): luminance
  // alone sees nothing, red does.
  FlashGuard guard;
  bool limited = false;
  for (int i = 0; i < 96; ++i) {
    const bool red = static_cast<int>(i / 48.0 * 12.0) % 2 == 1;
    FlashCells cells = kirari::media::flat_cells(kFlashCellsW, kFlashCellsH, 40.0F);
    cells.red.assign(cells.nits.size(), red ? red_saturation(0.9F, 0.0F, 0.0F) : 0.0F);
    limited = guard.push(i * std::int64_t{20'833}, cells) || limited;
  }
  CHECK(limited);
  FlashGuard grey;
  bool grey_limited = false;
  for (int i = 0; i < 96; ++i)
    grey_limited =
        grey.push(i * std::int64_t{20'833}, kirari::media::flat_cells(16, 9, 40.0F)) || grey_limited;
  CHECK_FALSE(grey_limited);
}

TEST_CASE("flashes: a long sequence under three flashes per second (BT.1702, IRIS)", "[flash_guard]") {
  // 2.5 flashes per second (five transitions per second): never more than three in a second, but dangerous
  // past four seconds out of five.
  const auto first_at = [](double seconds) -> std::optional<std::int64_t> {
    FlashGuard guard;
    const int frames = static_cast<int>(seconds * 48.0);
    for (int i = 0; i < frames; ++i) {
      const bool on = static_cast<int>(i / 48.0 * 5.0) % 2 == 1;
      if (guard.push(i * std::int64_t{20'833}, on ? 203.0 : 0.0)) return i * std::int64_t{20'833};
    }
    return std::nullopt;
  };
  CHECK_FALSE(first_at(3.5));
  const auto at = first_at(8.0);
  REQUIRE(at);
  CHECK(*at >= 4'000'000);
  CHECK(*at <= 5'200'000);
}

TEST_CASE("flashes: a long sequence keeps its start when a short one takes over (E30-01)", "[flash_guard]") {
  // 2.5 flashes per second for 4 s (the long rule only), then 4 per second for 2 s: the short rule concludes
  // first with a start in the last second, the long one after with a start at the first flash.
  FlashGuard guard;
  std::optional<std::int64_t> first_turn;
  std::optional<std::int64_t> from;
  bool was_on = false;
  for (int i = 0; i < 6 * 48; ++i) {
    const double t = i / 48.0;
    const double phase = t < 4.0 ? t * 5.0 : 20.0 + ((t - 4.0) * 8.0);
    const bool on = static_cast<int>(phase) % 2 == 1;
    const std::int64_t pts = i * std::int64_t{20'833};
    if (on != was_on && !first_turn) first_turn = pts;
    was_on = on;
    if (guard.push(pts, on ? 203.0 : 0.0)) from = guard.danger()->from_us;
  }
  REQUIRE(first_turn);
  REQUIRE(from);
  CHECK(*from <= *first_turn + 50'000);
}

TEST_CASE("flashes: a later rule does not move the start into the previous sequence (E30-01)",
          "[flash_guard]") {
  // A burst at 6 flashes per second, a pause of 1.5 s (the hold, then calm), then the slow-then-fast strobe:
  // the second sequence's start may go back to its own first flash, not into the first burst.
  FlashGuard guard;
  std::int64_t first_end = 0;
  std::optional<std::int64_t> second_from;
  bool in_first = true;
  for (int i = 0; i < 12 * 48; ++i) {
    const double t = i / 48.0;
    bool on = false;
    if (t < 1.0) {
      on = static_cast<int>(t * 12.0) % 2 == 1;
    } else if (t >= 2.5 && t < 8.5) {
      const double s = t - 2.5;
      on = static_cast<int>(s < 4.0 ? s * 5.0 : 20.0 + ((s - 4.0) * 8.0)) % 2 == 1;
    }
    const std::int64_t pts = i * std::int64_t{20'833};
    const bool limited = guard.push(pts, on ? 203.0 : 0.0);
    if (in_first && !limited && t > 1.0) {
      in_first = false;
      first_end = pts;
    }
    if (!in_first && limited) second_from = guard.danger()->from_us;
  }
  REQUIRE_FALSE(in_first);
  REQUIRE(second_from);
  CHECK(*second_from >= first_end);
}

TEST_CASE("flashes: under 160 cd/m² only, like IRIS (BT.1702)", "[flash_guard]") {
  // The dark image at 160 cd/m² or more: not a flash, whatever the difference (IRIS: 0.8 of white).
  FlashGuard dark;
  CHECK(first_limit(dark, 16, 130.0F, 400.0F, 6.0));
  FlashGuard bright;
  CHECK_FALSE(first_limit(bright, 16, 170.0F, 400.0F, 6.0));
  // 8 cd/m² of variation: nothing, even fast.
  FlashGuard faint;
  CHECK_FALSE(first_limit(faint, 16, 20.0F, 28.0F, 5.0));
}

TEST_CASE("flashes: the first variation counts, rising or falling", "[flash_guard]") {
  // At 4 Hz, one transition every eighth of a second: the seventh at 875 ms, wherever we start (starting on
  // black used to wait 1,000 ms, its first rise not being counted).
  for (const bool starts_high : {false, true}) {
    CAPTURE(starts_high);
    FlashGuard guard;
    const auto at = first_limit(guard, 16, 0.0F, 203.0F, 4.0, starts_high);
    REQUIRE(at);
    CHECK(*at <= 900'000);  // 875 ms, within one image
    // The start of the sequence: its first transition, which the pre-analysis marks in the timeline.
    REQUIRE(guard.danger());
    CHECK(guard.danger()->from_us <= 140'000);
    CHECK(guard.danger()->until_us == *at + kirari::media::kFlashHoldUs);
    CHECK(guard.danger()->last_turn_us == *at);
    CHECK_FALSE(guard.danger()->red);
  }
  FlashGuard slow;
  CHECK_FALSE(first_limit(slow, 16, 0.0F, 203.0F, 3.0));
}

TEST_CASE("flashes: an analysis lost during a run of variations counts", "[flash_guard]") {
  // 3 Hz: six transitions per second, under the threshold. A lost image in the middle can hide two.
  FlashGuard guard;
  bool limited = false;
  for (int i = 0; i < 120; ++i) {
    const std::int64_t pts = i * std::int64_t{16'667};
    if (i == 75) {  // six transitions in the preceding second
      limited = guard.missed(pts) || limited;
      continue;
    }
    limited = guard.push(pts, static_cast<int>(i / 60.0 * 6.0) % 2 == 1 ? 203.0 : 0.0) || limited;
  }
  CHECK(limited);
  // Outside any variation, a lost image triggers nothing.
  FlashGuard calm;
  for (int i = 0; i < 60; ++i) CHECK_FALSE(calm.missed(i * std::int64_t{16'667}));
}

TEST_CASE("flashes: a still frame is not capped when analyses are missing", "[flash_guard]") {
  // The start of a video (black then a fixed test pattern: one transition), then every other analysis lost,
  // as under a loaded GPU. Each lost image used to count as a transition.
  FlashGuard guard;
  bool limited = false;
  for (int i = 0; i < 96; ++i) {
    const std::int64_t pts = i * std::int64_t{41'708};
    if (i > 1 && i % 2 == 0) {
      limited = guard.missed(pts) || limited;
      continue;
    }
    limited = guard.push(pts, i == 0 ? 0.0 : 120.0) || limited;
  }
  CHECK_FALSE(limited);
  // A series of lost images without any analysis: nothing either.
  FlashGuard lost;
  lost.push(0, 0.0);
  lost.push(41'708, 120.0);
  for (int i = 2; i < 48; ++i) CHECK_FALSE(lost.missed(i * std::int64_t{41'708}));
}

namespace {

// Full-screen black and white at 4 Hz (one transition every eighth of a second), 24 fps; every `repeat`-th
// image carries the timestamp of the one before it (a badly stamped TS or MKV). The instant of the first
// ceiling.
std::optional<std::int64_t> first_limit_repeated(int repeat) {
  FlashGuard guard;
  for (int i = 1; i < 72; ++i) {
    const std::int64_t pts = (i % repeat == 0 ? i - 1 : i) * std::int64_t{41'667};
    const bool white = (i * 41'667 / 125'000) % 2 == 1;
    if (guard.push(pts, white ? 200.0 : 0.0)) return pts;
  }
  return std::nullopt;
}

}  // namespace

TEST_CASE("flashes: a repeated pts does not forget the flashes", "[flash_guard]") {
  // A repeated timestamp used to pass for a jump: the history was erased every seven images and the sequence
  // was never judged dangerous.
  const auto at = first_limit_repeated(7);
  REQUIRE(at);
  CHECK(*at < 1'500'000);
  // A lost analysis at a repeated timestamp does not erase anything either.
  FlashGuard guard;
  bool limited = false;
  for (int i = 0; i < 48; ++i) {
    const std::int64_t pts = i * std::int64_t{41'667};
    const bool held = guard.limited();
    if (i % 5 == 4) CHECK(guard.missed(pts - 41'667) == held);
    limited = guard.push(pts, (i * 41'667 / 125'000) % 2 == 1 ? 200.0 : 0.0) || limited;
  }
  CHECK(limited);
}

TEST_CASE("flashes: a jump forward does not count the gap as flashing", "[flash_guard]") {
  // 3 flashes per second for 2.5 s, a jump of 2 s, 1.2 s more: never four seconds of flashes out of five.
  // The gap used to be credited as busy and to complete the long sequence.
  FlashGuard guard;
  bool limited = false;
  const auto push = [&](std::int64_t pts, std::int64_t since) {
    const bool white = ((pts - since) * 6 / 1'000'000) % 2 == 1;
    limited = guard.push(pts, white ? 203.0 : 0.0) || limited;
  };
  for (std::int64_t pts = 0; pts < 2'500'000; pts += 16'667) push(pts, 0);
  for (std::int64_t pts = 4'500'000; pts < 5'700'000; pts += 16'667) push(pts, 4'500'000);
  CHECK_FALSE(limited);
  // Without the gap, five seconds in a row are a long sequence.
  FlashGuard steady;
  bool steady_limited = false;
  for (std::int64_t pts = 0; pts < 5'000'000; pts += 16'667)
    steady_limited = steady.push(pts, (pts * 6 / 1'000'000) % 2 == 1 ? 203.0 : 0.0) || steady_limited;
  CHECK(steady_limited);
}

TEST_CASE("flashes: the darker frame is that of the whole variation (BT.1702)", "[flash_guard]") {
  // 150 to 300 cd/m² by steps of 10 per image, at 120 fps: 4 flashes per second. Each variation starts under
  // 160 cd/m² (rising) or ends there (falling); the pair of images where the sum passes 14 is above 160.
  FlashGuard guard;
  bool limited = false;
  for (int i = 0; i < 240; ++i) {
    const int phase = i % 30;
    const double nits = 150.0 + 10.0 * (phase <= 15 ? phase : 30 - phase);
    limited = guard.push(i * std::int64_t{8'333}, nits) || limited;
  }
  CHECK(limited);
  // Entirely above 160 cd/m²: nothing, like IRIS.
  FlashGuard bright;
  bool bright_limited = false;
  for (int i = 0; i < 240; ++i) {
    const int phase = i % 30;
    const double nits = 170.0 + 10.0 * (phase <= 15 ? phase : 30 - phase);
    bright_limited = bright.push(i * std::int64_t{8'333}, nits) || bright_limited;
  }
  CHECK_FALSE(bright_limited);
}

TEST_CASE("flashes: a tiny opposite difference does not break a variation", "[flash_guard]") {
  // 20 to 60 cd/m² and back by steps of 8, at 120 fps (6 flashes per second); between two steps, texture
  // noise moves every zone by more than 0.5 cd/m² but the mean by 0.2 cd/m² only, against the variation. Each
  // step of 8 alone is under the threshold: the noise used to restart every variation.
  FlashGuard guard;
  bool limited = false;
  for (int i = 0; i < 240; ++i) {
    const int step = (i / 2) % 10;
    const double base = 20.0 + 8.0 * (step <= 5 ? step : 10 - step);
    std::array<float, kFlashZones> zones{};
    for (std::size_t z = 0; z < zones.size(); ++z) {
      // Against the direction of the variation: -0.2 while rising, +0.2 while falling.
      const double against = step < 5 ? -0.2 : 0.2;
      const double noise = i % 2 == 1 ? (z % 2 == 0 ? 1.2 : -1.2) + against : 0.0;
      zones.at(z) = static_cast<float>(base + noise);
    }
    limited = guard.push(i * std::int64_t{8'333}, zones) || limited;
  }
  CHECK(limited);
}

TEST_CASE("flashes: a tenth of the screen over a moving background (F30-01)", "[flash_guard]") {
  // 15 cells out of 144 alternate between 0 and 203 cd/m² at 5 flashes per second; the background lives at
  // 30 ± 2 cd/m² (grain, a pan). The average moves by about 21 cd/m², but a tenth of the screen carries it.
  FlashGuard guard;
  bool limited = false;
  std::uint32_t seed = 12345;
  const auto noise = [&seed] {
    seed = (seed * 1'103'515'245U) + 12'345U;
    return (static_cast<float>((seed >> 16) % 401U) / 100.0F) - 2.0F;  // -2 to +2
  };
  for (int i = 0; i < 240; ++i) {
    const bool on = static_cast<int>(i / 48.0 * 10.0) % 2 == 1;
    FlashCells cells = kirari::media::flat_cells(kFlashCellsW, kFlashCellsH, 30.0F);
    for (float& cell : cells.nits) cell += noise();
    for (std::size_t c = 0; c < 15; ++c) cells.nits.at(c) = on ? 203.0F : 0.0F;
    limited = guard.push(i * std::int64_t{20'833}, cells) || limited;
  }
  CHECK_FALSE(limited);
}

TEST_CASE("flashes: a full-screen flash with a brighter core", "[flash_guard]") {
  // An explosion: a core of 0 to 24 % of the screen between 5 and 200 cd/m², the rest of the screen lit by 14
  // to 30 cd/m² with it, 6 flashes per second. The core raises the average: the rest still carries the flash.
  for (const std::size_t core :
       {std::size_t{0}, std::size_t{15}, std::size_t{22}, std::size_t{29}, std::size_t{35}}) {
    for (const float lit : {14.0F, 20.0F, 30.0F}) {
      FlashGuard guard;
      bool limited = false;
      for (int i = 0; i < 96; ++i) {
        const bool on = (i / 2) % 2 == 1;
        FlashCells cells = kirari::media::flat_cells(kFlashCellsW, kFlashCellsH, on ? 5.0F + lit : 5.0F);
        for (std::size_t c = 0; c < core; ++c) cells.nits.at(c) = on ? 200.0F : 5.0F;
        limited = guard.push(i * std::int64_t{41'667}, cells) || limited;
      }
      INFO(core << " cells of core, the rest lit by " << lit << " cd/m²");
      CHECK(limited);
    }
  }
}
