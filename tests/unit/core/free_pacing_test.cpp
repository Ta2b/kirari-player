// The pacing of Instant mode on a fixed-rate display (FreeInputs::steady, core/free_grid.h): Steady rounds
// the step to a whole number of periods, Highest rate keeps the GPU's average step.
#include <cmath>
#include <cstdint>
#include <map>
#include <random>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "core/free_grid.h"

using namespace kirari::core;

namespace {

constexpr std::int64_t kSourcePeriod = 41'708;  // 23,976 i/s
constexpr std::int64_t kPeriod = 6'061;         // 165 Hz

SourceStamp stamp(std::uint32_t id, std::int64_t pts) {
  return {.id = {id}, .pts_us = pts, .epoch = 0};
}

// The gaps between consecutive frames, in display periods, over `pairs` pairs at step `step_us`.
std::map<std::int64_t, int> gaps(bool steady, std::int64_t step_us, int pairs = 240,
                                 std::int64_t vsync = kPeriod, std::int64_t min_gap = 0) {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const FreeInputs inputs{.min_gap_us = min_gap > 0 ? min_gap : (vsync > 0 ? vsync : kPeriod),
                          .step_us = step_us,
                          .vsync_period_us = vsync,
                          .vsync_origin_us = 777,
                          .steady = steady};
  std::map<std::int64_t, int> out;
  std::int64_t previous = -1;
  for (std::uint32_t k = 1; k <= static_cast<std::uint32_t>(pairs); ++k) {
    const CadenceStep step = grid.push(stamp(k + 1, k * kSourcePeriod), inputs);
    for (const OutputInstant& at : step.instants()) {
      if (previous >= 0) ++out[(*at.pts_us - previous + kPeriod / 2) / kPeriod];
      previous = *at.pts_us;
    }
  }
  return out;
}

}  // namespace

TEST_CASE("Steady cadence: a step of a bit more than a period gives two periods to each frame",
          "[core][free][pacing]") {
  // A recorded session (TemporalFix, 165 Hz): a 6.4 ms step.
  const auto steady = gaps(true, 6'400);
  REQUIRE(steady.size() == 1);
  CHECK(steady.begin()->first == 2);
  // Highest rate, the earlier behavior: mostly one period, sometimes two, in an irregular order.
  const auto highest = gaps(false, 6'400);
  CHECK(highest.at(1) > highest.at(2));
  CHECK(highest.at(2) > 0);
}

TEST_CASE("Steady cadence: nothing changes as long as the step fits in a period", "[core][free][pacing]") {
  CHECK(gaps(true, 5'000) == gaps(false, 5'000));
  CHECK(gaps(true, kPeriod) == gaps(false, kPeriod));
  // A few µs more than the period (content time rounding) stays one period.
  const auto rounding = gaps(true, kPeriod + 20);
  REQUIRE(rounding.size() == 1);
  CHECK(rounding.begin()->first == 1);
}

// A cap of one period and a few µs (rounding) stays one period with Steady pacing.
TEST_CASE("Steady cadence: a ceiling of one period and a few µs keeps one period", "[core][free][pacing]") {
  const auto capped = gaps(true, 5'000, 240, kPeriod, kPeriod + 20);
  REQUIRE(capped.size() == 1);
  CHECK(capped.begin()->first == 1);
}

// The measured display phase moves by a few µs from one pair to the next (rounding of the presentation
// feedback). The last emitted instant, aligned on the old grid, plus one period then falls just after a vsync
// of the new one: without the margin of an eighth of a period, the next instant would skip one.
TEST_CASE("Maximal cadence: a display phase that trembles by 3 µs skips no vsync", "[core][free][pacing]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  std::map<std::int64_t, int> out;
  std::int64_t previous = -1;
  for (std::uint32_t k = 1; k <= 240; ++k) {
    const FreeInputs inputs{.min_gap_us = kPeriod,
                            .step_us = kPeriod,
                            .vsync_period_us = kPeriod,
                            .vsync_origin_us = 777 + (k % 2 == 0 ? 3 : -3)};
    const CadenceStep step = grid.push(stamp(k + 1, k * kSourcePeriod), inputs);
    for (const OutputInstant& at : step.instants()) {
      if (previous >= 0) ++out[(*at.pts_us - previous + kPeriod / 2) / kPeriod];
      previous = *at.pts_us;
    }
  }
  CAPTURE(out);
  REQUIRE_FALSE(out.empty());
  CHECK(out.rbegin()->first == 1);  // one frame at each vsync, none held for two
}

TEST_CASE("Steady cadence: no effect under VRR", "[core][free][pacing]") {
  FreeGrid steady;
  FreeGrid highest;
  steady.push(stamp(1, 0), {});
  highest.push(stamp(1, 0), {});
  for (std::uint32_t k = 1; k <= 48; ++k) {
    const FreeInputs vrr{.min_gap_us = kPeriod, .step_us = 7'300};
    FreeInputs vrr_steady = vrr;
    vrr_steady.steady = true;
    const CadenceStep step_a = steady.push(stamp(k + 1, k * kSourcePeriod), vrr_steady);
    const CadenceStep step_b = highest.push(stamp(k + 1, k * kSourcePeriod), vrr);
    const auto a = step_a.instants();  // seen on the steps, kept alive
    const auto b = step_b.instants();
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) CHECK(a[i].pts_us == b[i].pts_us);
  }
}

TEST_CASE("Steady cadence: the hysteresis comes down only with a margin", "[core][free][pacing]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const auto push = [&](std::uint32_t k, std::int64_t step_us) {
    grid.push(stamp(k + 1, k * kSourcePeriod), FreeInputs{.min_gap_us = kPeriod,
                                                          .step_us = step_us,
                                                          .vsync_period_us = kPeriod,
                                                          .vsync_origin_us = 777,
                                                          .steady = true});
  };
  push(1, 6'400);
  CHECK(grid.steady_periods() == 2);
  push(2, 5'700);  // under one period, but not by enough: the measured step varies
  CHECK(grid.steady_periods() == 2);
  push(3, 5'500);  // under 92 % of a period: one period
  CHECK(grid.steady_periods() == 1);
  push(4, 13'000);  // a heavy scene: three periods at once
  CHECK(grid.steady_periods() == 3);
  grid.reset();
  CHECK(grid.steady_periods() == 1);
}

TEST_CASE("Fixed display: a ceiling between one and two periods keeps its average cadence",
          "[core][free][pacing]") {
  // 144 fps on a fixed 165 Hz display: two periods at each frame gave 82.5 fps.
  const std::int64_t cap = 1'000'000 / 144;
  const auto highest = gaps(false, 3'000, 240, kPeriod, cap);
  int frames = 0;
  std::int64_t periods = 0;
  for (const auto& [n, count] : highest) {
    CHECK(n >= 1);
    frames += count;
    periods += n * count;
  }
  const double mean_us = static_cast<double>(periods * kPeriod) / frames;
  CHECK(mean_us == Catch::Approx(static_cast<double>(cap)).epsilon(0.03));
  CHECK(highest.at(1) > highest.at(2));
  // Steady: a whole number of periods, the smallest that holds the cap.
  const auto steady = gaps(true, 3'000, 240, kPeriod, cap);
  REQUIRE(steady.size() == 1);
  CHECK(steady.begin()->first == 2);
}

// The media clock read at each pair moves by some 20 µs around its line. The phase carried by the grid slides
// against the display, and comes back regularly next to a vsync: the rounding then hesitates between two of
// them.
TEST_CASE("Steady cadence: constant gaps with 20 µs of clock noise", "[core][free][pacing]") {
  constexpr double kMinutes = 10.0;
  const double period = 1e6 / 164.78;
  std::mt19937 rng(7);
  std::normal_distribution<double> noise(0.0, 20.0);
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  int irregular = 0;
  int single = 0;
  double previous = -1.0;
  const auto pairs = static_cast<std::uint32_t>(kMinutes * 60e6 / static_cast<double>(kSourcePeriod));
  for (std::uint32_t k = 1; k <= pairs; ++k) {
    // The vsync near the pair, in content time, with the noise of the reading.
    const double near = std::floor(static_cast<double>(k * kSourcePeriod) / period) * period;
    const double origin = near + noise(rng);
    const FreeInputs inputs{.min_gap_us = std::llround(period),
                            .step_us = 6'500,
                            .vsync_period_us = std::llround(period),
                            .vsync_origin_us = std::llround(origin),
                            .steady = true};
    const CadenceStep step = grid.push(stamp(k + 1, k * kSourcePeriod), inputs);
    for (const OutputInstant& at : step.instants()) {
      const double index = std::round((static_cast<double>(*at.pts_us) - origin + near) / period);
      if (previous >= 0.0 && index - previous != 2.0) ++irregular;
      if (previous >= 0.0 && index - previous < 2.0) ++single;
      previous = index;
    }
  }
  CAPTURE(irregular, single);
  CHECK(irregular <= static_cast<int>(kMinutes));
  CHECK(single == 0);
}
