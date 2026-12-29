#include <cmath>
#include <cstdint>
#include <random>
#include <utility>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "core/clock_pll.h"
#include "core/vblank_clock.h"
#include "core/vsync_index.h"
#include "core/wait_plan.h"

using Catch::Approx;
using namespace kirari::core;

TEST_CASE("vblank: 164.78 Hz found within 0.01 Hz over 2 s with ±0.3 ms of jitter", "[core][present]") {
  const double period = 1e6 / 164.78;
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> jitter(-300.0, 300.0);
  VblankClock clock;
  clock.set_nominal_period(1e6 / 165.0);  // the display announces 165 Hz
  std::int64_t k = 0;
  for (int i = 0; i < 330; ++i) {  // 2 s; only one frame in three is presented
    k += 1 + (i % 3 == 0 ? 1 : 0);
    const auto visible =
        static_cast<std::int64_t>(5'000'000.0 + period * static_cast<double>(k) + jitter(rng));
    clock.observe(visible, static_cast<std::uint64_t>(i), visible - 12'000);
  }
  CHECK(clock.hz() == Approx(164.78).margin(0.01));
  CHECK(clock.output_latency_us() == 12'000);
  const auto grid = clock.grid();
  REQUIRE(grid.has_value());
  CHECK(grid->period_us == Approx(period).margin(0.1));
}

TEST_CASE("vblank: without enough observations, no grid", "[core][present]") {
  VblankClock clock;
  for (int i = 0; i < 5; ++i) clock.observe(1'000'000 + i * 16'667, static_cast<std::uint64_t>(i), 0);
  CHECK_FALSE(clock.grid().has_value());
  CHECK(clock.hz() == 0.0);
  CHECK(clock.output_latency_us() == 0);
}

TEST_CASE("vsync: no 1-2-1 alternation near the middle, ±0.3 ms jitter at 60 Hz", "[core][present]") {
  const double period = 16'666.67;
  std::mt19937 rng(11);
  std::uniform_real_distribution<double> jitter(-300.0, 300.0);
  VsyncPicker picker;
  std::int64_t previous = 0;
  std::int64_t previous_gap = 0;
  int decreases = 0;
  int gaps_bad = 0;
  int repeats = 0;  // two equal gaps in a row: the 3-2 pattern broken
  // 24 fps: one frame every 2.5 vblanks, one in two near the middle. 10 min.
  for (int i = 0; i < 14'400; ++i) {
    const double x = 2.5 * i + jitter(rng) / period;
    const std::int64_t k = picker.pick(x);
    if (i > 0) {
      if (k < previous) ++decreases;
      const std::int64_t gap = k - previous;
      if (gap != 2 && gap != 3) ++gaps_bad;
      if (gap == previous_gap) ++repeats;
      previous_gap = gap;
    }
    previous = k;
  }
  CHECK(decreases == 0);
  CHECK(gaps_bad == 0);
  CHECK(repeats == 0);
  // A slow drift crosses the middle: the rounding direction changes once, not at each jitter.
  VsyncPicker drifting;
  int flips = 0;
  std::int64_t last_offset = -1;
  for (int i = 0; i < 2'000; ++i) {
    const double fraction = 0.3 + 0.4 * i / 2'000.0;  // from 0.3 to 0.7
    const std::int64_t offset = drifting.pick(100.0 + fraction + jitter(rng) / period) - 100;
    if (last_offset >= 0 && offset != last_offset) ++flips;
    last_offset = offset;
  }
  CHECK(flips == 1);
}

TEST_CASE("PLL: the jitter is filtered, a jump is realigned, a drift followed", "[core][clock]") {
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> jitter(-2000.0, 2000.0);
  ClockPll pll;
  double raw = 0.0;
  double filtered = 0.0;
  for (int i = 0; i < 2000; ++i) {
    const double m = jitter(rng);
    const auto out = pll.update(m, 20'000.0);
    if (i >= 200) {
      raw += m * m;
      filtered += out.offset_us * out.offset_us;
    }
  }
  CHECK(std::sqrt(filtered) < std::sqrt(raw) / 3.0);
  const auto jump = pll.update(50'000.0, 20'000.0);  // 50 ms jump: resynced at once
  CHECK(jump.offset_us == Approx(50'000.0));
  ClockPll drift;
  double error = 0.0;
  for (int i = 0; i < 400; ++i) {  // 0.1 % drift, a reading every 20 ms
    const double m = 20.0 * i;
    error = std::abs(drift.update(m, 20'000.0).offset_us - m);
  }
  CHECK(error < 100.0);
  CHECK(drift.update(8000.0, 20'000.0).speed <= 1.0005);
}

// The first reading after a one-second pause only counts as kMaxIntervalUs; otherwise the integral gain would
// receive fifty times its share of a single offset.
TEST_CASE("PLL: a long interval counts as kMaxIntervalUs", "[core][clock]") {
  const auto after = [](double interval_us) {
    ClockPll pll;
    static_cast<void>(pll.update(0.0, 20'000.0));
    return pll.update(1'000.0, interval_us);
  };
  const auto paused = after(1'000'000.0);
  const auto capped = after(ClockPll::kMaxIntervalUs);
  CHECK(paused.offset_us == Approx(capped.offset_us));
  CHECK(paused.speed == Approx(capped.speed));
  CHECK(capped.offset_us == Approx(ClockPll::kKp * 5.0 * 1'000.0));  // half the offset, not all of it
}

TEST_CASE("wait: coarse until 1.5 ms before the deadline, then precise", "[core][present]") {
  CHECK(wait_plan(0, 10'000).coarse_ms == 8);
  CHECK(wait_plan(0, 10'000).precise_until_us == 10'000);
  CHECK(wait_plan(0, 1'000).coarse_ms == 0);
  CHECK(wait_plan(5'000, 1'000).coarse_ms == 0);
  // Windows: 2.5 ms of margin, Sleep slipping by 1 to 2 ms.
  CHECK(wait_plan(0, 10'000, kWaitMarginWideUs).coarse_ms == 7);
  CHECK(wait_plan(0, 3'600, kWaitMarginWideUs).coarse_ms == 1);
  CHECK(wait_plan(0, 4'000, kWaitMarginMacUs).coarse_ms == 0);  // the loop's usual wait: precise throughout
}

namespace {

// Presentations on a new frame: 23.976 fps on a display at `hz`, each at the first vblank after its deadline
// (every 6 or 7 vblanks at 144 Hz), at ±jitter µs.
void feed_on_demand(VblankClock& clock, double hz, int frames, double jitter_us, std::int64_t from_us = 0) {
  const double period = 1e6 / hz;
  const double frame = 1e6 * 1001.0 / 24000.0;
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> jitter(-jitter_us, jitter_us);
  for (int i = 0; i < frames; ++i) {
    const double due = frame * static_cast<double>(i);
    const double vblank = std::ceil(due / period) * period;
    clock.observe(from_us + 7'000'000 + static_cast<std::int64_t>(std::llround(vblank + jitter(rng))),
                  static_cast<std::uint64_t>(i), 0);
  }
}

}  // namespace

TEST_CASE("A12-01: presentations at the new frame, the grid keeps the display's period", "[core][present]") {
  for (const double hz : {60.0, 120.0, 144.0, 164.78}) {
    VblankClock clock;
    clock.set_nominal_period(1e6 / std::round(hz));  // the display announces 60, 120, 144 or 165 Hz
    feed_on_demand(clock, hz, 240, 150.0);           // ten seconds from zero
    INFO("display at " << hz << " Hz");
    CHECK(clock.hz() == Approx(hz).margin(0.01));
  }
}

TEST_CASE("vblank: without an announced period, no grid", "[core][present]") {
  // Nothing says whether a seen gap counts one vblank or several: the grid would learn the content rate.
  VblankClock clock;
  feed_on_demand(clock, 144.0, 240, 0.0);
  CHECK_FALSE(clock.grid().has_value());
  CHECK(clock.hz() == 0.0);
  // The display announces itself afterwards: the grid is built on the following dates.
  clock.set_nominal_period(1e6 / 144.0);
  feed_on_demand(clock, 144.0, 120, 0.0, 11'000'000);
  CHECK(clock.hz() == Approx(144.0).margin(0.05));
}

// The interface stops presenting during a pause: the display has not changed, its grid still counts. Without
// it, the choice of the frame falls back on a threshold until enough dates have come back.
TEST_CASE("vblank: the grid survives a pause of 11 s", "[core][present]") {
  const double period = 1e6 / 119.88;
  std::mt19937 rng(13);
  std::uniform_real_distribution<double> jitter(-100.0, 100.0);
  const auto date = [&](std::int64_t k) {
    return static_cast<std::int64_t>(
        std::llround(1'000'000.0 + period * static_cast<double>(k) + jitter(rng)));
  };
  VblankClock clock;
  clock.set_nominal_period(1e6 / 120.0);
  for (int k = 0; k < 256; ++k) clock.observe(date(5 * k), static_cast<std::uint64_t>(k), 0);
  const auto resumed = static_cast<std::int64_t>(5 * 255 + std::llround(11e6 / period));
  clock.observe(date(resumed), 256, 0);
  CHECK(clock.samples() >= 120);
  const auto grid = clock.grid();
  REQUIRE(grid.has_value());
  const double index = grid->index_of(1'000'000.0 + period * static_cast<double>(resumed));
  CHECK(std::abs(index - std::round(index)) < 0.3);
}

TEST_CASE("vblank: a display moved during the pause gets its grid back", "[core][present]") {
  const double period = 1e6 / 60.0;
  VblankClock clock;
  clock.set_nominal_period(period);
  const auto date = [&](double k) {
    return static_cast<std::int64_t>(std::llround(1'000'000.0 + period * k));
  };
  for (int k = 0; k < 256; ++k) clock.observe(date(k), static_cast<std::uint64_t>(k), 0);
  // Half a period off the old grid: set aside, then the new dates make the grid.
  for (int k = 0; k < 64; ++k)
    clock.observe(date(255 + 660 + 0.5 + k), static_cast<std::uint64_t>(256 + k), 0);
  const auto grid = clock.grid();
  REQUIRE(grid.has_value());
  const double index = grid->index_of(static_cast<double>(date(255 + 660 + 0.5 + 64)));
  CHECK(std::abs(index - std::round(index)) < 0.05);
}

TEST_CASE("A12-01: a date outside the grid is set aside, another mode starts over", "[core][present]") {
  const double period = 1e6 / 144.0;
  VblankClock clock;
  clock.set_nominal_period(period);
  for (int k = 0; k < 64; ++k)
    clock.observe(1'000'000 + static_cast<std::int64_t>(std::llround(period * 6 * k)),
                  static_cast<std::uint64_t>(k), 0);
  const std::size_t kept = clock.samples();
  // Midway between two vblanks (the time of a submission, not of a display): dropped.
  clock.observe(1'000'000 + static_cast<std::int64_t>(std::llround(period * (6 * 63 + 2.5))), 99, 0);
  CHECK(clock.samples() == kept);
  CHECK(clock.hz() == Approx(144.0).margin(0.01));
  // The display switches to 60 Hz: the earlier dates no longer count.
  clock.set_nominal_period(1e6 / 60.0);
  CHECK(clock.samples() == 0);
  CHECK_FALSE(clock.grid().has_value());
  // A sequence of dates that do not fit the announced grid never makes a wrong grid.
  VblankClock wrong;
  wrong.set_nominal_period(1e6 / 60.0);
  for (int k = 0; k < 200; ++k)
    wrong.observe(1'000'000 + static_cast<std::int64_t>(std::llround(period * 1.37 * k)),
                  static_cast<std::uint64_t>(k), 0);
  if (const auto grid = wrong.grid()) CHECK(std::abs(grid->period_us * 60.0 / 1e6 - 1.0) <= 0.02);
}

namespace {

// The proposed speed (extremes after convergence) for a constant drift, readings every interval_us of which
// one in `lose_every` is lost (0: none).
std::pair<double, double> pll_speed_range(double drift, double interval_us, int lose_every) {
  ClockPll pll;
  double t = 0.0;
  double last = 0.0;
  double low = 2.0;
  double high = 0.0;
  for (int i = 0; i < 6000; ++i) {
    t += interval_us;
    if (lose_every > 0 && i % lose_every == 0) continue;  // lost reading: the next one covers two steps
    const double speed = pll.update(drift * t, t - last).speed;
    last = t;
    if (i >= 4000) {
      low = std::min(low, speed);
      high = std::max(high, speed);
    }
  }
  return {low, high};
}

}  // namespace

TEST_CASE("A12-11: the audio PLL is tuned in time, not in readings", "[core][clock]") {
  const double drift = 100e-6;  // 100 ppm
  // 10 ms (WASAPI) and 21.3 ms (PipeWire quantum of 1,024 frames), with and without a lost reading: the
  // proposed speed equals the drift within 1 ppm.
  for (const double interval : {10'000.0, 21'333.0}) {
    for (const int lose_every : {0, 3}) {
      const auto [low, high] = pll_speed_range(drift, interval, lose_every);
      INFO("interval " << interval << " µs, one read lost every " << lose_every);
      CHECK(low == Approx(1.0 + drift).margin(1e-6));
      CHECK(high == Approx(1.0 + drift).margin(1e-6));
    }
  }
  // Same time constant whatever the device: after a 5 ms step, the filtered offset has covered the same share
  // of the way after half a second.
  const auto after_step = [](double interval) {
    ClockPll pll;
    pll.update(0.0, interval);
    double out = 0.0;
    for (double t = interval; t <= 500'000.0; t += interval) out = pll.update(5'000.0, interval).offset_us;
    return out;
  };
  CHECK(after_step(10'000.0) == Approx(after_step(21'333.0)).margin(250.0));
}
