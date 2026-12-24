// Fast mode: the service time estimate no longer freezes above the source spacing. Before, only pairs of two
// frames measured it; a GPU hitch carried it above a pair, no pair had two frames any more, and interpolation
// stopped for the session.
#include <cstdint>

#include <catch2/catch_test_macros.hpp>

#include "core/free_grid.h"
#include "core/free_rate.h"

using namespace kirari::core;

namespace {

constexpr std::int64_t kSourcePeriod = 41'708;  // 23,976 i/s

SourceStamp stamp(std::uint32_t id, std::int64_t pts) {
  return {.id = {id}, .pts_us = pts, .epoch = 0};
}

struct Played {
  int pairs_of_two = 0;   // pairs of at least two frames
  int lone = 0;           // pairs with one interpolated frame
  int starved = 0;        // pairs reduced to their source by the step
  std::int64_t step = 0;  // the step at the end
};

// Plays `seconds` of 23.976 fps: the grid plans on the step of `rate`, each computed frame costs `image_us`
// of GPU. `ready_lag_us`: how far the predicted clock is ahead of the left source (GPU late).
Played play(FreeRate& rate, FreeGrid& grid, std::uint32_t& id, std::int64_t& now, int seconds,
            std::int64_t image_us, std::int64_t min_gap_us = 6'061, std::int64_t ready_lag_us = INT64_MIN) {
  Played out;
  const int pairs = seconds * 24;
  for (int i = 0; i < pairs; ++i) {
    ++id;
    now += kSourcePeriod;
    const std::int64_t d = static_cast<std::int64_t>(id) * kSourcePeriod;
    const FreeInputs inputs{
        .ready_us = ready_lag_us == INT64_MIN ? INT64_MIN : d - kSourcePeriod + ready_lag_us,
        .min_gap_us = min_gap_us,
        .step_us = rate.step_us(now)};
    const CadenceStep step = grid.push(stamp(id, d), inputs);
    REQUIRE(step.event == GridEvent::Pair);
    const int images = static_cast<int>(step.instants().size());
    const bool interpolated = !step.instants().front().is_source();
    if (grid.starved()) {
      ++out.starved;
      rate.starved(now);
    } else if (images >= 2 || interpolated) {
      images >= 2 ? ++out.pairs_of_two : ++out.lone;
      rate.cost(images, images * image_us, now);
    }
  }
  out.step = rate.step_us(now);
  return out;
}

struct Session {
  FreeRate rate;
  FreeGrid grid;
  std::uint32_t id = 0;
  std::int64_t now = 10'000'000;
  Session() {
    rate.set_min_gap(6'061);
    grid.push(stamp(0, 0), {});
  }
};

}  // namespace

TEST_CASE("free rate: a GPU hiccup does not cut the interpolation for the session", "[free]") {
  Session s;
  play(s.rate, s.grid, s.id, s.now, 2, 10'000);
  CHECK(s.rate.step_us(s.now) == 11'000);
  // An isolated hitch (one pair at 100 ms per frame) only counts at twice the estimate (kRiseCap).
  s.rate.cost(2, 200'000, s.now);
  CHECK(s.rate.step_us(s.now) == 17'600);
  // A hitch that lasts, five pairs in a row: the step exceeds the source spacing.
  for (int k = 0; k < 4; ++k) s.rate.cost(2, 200'000, s.now);
  CHECK(s.rate.step_us(s.now) > kSourcePeriod);
  // The first second: pairs with one frame, measured or starved, bring the step down.
  const Played first = play(s.rate, s.grid, s.id, s.now, 1, 10'000);
  CHECK(first.lone + first.starved > 0);
  CHECK(first.step < kSourcePeriod);
  // One minute later: the step from before the hitch, all pairs interpolated.
  const Played later = play(s.rate, s.grid, s.id, s.now, 60, 10'000);
  CHECK(later.step <= 11'100);
  CHECK(later.starved == 0);
  CHECK(later.pairs_of_two == 60 * 24);
}

TEST_CASE("free rate: a hiccup at the measurement ceiling is caught up too", "[free]") {
  // The step exceeds four pairs: every instant is brought back to the source (a quarter step), no
  // interpolated frame measures anything any more. Only starved pairs bring the estimate down.
  Session s;
  play(s.rate, s.grid, s.id, s.now, 2, 10'000);
  for (int k = 0; k < 10; ++k) s.rate.cost(2, 2 * FreeRate::kMaxSampleUs, s.now);
  CHECK(s.rate.step_us(s.now) > 4 * kSourcePeriod);
  const Played after = play(s.rate, s.grid, s.id, s.now, 2, 10'000);
  CHECK(after.starved > 0);
  CHECK(after.step < kSourcePeriod / 2);
}

TEST_CASE("free rate: a really slow GPU is not taken for a hiccup", "[free]") {
  // 60 ms per interpolated frame: more than a pair. One pair in two carries an interpolated frame, then its
  // source in place of the instant past it; these hold the estimate high, the starved pairs between them
  // probe it without letting it run away.
  Session s;
  s.rate.cost(2, 2 * 60'000, s.now);
  const Played slow = play(s.rate, s.grid, s.id, s.now, 30, 60'000);
  CHECK(slow.pairs_of_two > 0);
  CHECK(slow.starved > 0);
  CHECK(s.rate.info(s.now).service_us >= 30'000);
}

TEST_CASE("free rate: the measurements are ignored during the resume, the starved pair too", "[free]") {
  FreeRate rate;
  const std::int64_t now = 10'000'000;
  rate.cost(2, 2 * 50'000, now);
  rate.settle(now);
  rate.starved(now + 1'000);
  rate.cost(1, 5'000, now + 1'000);
  CHECK(rate.info(now + 1'000).service_us == 50'000);
  rate.starved(now + FreeRate::kSettleUs);
  CHECK(rate.info(now + FreeRate::kSettleUs).service_us == 44'000);
}

TEST_CASE("free rate: the starved pair in strong motion lowers the time that set its gap", "[free]") {
  FreeRate rate;
  const std::int64_t now = 10'000'000;
  rate.cost(2, 2 * 10'000, now);
  rate.cost(2, 2 * 50'000, now, true);
  rate.starved(now, true);
  CHECK(rate.need_us(now, true) == 48'400);  // 44 ms × kMargin
  CHECK(rate.info(now).service_us == 10'000);
  // Without a heavy measurement, the spacing comes from the calm time × kHeavyGuess: that is what comes down.
  FreeRate guess;
  guess.cost(2, 2 * 30'000, now);
  guess.starved(now, true);
  CHECK(guess.info(now).service_us == 26'400);
}

TEST_CASE("free grid: starved by the step only, not by the clock or by a cut", "[free]") {
  // The carried step exceeds the pair: the source alone, while an instant fit.
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const FreeInputs wide{.ready_us = INT64_MIN, .min_gap_us = 6'061, .step_us = 70'400};
  grid.push(stamp(2, kSourcePeriod), wide);  // an instant at 6 ms, the next deadline at 76 ms
  CHECK_FALSE(grid.starved());
  const CadenceStep none = grid.push(stamp(3, 2 * kSourcePeriod), wide);
  REQUIRE(none.instants().size() == 1);
  CHECK(none.instants()[0].is_source());
  CHECK(grid.starved());
  // The GPU is late: the predicted clock is already at the right source. It is not the step.
  FreeGrid late;
  late.push(stamp(1, 0), {});
  const FreeInputs behind{.ready_us = kSourcePeriod - 2'000, .min_gap_us = 6'061, .step_us = 9'000};
  const CadenceStep only = late.push(stamp(2, kSourcePeriod), behind);
  REQUIRE(only.instants().size() == 1);
  CHECK(only.instants()[0].is_source());
  CHECK_FALSE(late.starved());
  // Without a service time measurement, nothing to bring down.
  FreeGrid unknown;
  unknown.push(stamp(1, 0), {});
  unknown.push(stamp(2, kSourcePeriod), {.ready_us = kSourcePeriod - 2'000, .min_gap_us = 6'061});
  CHECK_FALSE(unknown.starved());
  // The origin of an epoch: never starved.
  CHECK(grid.push(SourceStamp{.id = {9}, .pts_us = 0, .epoch = 1}, wide).event == GridEvent::NewEpoch);
  CHECK_FALSE(grid.starved());
}
