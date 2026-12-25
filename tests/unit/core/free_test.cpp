// Fast mode: the free grid (core/free_grid.h) and the back-pressure regulation (core/free_rate.h).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <random>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "core/free_grid.h"
#include "core/free_rate.h"
#include "core/vsync_phase.h"

using namespace kirari::core;

namespace {

SourceStamp stamp(std::uint32_t id, std::int64_t pts, std::uint32_t epoch = 0) {
  return {.id = {id}, .pts_us = pts, .epoch = epoch};
}

constexpr std::int64_t kSourcePeriod = 41'708;  // 23,976 i/s

}  // namespace

TEST_CASE("free grid: the origin emits the source alone", "[free]") {
  FreeGrid grid;
  const CadenceStep step = grid.push(stamp(1, 0), {});
  CHECK(step.event == GridEvent::Start);
  REQUIRE(step.instants().size() == 1);
  CHECK(step.instants()[0].is_source());
  CHECK(step.instants()[0].pts_us == 0);
}

TEST_CASE("free grid: instants in (g, d], strictly increasing, gap at least the step", "[free]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const FreeInputs inputs{.ready_us = INT64_MIN, .min_gap_us = 6'000, .step_us = 9'000};
  const CadenceStep step = grid.push(stamp(2, kSourcePeriod), inputs);
  REQUIRE(step.event == GridEvent::Pair);
  const auto instants = step.instants();
  // 6, 15, 24 and 33 ms: the GPU step; then the source, which costs no inference, rather than an instant
  // past it.
  REQUIRE(instants.size() == 5);
  CHECK(instants[4].is_source());
  CHECK(*instants[4].pts_us == kSourcePeriod);
  std::int64_t previous = 0;
  for (std::size_t i = 0; i < 4; ++i) {
    const std::int64_t pts = *instants[i].pts_us;
    CHECK(pts > previous);
    CHECK(pts <= kSourcePeriod);
    CHECK(instants[i].t.den == kSourcePeriod);
    CHECK(instants[i].t.num == pts);
    CHECK(pts - previous == (i == 0 ? 6'000 : 9'000));
    previous = pts;
  }
}

TEST_CASE("free grid: a step of half a pair shows the source with one inference", "[free]") {
  // RIFE or GMFSS at about 19 ms an instant, 23.976 fps, VRR: the step is about half a pair. Each pair after
  // the first shows one interpolated instant and the source, not two instants with the phase of the origin.
  for (const std::int64_t step_us : {std::int64_t{20'854}, std::int64_t{21'000}}) {
    CAPTURE(step_us);
    FreeGrid grid;
    grid.push(stamp(1, 0), {});
    const FreeInputs inputs{.min_gap_us = 6'061, .step_us = step_us};
    grid.push(stamp(2, kSourcePeriod), inputs);
    for (std::uint32_t k = 2; k <= 40; ++k) {
      const CadenceStep step = grid.push(stamp(k + 1, k * kSourcePeriod), inputs);
      const auto instants = step.instants();
      REQUIRE(instants.size() == 2);
      CHECK_FALSE(instants[0].is_source());
      CHECK(instants[1].is_source());
      CHECK(*instants[1].pts_us == k * kSourcePeriod);
    }
  }
}

TEST_CASE("free grid: an instant very close to the right source becomes the source", "[free]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const FreeInputs inputs{.ready_us = 40'000, .min_gap_us = 6'000, .step_us = 9'000};
  const CadenceStep step = grid.push(stamp(2, kSourcePeriod), inputs);
  REQUIRE(step.instants().size() == 1);
  CHECK(step.instants()[0].is_source());
  CHECK(*step.instants()[0].pts_us == kSourcePeriod);
  // The next pair starts one step further.
  const CadenceStep next = grid.push(stamp(3, 2 * kSourcePeriod), inputs);
  CHECK(*next.instants()[0].pts_us == kSourcePeriod + 9'000);
}

TEST_CASE("free grid: never before the predicted clock", "[free]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const FreeInputs inputs{.ready_us = 20'000, .min_gap_us = 6'000, .step_us = 8'000};
  const CadenceStep step = grid.push(stamp(2, kSourcePeriod), inputs);
  for (const OutputInstant& at : step.instants()) {
    if (!at.is_source()) CHECK(*at.pts_us >= 20'000);
  }
  CHECK(step.instants().size() >= 2);
}

TEST_CASE("free grid: a pair already past only emits the source", "[free]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const FreeInputs inputs{.ready_us = kSourcePeriod + 5'000, .min_gap_us = 6'000, .step_us = 8'000};
  const CadenceStep step = grid.push(stamp(2, kSourcePeriod), inputs);
  REQUIRE(step.instants().size() == 1);
  CHECK(step.instants()[0].is_source());
}

TEST_CASE("free grid: without a measurement, two instants per pair; kMaxInstantsPerPair at most", "[free]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const CadenceStep two = grid.push(stamp(2, kSourcePeriod), FreeInputs{.min_gap_us = 1'000});
  REQUIRE(two.instants().size() == 3);  // two instants, then the source in place of the one past it
  CHECK_FALSE(two.instants()[1].is_source());
  CHECK(two.instants()[2].is_source());
  // A tiny step: a pair is bounded to kMaxInstantsPerPair instants, and reaches them.
  std::size_t most = 0;
  for (std::uint32_t k = 2; k < 6; ++k) {
    const FreeInputs tiny{.min_gap_us = 1, .step_us = 10};
    most = std::max(most, grid.push(stamp(k + 1, k * kSourcePeriod), tiny).instants().size());
  }
  CHECK(most == kMaxInstantsPerPair);
}

TEST_CASE("free grid: the engine bounds the instants per pair and tau stays in ]0, 1[", "[free]") {
  for (const std::size_t limit : {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{6}}) {
    FreeGrid grid;
    grid.push(stamp(1, 0), {});
    for (std::uint32_t k = 1; k <= 30; ++k) {
      const FreeInputs inputs{.min_gap_us = 1'000, .step_us = 2'000, .max_instants = limit};
      const CadenceStep step = grid.push(stamp(k + 1, k * kSourcePeriod), inputs);
      CHECK(step.instants().size() <= limit);
      CHECK(step.instants().size() >= 1);
      for (const OutputInstant& at : step.instants()) {
        const double tau = static_cast<double>(at.t.num) / static_cast<double>(at.t.den);
        CHECK(tau > 0.0);
        CHECK(tau <= 1.0);
        if (!at.is_source()) CHECK(tau < 1.0);
      }
    }
  }
}

TEST_CASE("free grid: the phase carries over from one pair to the next", "[free]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const FreeInputs inputs{.min_gap_us = 6'000, .step_us = 13'000};
  std::int64_t previous = 0;
  std::int64_t worst = 0;
  for (std::uint32_t k = 1; k <= 20; ++k) {
    const CadenceStep step = grid.push(stamp(k + 1, k * kSourcePeriod), inputs);
    for (const OutputInstant& at : step.instants()) {
      const std::int64_t pts = *at.pts_us;
      CHECK(pts > previous);
      worst = std::max(worst, pts - previous);
      previous = pts;
    }
  }
  // No hole larger than the step: the phase continues across the sources.
  CHECK(worst <= 13'000 + 13'000 / 4);
}

TEST_CASE("free grid: pts that does not increase or a new epoch: origin", "[free]") {
  FreeGrid grid;
  grid.push(stamp(1, 1'000), {});
  CHECK(grid.push(stamp(2, 1'000), {}).event == GridEvent::PtsNotIncreasing);
  CHECK(grid.push(stamp(3, 500, 1), {}).event == GridEvent::NewEpoch);
  CHECK(grid.push(stamp(4, 400, 0), {}).event == GridEvent::Stale);
  CHECK(grid.push(SourceStamp{.id = {5}, .pts_us = std::nullopt, .epoch = 1}, {}).event ==
        GridEvent::InvalidPts);
  CHECK(grid.flush(0).error().code == kirari::RefusalCode::SequenceOrder);
}

TEST_CASE("free rate: the step follows the measured service time with a 10% margin", "[free]") {
  FreeRate rate;
  rate.set_min_gap(6'000);
  rate.reset(0);
  CHECK(rate.step_us(1'000'000) == 0);  // no measurement
  const std::int64_t now = 5'000'000;
  rate.cost(4, 4 * 10'000, now);
  CHECK(rate.step_us(now) == 11'000);
  // A cost lower than the minimum spacing: the display bounds.
  FreeRate fast;
  fast.set_min_gap(6'000);
  fast.cost(4, 4 * 2'000, now);
  CHECK(fast.step_us(now) == 6'000);
  // A lone interpolated frame is measured too (free_starved_test.cpp).
  FreeRate lone;
  lone.cost(1, 50'000, now);
  CHECK(lone.step_us(now) == 55'000);
  // Startup: each measurement counts, bounded to half a pair, and the estimate follows it halfway downward
  // too.
  FreeRate start;
  start.set_min_gap(6'000);
  start.reset(0);
  start.cost(1, 80'000, 100'000);  // a warming pass
  CHECK(start.info(100'000).service_us == 20'000);
  start.cost(4, 4 * 3'000, 200'000);
  CHECK(start.info(200'000).service_us == 11'500);
  for (int i = 0; i < 10; ++i) start.cost(4, 4 * 3'000, 300'000);
  CHECK(start.step_us(300'000) == 6'000);  // the display bounds from the first second
}

TEST_CASE("free rate: rises fast, falls slowly", "[free]") {
  FreeRate rate;
  const std::int64_t now = 5'000'000;
  rate.cost(2, 2 * 10'000, now);
  rate.cost(2, 2 * 20'000, now);
  CHECK(rate.info(now).service_us >= 16'000);  // a heavy scene goes through almost at once
  FreeRate slow;
  slow.cost(2, 2 * 20'000, now);
  slow.cost(2, 2 * 10'000, now);
  CHECK(slow.info(now).service_us >= 18'000);  // and a light scene settles slowly
}

TEST_CASE("free rate: an isolated hiccup does not make the gap jump", "[free]") {
  // Log of a real playback: 6.1 ms per frame, then a pass at 66 ms (the GPU leaving a still shot).
  FreeRate rate;
  rate.set_min_gap(6'061);
  const std::int64_t now = 5'000'000;
  for (int k = 0; k < 20; ++k) rate.cost(2, 2 * 5'000, now);
  rate.cost(2, 2 * 66'000, now);
  CHECK(rate.info(now).service_us == 8'000);  // 5 + 0.6 × (10 − 5) ms: at twice, not at 66 ms
  CHECK(rate.step_us(now) == 8'800);
  // A heavy scene that lasts doubles at each pair: 40 ms reached in four pairs.
  for (int k = 0; k < 4; ++k) rate.cost(2, 2 * 40'000, now);
  CHECK(rate.info(now).service_us > 30'000);
}

TEST_CASE("free rate: a pass after a still shot does not raise the gap", "[free]") {
  // Log of a real playback: 6.1 ms per frame, then passes of 24 to 44 ms, each after a still shot, while
  // holding the drawings.
  FreeRate rate;
  rate.set_min_gap(6'061);
  std::int64_t now = 5'000'000;
  for (int k = 0; k < 20; ++k, now += 20'000) rate.cost(2, 2 * 5'000, now);
  for (int k = 0; k < 5; ++k) {
    now += 2'000'000;
    rate.cost(2, 2 * 40'000, now);
  }
  CHECK(rate.info(now).service_us == 5'000);
  // A heavy scene chains its pairs: from the second one, the estimate rises.
  rate.cost(2, 2 * 40'000, now + 20'000);
  CHECK(rate.info(now).service_us == 8'000);
}

TEST_CASE("free rate: the losses of a pass after a still shot do not push the pressure", "[free]") {
  FreeRate rate;
  rate.set_min_gap(6'061);
  std::int64_t now = 5'000'000;
  for (int k = 0; k < 20; ++k, now += 20'000) rate.cost(2, 2 * 5'000, now);
  now += 2'000'000;
  rate.cost(2, 2 * 60'000, now);  // the GPU leaves its idle clocks: frames are missed
  rate.missed(now + 400'000, 5);
  CHECK(rate.pressure(now + 400'000) == 1.0);
  CHECK(rate.info(now + 400'000).lost == 5);
  // Losses that last, far from this pair, push it.
  for (int k = 0; k < 50; ++k) rate.cost(2, 2 * 5'000, now + 400'000 + k * 20'000);
  rate.missed(now + 1'500'000, 1);
  CHECK(rate.pressure(now + 1'500'000) > 1.0);
}

TEST_CASE("free rate: the announced strong motion is planned on its own service time", "[free]") {
  FreeRate rate;
  rate.set_min_gap(1'000);
  const std::int64_t now = 5'000'000;
  rate.cost(6, 6 * 3'000, now);  // calm pairs: the middle and the poses
  CHECK(rate.step_us(now) == 3'300);
  // No heavy pair measured yet: the calm one × kHeavyGuess.
  CHECK(rate.step_us(now, true) == 6'600);
  rate.cost(6, 6 * 9'000, now, true);  // RIFE at every instant
  CHECK(rate.step_us(now, true) == 9'900);
  CHECK(rate.step_us(now) == 3'300);  // calm pairs keep their time
  // A heavy pair is never planned tighter than a calm one.
  FreeRate odd;
  odd.cost(2, 2 * 8'000, now);
  odd.cost(2, 2 * 2'000, now, true);
  CHECK(odd.step_us(now, true) == odd.step_us(now));
}

TEST_CASE("free rate: the back-pressure widens right away and only relaxes after 1 s", "[free]") {
  FreeRate rate;
  const std::int64_t t0 = 5'000'000;
  rate.cost(2, 2 * 10'000, t0);
  const std::int64_t calm = rate.step_us(t0);
  rate.missed(t0, 1);
  const std::int64_t pressed = rate.step_us(t0);
  CHECK(pressed > calm);
  CHECK(rate.step_us(t0 + 900'000) == pressed);   // nothing moves before 1 s
  CHECK(rate.step_us(t0 + 4'000'000) < pressed);  // then it relaxes
  CHECK(rate.step_us(t0 + 60'000'000) == calm);   // down to calm
  for (int i = 0; i < 30; ++i) rate.missed(t0 + 1'000 * i, 5);
  CHECK(rate.pressure(t0 + 30'000) <= FreeRate::kPressureMax);
}

// A burst counts at most five losses; otherwise a single stutter would carry the pressure to the cap.
TEST_CASE("free rate: a burst of twenty losses counts only as five", "[free]") {
  FreeRate rate;
  rate.missed(5'000'000, 20);
  CHECK(rate.pressure(5'000'000) == Catch::Approx(std::pow(FreeRate::kPressureStep, 5.0)));
  CHECK(rate.pressure(5'000'000) < FreeRate::kPressureMax);
  CHECK(rate.info(5'000'000).lost == 20);  // the log's count is whole
}

// A seek during startup does not shorten the warm-up.
TEST_CASE("free rate: a settle does not shorten a longer wait", "[free]") {
  FreeRate rate;
  rate.reset(0);  // startup ignores losses for kStartUs
  rate.settle(1'000'000);
  rate.missed(3'000'000, 1);  // after the settle, but during startup
  CHECK(rate.pressure(3'000'000) == 1.0);
  rate.missed(FreeRate::kStartUs + 1, 1);
  CHECK(rate.pressure(FreeRate::kStartUs + 1) > 1.0);
}

TEST_CASE("free: ten simulated minutes, GPU from 67 to 55 then 120 fps, without drift or delay", "[free]") {
  // Synthetic master clock at speed 1. The GPU serves the frames one by one; the pair is prepared 120 ms
  // before its pts (decode queue), the video delay is the service time of one frame.
  FreeGrid grid;
  FreeRate rate;
  const std::int64_t min_gap = 6'060;  // 165 Hz
  rate.set_min_gap(min_gap);
  rate.reset(0);
  const auto service_at = [](std::int64_t t) -> std::int64_t {
    const std::int64_t s = t / 1'000'000;
    if (s < 200) return 14'925;  // 67 i/s
    if (s < 400) return 18'182;  // 55 i/s
    return 8'333;                // 120 i/s
  };
  std::int64_t gpu_free = 0;  // instant when the GPU finishes its queue
  std::int64_t last_pts = -1;
  std::int64_t images = 0;
  std::int64_t late = 0;
  std::int64_t sources = 0;
  std::vector<std::int64_t> per_phase(3, 0);
  std::vector<std::int64_t> computed_per_phase(3, 0);  // without the sources, which cost no inference
  std::int64_t pts = 0;
  grid.push(stamp(0, 0), {});
  constexpr std::int64_t kTotal = 600'000'000;
  for (std::uint32_t id = 1; pts < kTotal; ++id) {
    pts += kSourcePeriod;
    const std::int64_t now = std::max(gpu_free, pts - 120'000);  // master clock = host time
    const std::int64_t service = service_at(now);
    const std::int64_t step = rate.step_us(now);
    const FreeInputs inputs{.ready_us = now + service, .min_gap_us = min_gap, .step_us = step};
    const CadenceStep out = grid.push(stamp(id, pts), inputs);
    const auto instants = out.instants();
    REQUIRE_FALSE(instants.empty());
    for (const OutputInstant& at : instants) {
      const std::int64_t value = *at.pts_us;
      REQUIRE(value > last_pts);
      REQUIRE(value <= pts);
      REQUIRE(value > pts - kSourcePeriod);
      last_pts = value;
      // The frame is ready when the GPU has served it: never after its instant.
      gpu_free = std::max(gpu_free, now) + service;
      if (!at.is_source() && gpu_free > value + 2'000) ++late;
      ++images;
      const auto phase = static_cast<std::size_t>(std::min<std::int64_t>(now / 200'000'000, 2));
      per_phase[phase]++;
      if (!at.is_source()) computed_per_phase[phase]++;
    }
    rate.produced(static_cast<int>(instants.size()), now);
    if (instants.size() >= 2)
      rate.cost(static_cast<int>(instants.size()), service * static_cast<std::int64_t>(instants.size()), now);
    ++sources;
  }
  // The video kept its speed: each emitted pts is exact and the end of the film is reached, without drift.
  CHECK(pts - last_pts < 30'000);  // the last emitted frame is one step from the last source, no more
  CHECK(sources == pts / kSourcePeriod);
  // Throughput follows the GPU: roughly 1/(1.1·service) below the display, bounded by it above. The computed
  // frames are bounded by the GPU; the sources shown as is come on top, free.
  const auto fps = [](std::int64_t frames) { return static_cast<double>(frames) / 200.0; };
  CHECK(fps(per_phase[0]) > 50.0);
  CHECK(fps(computed_per_phase[0]) < 66.0);
  CHECK(fps(per_phase[1]) > 42.0);
  CHECK(fps(computed_per_phase[1]) < 54.0);
  CHECK(fps(per_phase[2]) > 80.0);
  CHECK(fps(per_phase[2]) < 121.0);
  // At 55 fps the step is about half a pair: a x2 anchored on the sources, one inference per pair.
  CHECK(fps(computed_per_phase[1]) < 26.0);
  CHECK(late * 100 < images);  // less than 1 % of frames finished after their instant
}

// ---- Fixed-rate display (without VRR): the instants fall on the vsyncs ----

namespace {

constexpr std::int64_t kVsync = 16'667;  // 60 Hz

std::int64_t off_grid(std::int64_t pts, std::int64_t origin, std::int64_t period) {
  const std::int64_t r = ((pts - origin) % period + period) % period;
  return std::min(r, period - r);
}

}  // namespace

TEST_CASE("free grid vsync: instants multiple of the display period up to the phase", "[free][vsync]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const std::int64_t origin = 4'321;
  const FreeInputs inputs{
      .min_gap_us = kVsync, .step_us = 12'000, .vsync_period_us = kVsync, .vsync_origin_us = origin};
  std::int64_t previous = 0;
  for (std::uint32_t k = 1; k <= 60; ++k) {
    const CadenceStep step = grid.push(stamp(k + 1, k * kSourcePeriod), inputs);
    for (const OutputInstant& at : step.instants()) {
      const std::int64_t pts = *at.pts_us;
      CHECK(pts > previous);
      CHECK(pts - previous >= kVsync - kVsync / 8);  // at least one vsync between two frames
      // In the pair; the right source, at the vsync that follows it by less than half a period.
      CHECK(pts <= k * kSourcePeriod + (at.is_source() ? kVsync / 2 : 0));
      if (!at.is_source()) CHECK(off_grid(pts, origin, kVsync) == 0);
      previous = pts;
    }
  }
}

// Matroska rounds its dates to the millisecond: a tenth of a pair of 42 ms is longer than a period at 240 Hz.
TEST_CASE("free grid vsync: dates rounded to the ms still give a frame per vsync at 240 Hz",
          "[free][vsync]") {
  constexpr std::int64_t k240 = 4'167;
  constexpr double kSeconds = 120.0;
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const FreeInputs inputs{
      .min_gap_us = k240, .step_us = k240, .need_us = 3'000, .vsync_period_us = k240, .vsync_origin_us = 0};
  std::int64_t previous = -1;
  std::int64_t held = 0;
  const auto pairs = static_cast<std::uint32_t>(kSeconds * 24'000.0 / 1'001.0);
  for (std::uint32_t k = 1; k <= pairs; ++k) {
    const auto pts = static_cast<std::int64_t>(std::llround(k * 1'001.0 / 24.0)) * 1'000;
    const CadenceStep step = grid.push(stamp(k + 1, pts), inputs);
    for (const OutputInstant& at : step.instants()) {
      if (previous >= 0) held += (*at.pts_us - previous + k240 / 2) / k240 - 1;
      previous = *at.pts_us;
    }
  }
  CAPTURE(held);
  CHECK(held < 40);
}

TEST_CASE("free grid vsync: a slower GPU leaves the held frame more vsyncs", "[free][vsync]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  // A 40 ms step (GPU at 25 fps) on a 60 Hz display: one frame every 40 ms on average, never between two
  // vsyncs.
  const FreeInputs inputs{
      .min_gap_us = kVsync, .step_us = 40'000, .vsync_period_us = kVsync, .vsync_origin_us = 0};
  // The step bounds the computed frames; the sources shown as is do not go through the network and do not
  // count.
  std::int64_t count = 0;
  std::int64_t last = 0;
  for (std::uint32_t k = 1; k <= 240; ++k) {
    const CadenceStep step =
        grid.push(stamp(k + 1, k * kSourcePeriod), inputs);  // gcc-13: no reference to a temporary
    for (const OutputInstant& at : step.instants()) {
      last = *at.pts_us;
      if (at.is_source()) continue;
      CHECK(off_grid(*at.pts_us, 0, kVsync) == 0);
      ++count;
    }
  }
  const double fps = static_cast<double>(count) * 1e6 / static_cast<double>(last);
  CHECK(fps > 20.0);
  CHECK(fps < 26.0);
  // A recorded session, 165 Hz without VRR: a 6.53 ms step, barely longer than the period, keeps its rate
  // (153 fps, sources included). Realigning the step on each vsync moved up made it 120.
  {
    FreeGrid fast;
    fast.push(stamp(1, 0), {});
    const std::int64_t period = 6'061;
    const FreeInputs at_165{
        .min_gap_us = period, .step_us = 6'530, .vsync_period_us = period, .vsync_origin_us = 777};
    std::int64_t images = 0;
    std::int64_t previous = 0;
    for (std::uint32_t k = 1; k <= 480; ++k) {
      const CadenceStep step = fast.push(stamp(k + 1, k * kSourcePeriod), at_165);
      for (const OutputInstant& at : step.instants()) {
        CHECK(*at.pts_us - previous >= period);  // never two frames for the same vsync
        previous = *at.pts_us;
        ++images;
      }
    }
    const double rate = static_cast<double>(images) * 1e6 / static_cast<double>(previous);
    CHECK(rate > 148.0);
    CHECK(rate < 156.0);
  }
  // A pair already past (predicted clock): the source alone, the previous frame stays held.
  const CadenceStep late =
      grid.push(stamp(300, 241 * kSourcePeriod), FreeInputs{.ready_us = 241 * kSourcePeriod + 1,
                                                            .min_gap_us = kVsync,
                                                            .step_us = 12'000,
                                                            .vsync_period_us = kVsync});
  REQUIRE(late.instants().size() == 1);
  CHECK(late.instants()[0].is_source());
}

TEST_CASE("free grid vsync: the lone source of a pair without an instant lands on a vsync too",
          "[free][vsync]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  // A 100 ms step (GPU at 10 fps): many pairs have no instant, the source appears alone there. Off the grid,
  // it could aim at the vblank of the previous frame (a frame wrongly counted as missed).
  const std::int64_t origin = 1'234;
  const FreeInputs inputs{
      .min_gap_us = kVsync, .step_us = 100'000, .vsync_period_us = kVsync, .vsync_origin_us = origin};
  std::int64_t previous = 0;
  int alone = 0;
  for (std::uint32_t k = 1; k <= 120; ++k) {
    const CadenceStep step = grid.push(stamp(k + 1, k * kSourcePeriod), inputs);
    if (step.instants().size() == 1 && step.instants()[0].is_source()) ++alone;
    for (const OutputInstant& at : step.instants()) {
      CHECK(off_grid(*at.pts_us, origin, kVsync) == 0);
      CHECK(*at.pts_us - previous >= kVsync - kVsync / 8);  // never two frames for the same vsync
      if (at.is_source())
        CHECK(std::abs(*at.pts_us - static_cast<std::int64_t>(k) * kSourcePeriod) <= kVsync);
      previous = *at.pts_us;
    }
  }
  CHECK(alone > 30);
}

TEST_CASE("free grid vsync: after a held drawing, the first vsync after the source is served",
          "[free][vsync]") {
  FreeGrid grid;
  const FreeInputs inputs{
      .min_gap_us = kVsync, .step_us = 12'000, .vsync_period_us = kVsync, .vsync_origin_us = 36'708};
  grid.push(stamp(1, 0), {});
  grid.push(stamp(2, kSourcePeriod), inputs);
  grid.resync();  // shown at 36 708, the vsync 5 ms before it
  const CadenceStep step = grid.push(stamp(3, 2 * kSourcePeriod), inputs);
  REQUIRE_FALSE(step.instants().empty());
  CHECK(step.instants()[0].pts_us == 36'708 + kVsync);
}

TEST_CASE("free grid vsync: whatever the phase, the vsync after a held drawing is served", "[free][vsync]") {
  for (const std::int64_t period : {16'667, 13'333, 8'333, 6'944, 6'061}) {
    for (int phase = 0; phase < 40; ++phase) {
      INFO("period " << period << " us, phase " << phase << "/40");
      const std::int64_t origin = phase * period / 40;
      const FreeInputs inputs{
          .min_gap_us = period, .step_us = period, .vsync_period_us = period, .vsync_origin_us = origin};
      FreeGrid grid;
      grid.push(stamp(1, 0), {});
      for (std::uint32_t k = 1; k <= 20; k += 2) {
        const std::int64_t held = k * kSourcePeriod;
        grid.push(stamp(k + 1, held), inputs);
        grid.resync();
        const auto nearest =
            origin + period * std::llround(static_cast<double>(held - origin) / static_cast<double>(period));
        const CadenceStep step = grid.push(stamp(k + 2, held + kSourcePeriod), inputs);
        REQUIRE_FALSE(step.instants().empty());
        CHECK(step.instants()[0].pts_us == nearest + period);
      }
    }
  }
}

TEST_CASE("free grid vsync: a source without a pair is shown at a vsync, the next one is served",
          "[free][vsync]") {
  // A source skipped before computation: the next one restarts the grid, the clock running.
  FreeGrid grid;
  const FreeInputs inputs{
      .min_gap_us = kVsync, .step_us = 12'000, .vsync_period_us = kVsync, .vsync_origin_us = 36'708};
  grid.push(stamp(1, 0), {});
  grid.reset();
  const CadenceStep alone = grid.push(stamp(3, kSourcePeriod), inputs);
  REQUIRE(alone.instants().size() == 1);
  CHECK(alone.instants()[0].is_source());
  CHECK(alone.instants()[0].pts_us == 36'708);
  CHECK(grid.push(stamp(4, 2 * kSourcePeriod), inputs).instants()[0].pts_us == 36'708 + kVsync);
  // The clock has passed that vsync, not the source: the next vsync, as for a frame written late.
  grid.reset();
  FreeInputs late = inputs;
  late.ready_us = 40'000;
  CHECK(grid.push(stamp(5, kSourcePeriod), late).instants()[0].pts_us == 36'708 + kVsync);
  // Without a vsync grid (VRR, clock stopped), its own pts.
  grid.reset();
  CHECK(grid.push(stamp(6, kSourcePeriod), {.min_gap_us = 6'061}).instants()[0].pts_us == kSourcePeriod);
}

TEST_CASE("vsync phase: follows the phase of the presentations and returns the nearest vsync",
          "[free][vsync]") {
  VsyncPhase phase;
  CHECK(phase.nearest(1'000'000) == 1'000'000);  // unknown
  phase.set_period(kVsync);
  const std::int64_t offset = 5'000;
  for (int k = 0; k < 200; ++k) phase.note(offset + k * kVsync + (k % 3 - 1) * 300);  // ±0.3 ms jitter
  REQUIRE(phase.known());
  const std::int64_t snapped = phase.nearest(100 * kVsync + 7'000);
  CHECK(off_grid(snapped, offset, kVsync) <= 300);
  CHECK(std::abs(snapped - (100 * kVsync + 7'000)) <= kVsync / 2 + 300);
}

TEST_CASE("free vsync: ten simulated minutes, clock drifting by ±0.1%, without phase drift",
          "[free][vsync]") {
  for (const double drift : {+0.001, -0.001}) {
    // Content time advances by (1 + drift) per host µs (audio clock against display clock); the real vsyncs
    // are at 3 ms + k × period (host), seen with a jitter of ±0.2 ms.
    const auto media_at = [drift](std::int64_t host) {
      return static_cast<std::int64_t>(std::llround(static_cast<double>(host) * (1.0 + drift)));
    };
    const std::int64_t delay = 20'000;
    const std::int64_t true_origin = 3'000;
    FreeGrid grid;
    VsyncPhase phase;
    phase.set_period(kVsync);
    std::int64_t vsync_index = 0;  // the vsyncs recorded so far
    std::int64_t previous = -1;
    std::int64_t worst = 0;
    std::int64_t images = 0;
    std::int64_t pts = 0;
    grid.push(stamp(0, 0), {});
    for (std::uint32_t id = 1; pts < 600'000'000; ++id) {
      pts += kSourcePeriod;
      // The pair is prepared 150 ms before its pts (host).
      const auto host_now = static_cast<std::int64_t>(static_cast<double>(pts) / (1.0 + drift)) - 150'000;
      while (true_origin + (vsync_index + 1) * kVsync <= host_now) {
        ++vsync_index;
        phase.note(true_origin + vsync_index * kVsync + (vsync_index % 3 - 1) * 200);
      }
      if (!phase.known()) {
        grid.push(stamp(id, pts), {});
        continue;
      }
      const std::int64_t anchor = phase.nearest(host_now) + delay + kVsync / 2;
      const FreeInputs inputs{
          .ready_us = media_at(host_now) + 15'000,
          .min_gap_us = kVsync,
          .step_us = 22'000,
          .vsync_period_us = static_cast<std::int64_t>(std::llround(kVsync * (1.0 + drift))),
          .vsync_origin_us = media_at(anchor)};
      const CadenceStep step = grid.push(stamp(id, pts), inputs);
      for (const OutputInstant& at : step.instants()) {
        const std::int64_t value = *at.pts_us;
        REQUIRE(value > previous);
        previous = value;
        ++images;
        if (at.is_source()) continue;
        // The real vsync of this frame: its pts brought back to the host, minus the delay and half a period.
        const double host =
            static_cast<double>(value) / (1.0 + drift) - static_cast<double>(delay + kVsync / 2);
        const double r =
            std::fmod(host - static_cast<double>(true_origin) + 1e12, static_cast<double>(kVsync));
        worst = std::max(worst, static_cast<std::int64_t>(std::min(r, static_cast<double>(kVsync) - r)));
      }
    }
    CHECK(images > 20'000);
    CHECK(worst < 1'000);  // never more than 1 ms from its vsync for ten minutes
  }
}

TEST_CASE("free grid vsync: the source that lands near a vsync is shown there as is (P3.37)",
          "[free][vsync]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const FreeInputs inputs{
      .min_gap_us = kVsync, .step_us = 12'000, .vsync_period_us = kVsync, .vsync_origin_us = 0};
  int sources = 0;
  for (std::uint32_t k = 1; k <= 48; ++k) {
    const CadenceStep step = grid.push(stamp(k + 1, k * kSourcePeriod), inputs);
    for (const OutputInstant& at : step.instants()) {
      CHECK(off_grid(*at.pts_us, 0, kVsync) == 0);  // always on a vsync, sources included
      if (at.is_source()) ++sources;
    }
  }
  CHECK(sources >= 12);  // at least one source in two falls less than half a period from a vsync
}

TEST_CASE("A12-03: arbitrary instants never make a phase", "[free][vsync]") {
  // Presentations at arbitrary times (Open level, gaps of several vsyncs: the time follows the submission,
  // not the display): the phase stays unknown. The draw is rng() % kVsync: the sequence of std::mt19937 is
  // fixed by the standard, that of std::uniform_int_distribution is not (libc++ and libstdc++ do not draw the
  // same numbers, and the test did not say the same thing on macOS).
  const auto fooled = [](unsigned seed, int notes) {
    std::mt19937 rng(seed);
    VsyncPhase phase;
    phase.set_period(kVsync);
    int known = 0;
    for (int k = 0; k < notes; ++k) {
      phase.note(k * 7 * kVsync + static_cast<std::int64_t>(rng() % kVsync));
      if (phase.known()) ++known;
    }
    CHECK(phase.nearest(123'456) == 123'456);  // unknown: the requested instant, without alignment
    return known;
  };
  // Ten minutes, five draws.
  for (const unsigned seed : {1U, 2U, 3U, 4U, 5U}) {
    INFO("draw " << seed);
    CHECK(fooled(seed, 14'400) == 0);
  }
  // The start, where the average weighs the least: 2,000 draws. With kMinNotes at 8, four of them (including
  // number 147) gave a phase for one or two instants.
  int total = 0;
  for (unsigned seed = 1; seed <= 2'000; ++seed) total += fooled(seed, 200);
  CHECK(total == 0);
}

TEST_CASE("A12-03: the phase is known after a few agreeing vsyncs, not before", "[free][vsync]") {
  VsyncPhase phase;
  phase.set_period(kVsync);
  const std::int64_t offset = 4'321;
  for (int k = 0; k < VsyncPhase::kMinNotes - 1; ++k) {
    phase.note(offset + k * 5 * kVsync);
    CHECK_FALSE(phase.known());
  }
  phase.note(offset + 40 * kVsync);
  REQUIRE(phase.known());
  CHECK(std::abs(phase.nearest(100 * kVsync + offset + 900) - (100 * kVsync + offset)) <= 1);
  // Around zero (the phase crosses the seam of the circle): no jump of half a period.
  VsyncPhase seam;
  seam.set_period(kVsync);
  for (int k = 0; k < 50; ++k) seam.note(k * kVsync + (k % 2 == 0 ? 150 : -150) + 10 * kVsync);
  REQUIRE(seam.known());
  CHECK(std::abs(seam.nearest(200 * kVsync + 400) - 200 * kVsync) <= 160);
  // Another period: everything starts over.
  seam.set_period(kVsync + 100);
  CHECK_FALSE(seam.known());
}
