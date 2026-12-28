#include "chain/run/live_settings.h"

#include <cmath>
#include <cstdint>
#include <utility>

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

// A pair of 4 written frames: `copies` of them are copies at 100 µs, the others compute at 1 ms.
std::int64_t service_after_pairs(int copies) {
  LiveSettings live;
  live.set_free(true, 1000, 0);
  std::int64_t now = 20'000'000;
  for (std::uint32_t pair = 1; pair <= 40; ++pair) {
    live.auto_expect(pair, 4, 0);
    for (int image = 0; image < 4; ++image) {
      const bool copy = image >= 4 - copies;
      const std::int64_t submitted = now;
      now += copy ? 100 : 1000;
      live.auto_written(pair, submitted, now, copy);
    }
  }
  return live.free_info(now).service_us;
}

}  // namespace

TEST_CASE("Fast mode: copies do not count in the service time", "[app][free]") {
  const std::int64_t with_copies = service_after_pairs(2);  // 2 frames computed at 1 ms + 2 copies
  const std::int64_t all_computed = service_after_pairs(0);
  CHECK(with_copies > 900);  // ≈ 1,000 µs: one computed frame, not (2,000 + 200) / 4 = 550
  CHECK(with_copies < 1100);
  CHECK(all_computed > 900);
}

TEST_CASE("Fast mode: a write read back out of order does not count twice", "[app][free]") {
  LiveSettings live;
  live.set_free(true, 1000, 0);
  constexpr std::int64_t start = 20'000'000;
  live.auto_expect(2, 3, 0);
  live.auto_written(2, start + 1000, start + 6000);
  live.auto_written(2, start + 2000, start + 4000);
  live.auto_written(2, start + 3000, start + 8000);
  // The first write covers 5 ms, the second falls inside that interval, the third adds 2 ms.
  CHECK(live.free_info(start + 8000).service_us == 2333);
}

TEST_CASE("Fast mode: the window before submission to the ring and a fully past pair are not measured",
          "[app][free]") {
  LiveSettings live;
  live.set_free(true, 1000, 0);
  constexpr std::int64_t start = 20'000'000;
  live.auto_expect(2, 2, 0);
  // 8 ms outside the ring (slot reservation, early SPAN, or both).
  live.auto_written(2, start + 8000, start + 10'000);
  live.auto_written(2, start + 10'000, start + 12'000);
  live.auto_expect(3, 2, 0);
  live.auto_unexpect(3, 2);
  CHECK(live.free_info(start + 20'000).service_us == 2000);
}

TEST_CASE("Fast mode: the measured vblank grid prevails over the estimated phase", "[app][free][present]") {
  LiveSettings live;
  live.set_free(true, 6061, 0);
  live.set_vsync(6061, 3'000);  // 165 Hz announced, 3 ms between presentation and display
  // A single vsync seen does not make a phase; several that agree are needed.
  live.vsync_note(1'000'000);
  CHECK(live.vsync_grid(1'000'500).period_us == 0);
  for (int k = 1; k < core::VsyncPhase::kMinNotes; ++k) live.vsync_note(1'000'000 + k * 6061);
  const LiveSettings::VsyncGrid estimated = live.vsync_grid(1'000'500);
  CHECK(estimated.period_us == 6061);
  // A presentation without a seen vsync (0) says nothing and undoes nothing.
  live.vsync_note(0);
  CHECK(live.vsync_grid(1'000'500).period_us == 6061);
  // 164.78 Hz measured, vblanks shown at 2,000,000 + k × 6068.7 µs.
  const core::VblankGrid measured{.phase_us = 2'000'000.0, .period_us = 1e6 / 164.78};
  live.vsync_note(1'006'061, measured);
  const LiveSettings::VsyncGrid grid = live.vsync_grid(2'000'000 + 10 * 6069 + 1'000);
  CHECK(grid.period_us == 6069);
  // The anchor is the vblank itself, where the choice by vblank number (VsyncPicker) cuts cleanly; halfway (+
  // period / 2), each instant fell inside its hysteresis band.
  CHECK(grid.anchor_host_us == std::llround(measured.at(10)));
  // Without a measured grid (Open level), the estimated phase comes back.
  live.vsync_note(1'012'122);
  CHECK(live.vsync_grid(1'000'500).period_us == 6061);
  // No vsync seen any more for kStaleUs, the phase may have drifted: treated as unknown.
  CHECK(live.vsync_grid(1'012'122 + core::VsyncPhase::kStaleUs).period_us == 6061);
  CHECK(live.vsync_grid(1'012'122 + core::VsyncPhase::kStaleUs + 1).period_us == 0);
  // VRR: no grid, measured or not.
  live.set_vsync(0, 0);
  live.vsync_note(1'018'183, measured);
  CHECK(live.vsync_grid(1'000'500).period_us == 0);
}

TEST_CASE("Fast mode: a one-frame pair only counts if it is interpolated (A12-12)", "[app][free]") {
  LiveSettings live;
  live.set_free(true, 1000, 0);
  std::int64_t now = 20'000'000;
  std::uint32_t pair = 0;
  const auto one = [&](LonePair lone, std::int64_t cost_us) {
    ++pair;
    live.auto_expect(pair, 1, 0, false, lone);
    const std::int64_t submitted = now;
    now += cost_us;
    live.auto_written(pair, submitted, now);
  };
  // A lone interpolated frame: its cost is the service time.
  one(LonePair::Interpolated, 20'000);
  CHECK(live.free_info(now).service_us == 20'000);
  // The source of a cut or a held drawing, much cheaper: it says nothing.
  for (int i = 0; i < 20; ++i) one(LonePair::Source, 2'000);
  CHECK(live.free_info(now).service_us == 20'000);
  // The source of a pair starved by the step: the estimate comes down, without a measurement.
  one(LonePair::Starved, 2'000);
  CHECK(live.free_info(now).service_us == 17'600);
}

TEST_CASE("Fast mode: what is left of a pair is measured if it is interpolated", "[app][free]") {
  LiveSettings live;
  live.set_free(true, 1000, 0);
  std::int64_t now = 20'000'000;
  const auto written = [&](std::uint32_t pair, std::int64_t cost_us) {
    const std::int64_t submitted = std::exchange(now, now + cost_us);
    live.auto_written(pair, submitted, now);
  };
  // Its source dropped after its interpolated frame was seen, then before.
  live.auto_expect(2, 2, 0);
  written(2, 20'000);
  live.auto_unexpect(2, 1, true);
  CHECK(live.free_info(now).service_us == 20'000);
  live.auto_expect(3, 2, 0);
  live.auto_unexpect(3, 1, true);
  written(3, 40'000);
  CHECK(live.free_info(now).service_us == 32'000);
  // A pair without a source that loses one of its two interpolated frames.
  live.auto_expect(4, 2, 0, false, LonePair::Interpolated);
  written(4, 52'000);
  live.auto_unexpect(4, 1);
  CHECK(live.free_info(now).service_us == 44'000);
  // The interpolated frame dropped: the source left says nothing.
  live.auto_expect(5, 2, 0);
  live.auto_unexpect(5, 1);
  written(5, 1'000);
  CHECK(live.free_info(now).service_us == 44'000);
}

TEST_CASE("Fast mode: a pair with a step of its own is measured apart from its images", "[app][free]") {
  LiveSettings live;
  live.set_free(true, 1000, 0);
  live.free_source_gap(41'708);
  std::int64_t now = 20'000'000;
  const auto written = [&](std::uint32_t pair, std::int64_t cost_us) {
    const std::int64_t submitted = std::exchange(now, now + cost_us);
    live.auto_written(pair, submitted, now);
  };
  CHECK(live.free_created(now) == 0.0);
  // 17 ms for the pair, 9 ms per image, the source at the end; now and then a pair that loses an image.
  for (std::uint32_t pair = 1; pair <= 60; ++pair) {
    live.auto_expect(pair, 3, 0, false, LonePair::Source, 2);
    written(pair, 26'000);
    if (pair % 5 == 0) {
      live.auto_unexpect(pair, 1);
    } else {
      written(pair, 9'000);
    }
    written(pair, 100);
  }
  const double fits = (41'708 / core::FreeRate::kMargin - 17'000) / 9'000;
  CHECK(std::abs(live.free_created(now) - fits) < 0.1);
  // A pair without an interpolated image, a cut or a held drawing: it says nothing.
  for (std::uint32_t pair = 61; pair <= 80; ++pair) {
    live.auto_expect(pair, 1, 0, false, LonePair::Source, 0);
    written(pair, 2'000);
  }
  CHECK(std::abs(live.free_created(now) - fits) < 0.1);
}

TEST_CASE("Fast mode: a pair's service time counts the wait for measurements, not the copies",
          "[app][free]") {
  LiveSettings live;
  live.set_free(true, 6061, 0);
  std::int64_t now = 20'000'000;
  for (std::uint32_t pair = 1; pair <= 40; ++pair) {
    // A 1 ms wait for measurements, then 22 ms for the first frame and 4 ms per frame; a copy, without
    // compute.
    live.auto_expect(pair, 5, 1'000);
    for (int image = 0; image < 5; ++image) {
      const bool copy = image == 4;
      const std::int64_t submitted = now;
      now += copy ? 100 : (image == 0 ? 22'000 : 4'000);
      live.auto_written(pair, submitted, now, copy);
    }
    now += 10'000;  // the GPU waits for a slot: nothing is counted
  }
  const core::FreeInfo info = live.free_info(now);
  const auto [step, gap] = live.free_step(now);
  CHECK(gap == 6061);
  // (1 + 22 + 3 × 4) / 4 ms.
  CHECK(info.service_us == 8'750);
  CHECK(step == std::llround(8'750 * core::FreeRate::kMargin));
  // At 60 Hz the display sets the step; the card's need stays what it takes.
  live.set_free(true, 16'667, now);
  CHECK(live.free_step(now).first == 16'667);
  CHECK(live.free_need(now) == step);
}

}  // namespace kirari::app::play
