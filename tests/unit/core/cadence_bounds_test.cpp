// Cadence limits: each case failed before its fix. The cases about the old Steady Auto were removed with it.
#include <algorithm>
#include <cstdint>
#include <optional>

#include <catch2/catch_test_macros.hpp>

#include "core/free_grid.h"
#include "core/free_rate.h"
#include "core/pacing.h"

using namespace kirari;
using namespace kirari::core;

namespace {
SourceStamp src(std::uint32_t id, std::int64_t pts) {
  return {.id = SourceId{id}, .pts_us = pts, .epoch = 0};
}
}  // namespace

TEST_CASE("B12-04 : sur écran fixe, une source juste avant un vsync est montrée telle quelle",
          "[core][cadence_bounds]") {
  // 60 Hz, vsyncs at 0, 16,667, 33,334, 50,001… Right source at 48,001: 2 ms before the vsync at 50,001.
  constexpr std::int64_t kVsync = 16'667;
  FreeGrid grid;
  const FreeInputs in{
      .min_gap_us = kVsync, .step_us = 8'000, .vsync_period_us = kVsync, .vsync_origin_us = 0};
  (void)grid.push(src(1, 6'293), in);
  const CadenceStep a = grid.push(src(2, 48'001), in);
  const CadenceStep b = grid.push(src(3, 89'709), in);
  bool source_shown = false;
  for (const OutputInstant& i : a.instants()) source_shown |= i.is_source();
  CHECK(source_shown);
  // The next pair does not recompute source 2 at almost zero t.
  const OutputInstant first = b.instants().front();
  INFO("premier instant de la paire suivante : " << first.t.num << "/" << first.t.den);
  CHECK((first.is_source() || first.t.value() > 0.25));
}

TEST_CASE("B12-05 : la cadence affichée du Rapide ne sous-compte pas la tranche en cours",
          "[core][cadence_bounds]") {
  FreeRate rate;
  rate.reset(0);
  for (std::int64_t t = 0; t <= 10'000'000; t += 10'000) rate.produced(1, t);  // 100 i/s pendant 10 s
  for (const std::int64_t at : {10'010'001LL, 10'125'000LL, 10'249'999LL}) {
    const FreeInfo info = rate.info(at);
    INFO("à " << at << " µs : " << info.fps << " i/s");
    CHECK(info.fps > 95.0);
    CHECK(info.fps < 105.0);
  }
}
