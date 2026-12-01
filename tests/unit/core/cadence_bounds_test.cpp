// Bornes de la cadence (chantier D04, défauts B12-04 et B12-05) : chaque cas échouait avant sa correction.
// B12-01, B12-02 et B12-06 portaient sur l'ancien Auto Stable, retiré (ADR 0017).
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
constexpr double kFps = 24000.0 / 1001.0;
SourceStamp src(std::uint32_t id, std::int64_t pts) {
  return {.id = SourceId{id}, .pts_us = pts, .epoch = 0};
}
}  // namespace

TEST_CASE("B12-04 : sur écran fixe, une source juste avant un vsync est montrée telle quelle",
          "[core][cadence_bounds]") {
  // 60 Hz, vsyncs en 0, 16 667, 33 334, 50 001… Source droite à 48 001 : 2 ms avant le vsync de 50 001.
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
  // La paire suivante ne recalcule pas la source 2 à t presque nul.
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
