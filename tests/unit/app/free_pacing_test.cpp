// The frames missed in Fast mode are counted against the gap the grid planned for each frame
// (RingFrame::planned_gap_us), not against a calm pair's gap: at 165 Hz, a heavy scene plans two vsyncs per
// frame without losing anything.
#include <cstdint>

#include <catch2/catch_test_macros.hpp>

#include "app/play/session/frame_stats.h"

namespace kirari::app::play {
namespace {

constexpr std::int64_t kVsync = 6'061;  // 165 Hz
constexpr std::int64_t kCalm = kVsync;  // a calm pair's gap, Fast's output period

TEST_CASE("Rapide 165 Hz : les écarts planifiés d'une scène lourde ne manquent pas", "[app][free]") {
  FrameStats planned;
  FrameStats by_period;
  std::int64_t pts = 0;
  planned.paced(pts, 0, kCalm);
  by_period.paced(pts, 0, kCalm);
  for (int k = 0; k < 400; ++k) {
    // Two vsyncs, from time to time three (the starved pair, the source landing further on).
    const std::int64_t gap = k % 7 == 0 ? 3 * kVsync : 2 * kVsync;
    pts += gap;
    planned.paced(pts, 0, kCalm, false, gap);
    by_period.paced(pts, 0, kCalm);
  }
  CHECK(planned.missing == 0);
  CHECK(by_period.missing >= 400);  // the old count: at least one "missed" per frame
}

TEST_CASE("Rapide 165 Hz : un instant planifié qui n'a pas paru manque toujours", "[app][free]") {
  FrameStats stats;
  stats.paced(0, 0, kCalm, false, 0);
  stats.paced(2 * kVsync, 0, kCalm, false, 2 * kVsync);
  // The frame at 4 vsyncs, discarded late: the one at 6 vsyncs followed it by two.
  stats.paced(6 * kVsync, 0, kCalm, false, 2 * kVsync);
  CHECK(stats.missing == 1);
  // Three in a row lost (8, 10, 12) before the one at 14 vsyncs.
  stats.paced(14 * kVsync, 0, kCalm, false, 2 * kVsync);
  CHECK(stats.missing == 4);
  // A frame planned earlier than the last one shown (rounded pts): nothing.
  stats.paced(16 * kVsync + 300, 0, kCalm, false, 2 * kVsync);
  CHECK(stats.missing == 4);
  // Left on purpose (cut, held drawing): counted separately.
  stats.paced(20 * kVsync, 0, kCalm, true, 2 * kVsync);
  CHECK(stats.missing == 4);
  CHECK(stats.uninterpolated == 1);
  // After a seek, the gap is not a miss, planned or not.
  stats.restart_pacing();
  stats.paced(1'000'000, 0, kCalm, false, 2 * kVsync);
  CHECK(stats.missing == 4);
}

TEST_CASE("Rapide : sans écart planifié, la période de sortie compte comme avant", "[app][free]") {
  FrameStats stats;
  stats.paced(0, 0, 40'000, false, 0);
  stats.paced(120'000, 0, 40'000, false, 0);
  CHECK(stats.missing == 2);
}

}  // namespace
}  // namespace kirari::app::play
