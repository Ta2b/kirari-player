// Fast mode on a 165 Hz display, heavy scene: the spacing that the grid plans on the strong-motion time is
// not a missed frame, and the fallback only comes from real losses.
#include <cstdint>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/free_grid.h"
#include "core/free_rate.h"

using namespace kirari::core;

namespace {

constexpr std::int64_t kSourcePeriod = 41'708;  // 23,976 i/s
constexpr std::int64_t kVsync = 6'061;          // 165 Hz

SourceStamp stamp(std::uint32_t id, std::int64_t pts) {
  return {.id = {id}, .pts_us = pts, .epoch = 0};
}

// A calm pair costs 4 ms per frame, a pair in strong motion 9 ms.
FreeRate measured_rate(std::int64_t now) {
  FreeRate rate;
  rate.set_min_gap(kVsync);
  rate.cost(6, 6 * 4'000, now);
  rate.cost(4, 4 * 9'000, now, true);
  return rate;
}

// The pts of a heavy scene of `pairs` pairs, planned by the free grid on the heavy step.
std::vector<std::int64_t> heavy_scene(const FreeRate& rate, std::int64_t now, std::uint32_t pairs) {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const FreeInputs inputs{.min_gap_us = rate.min_gap_us(),
                          .step_us = rate.step_us(now, true),
                          .vsync_period_us = kVsync,
                          .vsync_origin_us = 0};
  std::vector<std::int64_t> pts{0};
  for (std::uint32_t k = 1; k <= pairs; ++k) {
    const CadenceStep step = grid.push(stamp(k + 1, k * kSourcePeriod), inputs);
    for (const OutputInstant& at : step.instants()) pts.push_back(*at.pts_us);
  }
  return pts;
}

}  // namespace

TEST_CASE("free 165 Hz: the heavy step is worth two vsyncs when the calm step is worth one",
          "[free][vsync]") {
  const std::int64_t now = 10'000'000;
  const FreeRate rate = measured_rate(now);
  CHECK(rate.step_us(now) == kVsync);       // 4.4 ms: bounded by the display
  CHECK(rate.step_us(now, true) == 9'900);  // 9 ms × 1,10
  CHECK(rate.info(now).step_us == kVsync);  // the displayed spacing (and read by ChainStats) is the calm one
  const std::vector<std::int64_t> pts = heavy_scene(rate, now, 120);
  // On the vsync grid, one frame every two vsyncs at least: each gap exceeds the calm period by one vsync.
  // Counted against it, almost all would be "misses".
  std::int64_t against_calm = 0;
  for (std::size_t i = 1; i < pts.size(); ++i) {
    const std::int64_t gap = pts[i] - pts[i - 1];
    CHECK(gap >= kVsync);
    if ((gap + kVsync / 4) / kVsync > 1) ++against_calm;
  }
  CHECK(against_calm * 2 > static_cast<std::int64_t>(pts.size()));
}

TEST_CASE("free 165 Hz: without a real loss, the heavy scene keeps the pressure at 1", "[free][vsync]") {
  const std::int64_t t0 = 10'000'000;
  FreeRate rate = measured_rate(t0);
  const std::vector<std::int64_t> pts = heavy_scene(rate, t0, 24 * 10);  // dix secondes
  // ~82 frames per second produced, all shown: no loss to report.
  const auto per_bucket = static_cast<int>(pts.size() / 40);
  for (int i = 0; i < 40; ++i) {
    const std::int64_t now = t0 + i * FreeRate::kBucketUs;
    rate.produced(per_bucket, now);
    rate.missed(now, 0);
  }
  const std::int64_t end = t0 + 40 * FreeRate::kBucketUs;
  CHECK(rate.pressure(end) == 1.0);
  CHECK(rate.step_us(end, true) == 9'900);
}
