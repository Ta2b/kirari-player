// Output frame delay: median of the latest measurements, and the media instant at which a frame submitted now
// will be ready.
#include "chain/run/frame_latency.h"

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

TEST_CASE("Retard des images : médiane des dernières mesures, un à-coup isolé ne compte pas",
          "[app][latency]") {
  FrameLatency latency;
  CHECK(latency.us() == 0);  // no measurement
  latency.observe(20'000);
  CHECK(latency.us() == 20'000);
  for (int i = 0; i < 4; ++i) latency.observe(20'000);
  latency.observe(900'000);  // an engine's first pass
  CHECK(latency.us() == 20'000);
  // Out of bounds: ignored.
  latency.observe(-1);
  latency.observe(FrameLatency::kMaxSampleUs + 1);
  CHECK(latency.us() == 20'000);
  // An overload that lasts: the median follows it within a few frames.
  for (int i = 0; i < 3; ++i) latency.observe(120'000);
  CHECK(latency.us() == 20'000);  // five at 20 ms, one at 900 ms, three at 120 ms
  latency.observe(120'000);       // the oldest leaves: four at 20 ms, four at 120 ms
  CHECK(latency.us() == 120'000);
  for (std::size_t i = 0; i < FrameLatency::kSamples; ++i) latency.observe(30'000);
  CHECK(latency.us() == 30'000);  // the old ones have left the window
}

TEST_CASE("Retard des images : prête une période plus loin, ou après le retard mesuré", "[app][latency]") {
  const ClockSnapshot now{.media_us = 1'000'000, .host_us = 500'000, .rate = 1.0, .epoch = 0, .valid = true};
  // Without a measured delay, or shorter than a period: one period later.
  CHECK(ready_media_us(now, 510'000, 41'667, 0) == 1'051'667);
  CHECK(ready_media_us(now, 510'000, 41'667, 30'000) == 1'051'667);
  // GPU overwhelmed: the delay wins.
  CHECK(ready_media_us(now, 510'000, 41'667, 150'000) == 1'160'000);
  // At double speed, the delay counts double in media time.
  const ClockSnapshot fast{.media_us = 1'000'000, .host_us = 500'000, .rate = 2.0, .epoch = 0, .valid = true};
  CHECK(ready_media_us(fast, 500'000, 0, 100'000) == 1'200'000);
}

}  // namespace
}  // namespace kirari::app::play
