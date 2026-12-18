#include "core/vrr_floor.h"

#include <catch2/catch_test_macros.hpp>

namespace kirari::core {

TEST_CASE("VRR: a frame held 83 ms is presented again 4 times, at equal intervals", "[core][vrr]") {
  const std::int64_t floor = vrr_floor_us(48);
  CHECK(floor == 18'939);
  const std::int64_t step = floor_step_us(83'000, floor);
  CHECK(step > 16'000);
  CHECK(step < 17'200);
  CHECK(83'000 / step == 5);  // 5 intervals: the original presentation and 4 more
  CHECK(step <= floor);
}

TEST_CASE("VRR: at or below the floor, or without a floor, nothing is presented again", "[core][vrr]") {
  CHECK(floor_step_us(18'000, 18'939) == 18'000);
  CHECK(floor_step_us(18'939, 18'939) == 18'939);
  CHECK(floor_step_us(100'000, 0) == 100'000);
  CHECK(vrr_floor_us(0) == 0);
  // Never tighter than the display (165 Hz: 6,061 µs): a frame held 10.4 ms under a 7 ms floor is not
  // presented again; held 14 ms, once, at 7 ms.
  CHECK(floor_step_us(10'400, 7'000, 6'061) == 10'400);
  CHECK(floor_step_us(14'000, 7'000, 6'061) == 7'000);
  CHECK(floor_step_us(83'000, vrr_floor_us(48), 6'061) == floor_step_us(83'000, vrr_floor_us(48)));
}

}  // namespace kirari::core
