// Auto mode limits (core/auto_limits.h): the highest multiplier the display shows, the chosen cap.
#include "core/auto_limits.h"

#include <cmath>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

using kirari::core::auto_ceiling;
using kirari::core::auto_limit_hz;
using kirari::core::kMaxInstantsPerPair;

TEST_CASE("Auto: the highest multiplier the display shows", "[core][auto_limits]") {
  CHECK(auto_ceiling(165.0, 23.976) == 6);  // 143.86 fps under 165 Hz
  CHECK(auto_ceiling(120.0, 23.976) == 5);  // 119,88
  CHECK(auto_ceiling(60.0, 23.976) == 2);
  CHECK(auto_ceiling(144.0, 24.0) == 6);  // 1 % margin
  CHECK(auto_ceiling(240.0, 23.976) == 10);
  // The fastest displays all the way: nothing stops before them.
  CHECK(auto_ceiling(360.0, 23.976) == 15);
  CHECK(auto_ceiling(540.0, 23.976) == 22);
  CHECK(auto_ceiling(720.0, 23.976) == 30);
  CHECK(auto_ceiling(1000.0, 23.976) == 42);
  CHECK(auto_ceiling(5000.0, 23.976) == static_cast<int>(kMaxInstantsPerPair));  // a refresh rate read wrong
  CHECK(auto_ceiling(0.0, 24.0) == 1);
  CHECK(auto_ceiling(165.0, 1000.0) == 1);  // cadence source absurde
  CHECK(auto_ceiling(165.0, 2.0) == 1);
  CHECK(auto_ceiling(std::nan(""), 23.976) == 1);
  CHECK(auto_ceiling(144.0, std::nan("")) == 1);
}

TEST_CASE("Auto: the chosen ceiling bounds the rate, never above the display", "[core][auto_limits]") {
  CHECK(auto_ceiling(auto_limit_hz(165.0, 60), 23.976) == 2);   // ≤ 60 fps: ×2 (47.95)
  CHECK(auto_ceiling(auto_limit_hz(165.0, 120), 23.976) == 5);  // ≤ 120 fps: ×5 (119.88)
  CHECK(auto_ceiling(auto_limit_hz(165.0, 0), 23.976) == 6);
  CHECK(auto_limit_hz(0.0, 60) == 0.0);  // unknown display: unchanged
}

TEST_CASE("the Steady cadence rounds the ceiling to whole periods (Q5)", "[auto_limits]") {
  using kirari::core::steady_cap_fps;
  CHECK(steady_cap_fps(165.0, 120) == Catch::Approx(82.5));
  CHECK(steady_cap_fps(165.0, 146) == Catch::Approx(82.5));
  CHECK(steady_cap_fps(165.0, 160) == Catch::Approx(165.0));  // above the cap
  CHECK(steady_cap_fps(144.0, 72) == Catch::Approx(72.0));
  CHECK(steady_cap_fps(0.0, 120) == Catch::Approx(120.0));
  CHECK(steady_cap_fps(165.0, 0) == Catch::Approx(0.0));
}
