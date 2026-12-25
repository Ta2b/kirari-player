// How much further P3 goes than BT.709, hue by hue (render/gamut_widening.h).
#include "render/gamut_widening.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

namespace kirari::render {

TEST_CASE("gamut widening: P3 contains BT.709, without a corner from one hue to the next", "[render]") {
  const std::array<float, kWideningHues>& values = p3_widening();
  CHECK(std::ranges::min(values) > 1.0F);
  CHECK(std::ranges::max(values) < 1.45F);
  for (std::size_t i = 0; i < values.size(); ++i) {
    const float next = values.at((i + 1) % values.size());
    CAPTURE(2 * i, values.at(i), next);
    CHECK(std::abs(next / values.at(i) - 1.0F) < 0.04F);
  }
}

TEST_CASE("gamut widening: more room for greens and azures than for reds and blues", "[render]") {
  const auto at = [](std::size_t degrees) { return static_cast<double>(p3_widening().at(degrees / 2)); };
  CHECK(at(30) == Catch::Approx(1.124).margin(0.01));
  CHECK(at(158) == Catch::Approx(1.38).margin(0.01));
  CHECK(at(230) == Catch::Approx(1.317).margin(0.01));
  CHECK(at(276) == Catch::Approx(1.014).margin(0.01));
}

}  // namespace kirari::render
