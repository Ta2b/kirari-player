// Measurements beyond the capacity are no longer ignored.
#include "core/sample_reservoir.h"

#include <algorithm>

#include <catch2/catch_test_macros.hpp>

namespace kirari::core {

TEST_CASE("Reservoir: under capacity, everything is kept", "[core][profile]") {
  SampleReservoir<float> reservoir(8);
  for (int i = 0; i < 5; ++i) reservoir.add(static_cast<float>(i));
  CHECK(reservoir.kept().size() == 5);
  CHECK(reservoir.seen() == 5);
  CHECK(reservoir.total() == 10.0);
}

TEST_CASE("Reservoir: beyond, the end of the playback counts as much as the start", "[core][profile]") {
  // A first half at 1 ms, a second at 3 ms (the warm-up): the sample sees both.
  SampleReservoir<float> reservoir(1000);
  for (int i = 0; i < 100000; ++i) reservoir.add(i < 50000 ? 1.0F : 3.0F);
  CHECK(reservoir.kept().size() == 1000);
  CHECK(reservoir.seen() == 100000);
  CHECK(reservoir.total() == 200000.0);
  const auto late = std::ranges::count(reservoir.kept(), 3.0F);
  CHECK(late > 400);
  CHECK(late < 600);
}

}  // namespace kirari::core
