// Interaction first (session/interaction_yield.h): resizing, menu open on a struggling playback.
#include "app/play/session/interaction_yield.h"

#include <catch2/catch_test_macros.hpp>

using namespace kirari::app::play;

TEST_CASE("Interaction first: resizing suspends interpolation for a moment", "[app][yield]") {
  InteractionYield y;
  CHECK_FALSE(y.tick(1'000'000, 1920, 1080, false, 0));  // first size: not a resize
  CHECK(y.tick(1'100'000, 1280, 720, false, 0));
  CHECK(y.tick(1'100'000 + kResizeYieldUs - 1, 1280, 720, false, 0));
  CHECK_FALSE(y.tick(1'100'000 + kResizeYieldUs, 1280, 720, false, 0));
}

TEST_CASE("Interaction first: the menu only suspends during sustained frame misses", "[app][yield]") {
  InteractionYield y;
  CHECK_FALSE(y.tick(1'000'000, 1920, 1080, false, 0));
  CHECK_FALSE(y.tick(1'100'000, 1920, 1080, true, 0));   // smooth playback: nothing changes
  CHECK_FALSE(y.tick(1'200'000, 1920, 1080, false, 0));
  // 1-2 transient missed frames do not suspend interpolation when opening the menu.
  CHECK_FALSE(y.tick(1'300'000, 1920, 1080, false, 2));
  CHECK_FALSE(y.tick(1'350'000, 1920, 1080, true, 2));
  CHECK_FALSE(y.tick(1'400'000, 1920, 1080, false, 2));
  // Reaching kStruggleMisses within kStruggleWindowUs suspends while the menu is open.
  CHECK_FALSE(y.tick(1'500'000, 1920, 1080, false, 3));
  CHECK(y.tick(1'600'000, 1920, 1080, true, 3));
  // Automatically resumes once no misses occur for kStruggleWindowUs, even with the menu still open.
  CHECK_FALSE(y.tick(1'500'000 + kStruggleWindowUs, 1920, 1080, true, 3));
  // Closing the menu immediately resumes even right after a burst of misses.
  CHECK(y.tick(1'600'000 + kStruggleWindowUs, 1920, 1080, true, 6));
  CHECK_FALSE(y.tick(1'600'000 + kStruggleWindowUs + 1, 1920, 1080, false, 6));
}
