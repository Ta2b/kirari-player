// Interaction first (session/interaction_yield.h): resizing, menu open on a struggling playback.
#include "app/play/session/interaction_yield.h"

#include <catch2/catch_test_macros.hpp>

using namespace kirari::app::play;

TEST_CASE("Interaction d'abord : le redimensionnement suspend l'interpolation un instant", "[app][yield]") {
  InteractionYield y;
  CHECK_FALSE(y.tick(1'000'000, 1920, 1080, false, 0));  // first size: not a resize
  CHECK(y.tick(1'100'000, 1280, 720, false, 0));
  CHECK(y.tick(1'100'000 + kResizeYieldUs - 1, 1280, 720, false, 0));
  CHECK_FALSE(y.tick(1'100'000 + kResizeYieldUs, 1280, 720, false, 0));
}

TEST_CASE("Interaction d'abord : le menu ne suspend que sur une lecture qui peine", "[app][yield]") {
  InteractionYield y;
  CHECK_FALSE(y.tick(1'000'000, 1920, 1080, false, 0));
  CHECK_FALSE(y.tick(1'100'000, 1920, 1080, true, 0));  // smooth playback: nothing changes
  CHECK_FALSE(y.tick(1'200'000, 1920, 1080, false, 0));
  CHECK_FALSE(y.tick(1'300'000, 1920, 1080, false, 3));  // three missed frames
  CHECK(y.tick(1'400'000, 1920, 1080, true, 3));         // menu open: suspended
  // Held as long as the menu stays open, even when nothing is missing any more.
  CHECK(y.tick(1'400'000 + 2 * kStruggleRecentUs, 1920, 1080, true, 3));
  CHECK_FALSE(y.tick(1'400'000 + 2 * kStruggleRecentUs + 1, 1920, 1080, false, 3));  // closed: resumed
}
