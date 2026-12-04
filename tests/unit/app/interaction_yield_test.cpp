// L'interaction d'abord (session/interaction_yield.h) : redimensionnement, menu ouvert sur une lecture qui
// peine.
#include "app/play/session/interaction_yield.h"

#include <catch2/catch_test_macros.hpp>

using namespace kirari::app::play;

TEST_CASE("Interaction d'abord : le redimensionnement suspend l'interpolation un instant", "[app][yield]") {
  InteractionYield y;
  CHECK_FALSE(y.tick(1'000'000, 1920, 1080, false, 0));  // première taille : pas un redimensionnement
  CHECK(y.tick(1'100'000, 1280, 720, false, 0));
  CHECK(y.tick(1'100'000 + kResizeYieldUs - 1, 1280, 720, false, 0));
  CHECK_FALSE(y.tick(1'100'000 + kResizeYieldUs, 1280, 720, false, 0));
}

TEST_CASE("Interaction d'abord : le menu ne suspend que sur une lecture qui peine", "[app][yield]") {
  InteractionYield y;
  CHECK_FALSE(y.tick(1'000'000, 1920, 1080, false, 0));
  CHECK_FALSE(y.tick(1'100'000, 1920, 1080, true, 0));  // lecture fluide : rien ne change
  CHECK_FALSE(y.tick(1'200'000, 1920, 1080, false, 0));
  CHECK_FALSE(y.tick(1'300'000, 1920, 1080, false, 3));  // trois images manquées
  CHECK(y.tick(1'400'000, 1920, 1080, true, 3));         // menu ouvert : suspendue
  // Tenue tant que le menu reste ouvert, même quand plus rien ne manque.
  CHECK(y.tick(1'400'000 + 2 * kStruggleRecentUs, 1920, 1080, true, 3));
  CHECK_FALSE(y.tick(1'400'000 + 2 * kStruggleRecentUs + 1, 1920, 1080, false, 3));  // fermé : reprise
}
