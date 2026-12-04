#include "app/play/ui/motion.h"

#include <catch2/catch_test_macros.hpp>

using namespace kirari::app::play;

TEST_CASE("une apparition amortie, qui repart d'où elle en était (lot 8)", "[motion]") {
  set_reduced_motion(false);
  Appear appear(100);
  CHECK(appear.amount(0) == 0.0F);
  CHECK_FALSE(appear.moving(0));
  appear.follow(true, 1000);
  CHECK(appear.moving(1050));
  const float half = appear.amount(1050);
  CHECK(half > 0.5F);  // rapide au départ
  CHECK(half < 1.0F);
  CHECK(appear.amount(1100) == 1.0F);
  CHECK_FALSE(appear.moving(1100));
  // Le souhait change en route : la disparition part de là où l'apparition était.
  appear.follow(false, 2000);
  appear.follow(true, 2050);
  const float back = appear.amount(2050);
  CHECK(back < 1.0F);
  CHECK(back > 0.0F);
  CHECK(appear.amount(2150) == 1.0F);
  appear.restart(3000);
  CHECK(appear.amount(3000) == 0.0F);
}

TEST_CASE("« Réduire les animations » : tout est instantané", "[motion]") {
  set_reduced_motion(true);
  Appear appear(100);
  appear.follow(true, 0);
  CHECK(appear.amount(0) == 1.0F);
  CHECK_FALSE(appear.moving(0));
  appear.follow(false, 10);
  CHECK(appear.amount(10) == 0.0F);
  set_reduced_motion(false);
}
