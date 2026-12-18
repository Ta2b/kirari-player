#include "app/play/ui/motion.h"

#include <algorithm>
#include <cmath>
#include <numbers>

#include <catch2/catch_test_macros.hpp>

#include "app/play/ui/button_motion.h"

using namespace kirari::app::play;

TEST_CASE("une apparition amortie, qui repart d'où elle en était", "[motion]") {
  set_reduced_motion(false);
  Appear appear(100);
  CHECK(appear.amount(0) == 0.0F);
  CHECK_FALSE(appear.moving(0));
  appear.follow(true, 1000);
  CHECK(appear.moving(1050));
  const float half = appear.amount(1050);
  CHECK(half > 0.5F);  // fast at the start
  CHECK(half < 1.0F);
  CHECK(appear.amount(1100) == 1.0F);
  CHECK_FALSE(appear.moving(1100));
  // The wish changes on the way: the disappearance starts from where the appearance was.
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

TEST_CASE("un bouton de la barre : survol sans dépassement, tours qui s'ajoutent", "[motion]") {
  set_reduced_motion(false);
  ButtonMotions buttons;
  ButtonMotion& entering = buttons.follow(7, true, false, false, 0.0F, 0);
  CHECK(entering.entered);
  CHECK_FALSE(buttons.follow(7, true, false, false, 0.016F, 16'000).entered);
  // The hover rises without ever overshooting its target, or going back down on the way: no going back.
  float last = 0.0F;
  for (int i = 2; i < 60; ++i) {
    const float now = buttons.follow(7, true, false, false, 0.016F, i * 16'000).hover.value;
    CHECK(now >= last);
    CHECK(now <= 1.0F);
    last = now;
  }
  CHECK(buttons.follow(7, true, false, false, 0.016F, 1'000'000).hover.value > 0.99F);

  ButtonMotion gear;
  constexpr float kQuarter = std::numbers::pi_v<float> / 2.0F;
  gear.spin(kQuarter, 600'000, 0);
  CHECK(gear.turn(0) == 0.0F);
  CHECK(gear.turn(100'000) < kQuarter * 0.15F);  // slow start
  CHECK(gear.turn(600'000) == kQuarter);
  // Another quarter started halfway is added to what remained, without a jump.
  const float midway = gear.turn(1'000'000 + 300'000);
  gear.spin(kQuarter, 600'000, 1'000'000);
  const float before = gear.turn(1'300'000);
  gear.spin(kQuarter, 600'000, 1'300'000);
  CHECK(gear.turn(1'300'000) == before);
  CHECK(std::abs(gear.turn(1'900'000) - 3.0F * kQuarter) < 1e-5F);
  CHECK(midway == kQuarter);
}
