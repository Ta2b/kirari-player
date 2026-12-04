// Le bouton « Skip opening » : seul au début du générique, passage automatique compté en temps de lecture,
// Échap qui l'annule, et un générique déjà passé qu'on ne repasse pas.
#include "app/play/ui/skip_offer.h"

#include <variant>

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

const std::vector<ChapterMark> kChapters{{0, ""}, {10'000'000, "Opening"}, {100'000'000, "Part A"}};

ControlsView at(std::int64_t position_us) {
  ControlsView view;
  view.duration_us = 1'400'000'000;
  view.position_us = position_us;
  view.chapters = kChapters;
  return view;
}

bool skipped(const std::vector<Input>& actions) {
  return actions.size() == 1 && std::holds_alternative<SkipCredits>(actions[0]);
}

TEST_CASE("Skip : seul au début du générique, puis avec la barre seulement", "[app][skip_offer]") {
  SkipOffer offer;
  std::vector<Input> actions;
  const SkipChoice choice{.button = true};
  CHECK_FALSE(offer.follow(0, at(5'000'000), choice, false, actions));
  CHECK_FALSE(offer.visible());
  CHECK(offer.follow(1'000'000, at(11'000'000), choice, false, actions));
  CHECK(offer.visible());
  CHECK(offer.offer() == 1.0F);
  offer.follow(20'000'000, at(30'000'000), choice, false, actions);
  CHECK_FALSE(offer.visible());
  offer.follow(20'100'000, at(30'100'000), choice, true, actions);
  CHECK(offer.visible());
  CHECK(actions.empty());
  CHECK(offer.countdown() < 0.0F);
}

TEST_CASE("Skip automatique : le délai compte la lecture, pas l'horloge", "[app][skip_offer]") {
  SkipOffer offer;
  std::vector<Input> actions;
  const SkipChoice choice{.button = false, .automatic = true, .delay_s = 3};
  offer.follow(0, at(10'000'000), choice, false, actions);
  CHECK(offer.visible());  // le bouton se remplit même sans « Skip » permanent
  CHECK(offer.countdown() == 0.0F);
  offer.follow(60'000'000, at(11'500'000), choice, false, actions);  // en pause longtemps
  CHECK(actions.empty());
  CHECK(offer.countdown() == 0.5F);
  offer.follow(61'500'000, at(13'000'000), choice, false, actions);
  CHECK(skipped(actions));

  // Revenu dans l'opening : il n'est pas repassé.
  actions.clear();
  offer.follow(62'000'000, at(100'000'000), choice, false, actions);
  offer.follow(63'000'000, at(20'000'000), choice, false, actions);
  offer.follow(70'000'000, at(27'000'000), choice, false, actions);
  CHECK(actions.empty());
  CHECK(offer.countdown() < 0.0F);

  // Une autre vidéo : de nouveau.
  offer.forget();
  offer.follow(80'000'000, at(10'000'000), choice, false, actions);
  offer.follow(84'000'000, at(14'000'000), choice, false, actions);
  CHECK(skipped(actions));
}

TEST_CASE("Skip automatique : 0 s passe aussitôt, Échap annule", "[app][skip_offer]") {
  SkipOffer now;
  std::vector<Input> actions;
  now.follow(0, at(10'000'000), {.automatic = true, .delay_s = 0}, false, actions);
  CHECK(skipped(actions));

  SkipOffer later;
  actions.clear();
  const SkipChoice choice{.automatic = true, .delay_s = 5};
  later.follow(0, at(10'000'000), choice, false, actions);
  CHECK(later.cancel());
  CHECK_FALSE(later.cancel());
  later.follow(1'000'000, at(19'000'000), choice, false, actions);
  CHECK(actions.empty());
  CHECK(later.visible());  // le bouton reste, comme sans passage automatique
}

}  // namespace
}  // namespace kirari::app::play
