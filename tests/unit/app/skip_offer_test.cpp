// The "Skip opening" button: alone at the start of the opening, automatic skip counted in playback time,
// Escape cancelling it, and an opening already skipped that is not skipped again.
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

TEST_CASE("Skip: alone at the start of the credits, then with the bar only", "[app][skip_offer]") {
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

TEST_CASE("Automatic skip: the delay counts playback, not the clock", "[app][skip_offer]") {
  SkipOffer offer;
  std::vector<Input> actions;
  const SkipChoice choice{.button = false, .automatic = true, .delay_s = 3};
  offer.follow(0, at(10'000'000), choice, false, actions);
  CHECK(offer.visible());  // the button fills even without a permanent "Skip"
  CHECK(offer.countdown() == 0.0F);
  offer.follow(60'000'000, at(11'500'000), choice, false, actions);  // paused for a long time
  CHECK(actions.empty());
  CHECK(offer.countdown() == 0.5F);
  offer.follow(61'500'000, at(13'000'000), choice, false, actions);
  CHECK(skipped(actions));

  // Back in the opening: it is not skipped again.
  actions.clear();
  offer.follow(62'000'000, at(100'000'000), choice, false, actions);
  offer.follow(63'000'000, at(20'000'000), choice, false, actions);
  offer.follow(70'000'000, at(27'000'000), choice, false, actions);
  CHECK(actions.empty());
  CHECK(offer.countdown() < 0.0F);

  // Another video: again.
  offer.forget();
  offer.follow(80'000'000, at(10'000'000), choice, false, actions);
  offer.follow(84'000'000, at(14'000'000), choice, false, actions);
  CHECK(skipped(actions));
}

TEST_CASE("Automatic skip: 0 s skips at once, Escape cancels", "[app][skip_offer]") {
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
  CHECK(later.visible());  // the button stays, as without automatic skipping
}

TEST_CASE("The next episode card holds the end: neither Enter nor the automatic skip act (E37-05)",
          "[app][skip_offer]") {
  SkipOffer offer;
  std::vector<Input> actions;
  const SkipChoice card{.button = true, .automatic = true, .delay_s = 3, .next_card = true};
  offer.follow(0, at(10'000'000), card, true, actions);
  CHECK_FALSE(offer.visible());
  offer.follow(5'000'000, at(15'000'000), card, true, actions);
  CHECK(actions.empty());
  // "Watch credits" closes the card: the theme still plays, no countdown comes back on it.
  SkipChoice watched = card;
  watched.next_card = false;
  offer.follow(6'000'000, at(16'000'000), watched, true, actions);
  offer.follow(9'000'000, at(19'000'000), watched, true, actions);
  CHECK(actions.empty());
}

}  // namespace
}  // namespace kirari::app::play
