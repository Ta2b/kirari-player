// The "Skip opening" button: alone at the start of the opening, automatic skip counted in playback time,
// Escape cancelling it, and an opening already skipped that is not skipped again.
#include "app/play/ui/skip_offer.h"

#include <variant>

#include <catch2/catch_test_macros.hpp>

#include "app/play/ui/next_card.h"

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

TEST_CASE("Skip: the theme skipped while paused no longer offers it", "[app][skip_offer]") {
  SkipOffer offer;
  std::vector<Input> actions;
  const SkipChoice choice{.button = true};
  offer.follow(0, at(50'000'000), choice, true, actions);
  REQUIRE(offer.visible());
  // The image on screen at the start of the next chapter begins just before it.
  ControlsView view = at(99'970'000);
  view.paused = true;
  view.sought_us = 100'000'000;
  offer.follow(100'000, view, choice, true, actions);
  CHECK_FALSE(offer.visible());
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

TEST_CASE("Automatic skip: without a delay either, it waits for the menu to close", "[app][skip_offer]") {
  SkipOffer offer;
  std::vector<Input> actions;
  SkipChoice choice{.automatic = true, .delay_s = 0, .menu_open = true};
  offer.follow(0, at(10'000'000), choice, false, actions);
  offer.follow(500'000, at(10'500'000), choice, false, actions);
  CHECK(actions.empty());
  choice.menu_open = false;
  offer.follow(1'000'000, at(11'000'000), choice, false, actions);
  CHECK(skipped(actions));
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

TEST_CASE("F37-02: an ending followed by a preview is skipped on its own, next episode or not",
          "[app][skip_offer]") {
  const std::vector<ChapterMark> chapters{{0, ""}, {1'300'000'000, "Ending"}, {1'390'000'000, "Preview"}};
  const auto view = [&](std::int64_t position_us) {
    ControlsView v;
    v.duration_us = 1'420'000'000;
    v.position_us = position_us;
    v.chapters = chapters;
    return v;
  };
  SkipOffer offer;
  std::vector<Input> actions;
  for (const std::int64_t position : {1'300'000'000LL, 1'304'000'000LL}) {
    const ControlsView v = view(position);
    const SkipChoice choice{
        .button = true, .automatic = true, .delay_s = 3, .next_card = next_card_due(v, "Show - 04")};
    offer.follow(position - 1'300'000'000, v, choice, true, actions);
  }
  CHECK(skipped(actions));
}

TEST_CASE("F37-06: a seek forward or an open menu does not bring the automatic skip closer",
          "[app][skip_offer]") {
  SkipOffer offer;
  std::vector<Input> actions;
  const SkipChoice choice{.automatic = true, .delay_s = 3};
  offer.follow(0, at(10'000'000), choice, false, actions);
  offer.follow(16'000, at(15'000'000), choice, false, actions);  // right arrow: +5 s
  CHECK(actions.empty());
  CHECK(offer.countdown() == 0.0F);
  SkipChoice menu = choice;
  menu.menu_open = true;
  offer.follow(4'016'000, at(19'000'000), menu, false, actions);
  CHECK(actions.empty());
  offer.follow(7'016'000, at(22'000'000), choice, false, actions);
  CHECK(skipped(actions));
}

}  // namespace
}  // namespace kirari::app::play
