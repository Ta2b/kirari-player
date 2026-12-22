// The series card's time on screen: counted per round, a suspend or a long gap counting as one round only.
#include "app/play/ui/series_card.h"

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

TEST_CASE("Series card: a long gap between two rounds does not use up its time at once (E37-17)",
          "[app][series_card]") {
  SeriesCard card;
  const SeriesQuestion question{.folder = "Frieren", .candidates = {AniListSeries{}}};
  constexpr std::int64_t kStart = 1'000'000;
  CHECK(card.follow(kStart, question, false));
  CHECK(card.follow(kStart + 100'000, question, false));
  // The machine slept a minute: the card is still there when it wakes (before, it slid out at once).
  card.follow(kStart + 60'000'000, question, false);
  CHECK(card.follow(kStart + 61'000'000, question, false));
  // Rounds at a steady pace use up its time.
  std::int64_t now = kStart + 61'000'000;
  for (int round = 0; round < 200; ++round) card.follow(now += 200'000, question, false);
  CHECK_FALSE(card.follow(now + 1'000'000, question, false));
}

TEST_CASE("F37-12: a question asked again after none brings the card back", "[app][series_card]") {
  SeriesCard card;
  const SeriesQuestion question{.folder = "Frieren", .candidates = {AniListSeries{}}};
  std::int64_t now = 1'000'000;
  card.follow(now, question, false);
  for (int round = 0; round < 200; ++round) card.follow(now += 200'000, question, false);
  REQUIRE_FALSE(card.follow(now += 1'000'000, question, false));
  card.follow(now += 200'000, std::nullopt, false);  // "Change": the answer is forgotten
  CHECK(card.follow(now += 200'000, question, false));
}

}  // namespace
}  // namespace kirari::app::play
