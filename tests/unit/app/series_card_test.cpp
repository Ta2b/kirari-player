// The series card's time on screen: counted per round, a suspend or a long gap counting as one round only.
#include "app/play/ui/series_card.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "app/play/ui/motion.h"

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

TEST_CASE("Series card: a frame is due until its exit has cleared it", "[app][series_card]") {
  SeriesCard card;
  const SeriesQuestion question{.folder = "Frieren", .candidates = {AniListSeries{}}};
  const bool reduced =
      GENERATE(false, true);  // "Reduce animations": it goes at once, and must go all the same
  set_reduced_motion(reduced);
  std::int64_t now = 1'000'000;
  const auto turn = [&] {  // one round of the player: true if the card asked for a frame
    card.follow(now += 16'000, question, false);
    const bool due = card.due(now);
    if (due) card.composed(now);
    return due;
  };
  CHECK(turn());  // it appears
  while (now < 2'000'000) turn();
  CHECK_FALSE(turn());  // still: nothing to compose
  // The rounds a paused player skips: the last frame composed during the exit is not the empty one.
  while (card.follow(now + 16'000, question, false)) turn();
  CHECK(turn());
  CHECK_FALSE(turn());
  set_reduced_motion(false);
}

TEST_CASE("Series card: left without an answer, it comes back at the next episode", "[app][series_card]") {
  SeriesCard card;
  const SeriesQuestion question{.folder = "Frieren", .candidates = {AniListSeries{}}};
  std::int64_t now = 1'000'000;
  card.follow(now, question, false);
  for (int round = 0; round < 200; ++round) card.follow(now += 200'000, question, false);
  REQUIRE_FALSE(card.follow(now += 1'000'000, question, false));
  card.new_file();  // same folder, same series: the tracker's question has not moved
  CHECK(card.follow(now += 200'000, question, false));
  // With its whole time again, not the leftover of the previous episode.
  for (int round = 0; round < 50; ++round) card.follow(now += 200'000, question, false);
  CHECK(card.follow(now += 200'000, question, false));
  // Still on screen when the next episode opens: the loading screen has cleared it, it slides in again.
  card.composed(now);
  REQUIRE_FALSE(card.due(now));
  card.new_file();
  card.follow(now += 200'000, question, false);
  CHECK(card.due(now));
}

}  // namespace
}  // namespace kirari::app::play
