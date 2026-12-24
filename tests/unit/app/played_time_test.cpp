// The time of a video really played (played_time.h).
#include "app/play/session/played_time.h"

#include <cstdint>

#include <catch2/catch_test_macros.hpp>

#include "app/play/session/input.h"

using namespace kirari::app::play;

namespace {

constexpr std::int64_t kRoundUs = 250'000;

// The player's rounds: the clock moves on, the position as the test says.
struct Rounds {
  PlayedTime played;
  std::int64_t now_us = 7'000'000;
  std::int64_t position_us = 0;

  void at(std::int64_t position) {
    now_us += kRoundUs;
    position_us = position;
    played.follow(now_us, position);
  }
  void play(std::int64_t length_us) {
    for (std::int64_t done = 0; done < length_us; done += kRoundUs) at(position_us + kRoundUs);
  }
};

}  // namespace

TEST_CASE("Played time: pauses and seeks do not count", "[app][played_time]") {
  Rounds rounds;
  rounds.at(0);
  rounds.play(10'000'000);
  CHECK(rounds.played.total_us() == 10'000'000);
  for (int i = 0; i < 40; ++i) rounds.at(rounds.position_us);  // paused
  CHECK(rounds.played.total_us() == 10'000'000);
  rounds.at(1'200'000'000);  // a click near the end
  rounds.at(5'000'000);      // then back
  CHECK(rounds.played.total_us() == 10'000'000);
  for (int i = 0; i < 30; ++i) rounds.at(rounds.position_us + 5'000'000);  // the arrow key held
  CHECK(rounds.played.total_us() == 10'000'000);
  rounds.play(2'000'000);
  CHECK(rounds.played.total_us() == 12'000'000);
}

TEST_CASE("Played time: a video resumed or reopened counts from there", "[app][played_time]") {
  Rounds rounds;
  rounds.at(kNoPts);         // no frame yet
  rounds.at(1'100'000'000);  // resumed there: a place, not playback
  CHECK(rounds.played.total_us() == 0);
  rounds.play(3'000'000);
  rounds.at(kNoPts);  // the chain reopens
  rounds.at(1'103'000'000);
  rounds.play(1'000'000);
  CHECK(rounds.played.total_us() == 4'000'000);
}

TEST_CASE("Played time: a late round counts what played meanwhile", "[app][played_time]") {
  PlayedTime played;
  played.follow(0, 0);
  played.follow(3'000'000, 3'000'000);  // the window was busy, the video went on
  CHECK(played.total_us() == 3'000'000);
}
