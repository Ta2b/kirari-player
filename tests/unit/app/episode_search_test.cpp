// The episodes beside the video asked to its folder (app/play/player/episode_search.h): a share that wakes
// its disks never holds the caller, and the step a key asked for is answered once.
#include "app/play/player/episode_search.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <future>
#include <memory>
#include <optional>
#include <thread>

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

using namespace std::chrono_literals;

const std::filesystem::path kCurrent = "ep02.mkv";
const EpisodesBeside kBeside{.previous = "ep01.mkv", .next = "ep03.mkv"};

// A folder that answers only once woken; its looks outlive the test that gave up on them.
struct SleepingFolder {
  std::promise<void> alarm;
  std::shared_future<void> awake = alarm.get_future().share();
  std::shared_ptr<std::atomic<int>> looks = std::make_shared<std::atomic<int>>(0);

  EpisodeSearch::Look look(EpisodesBeside beside = kBeside) const {
    return [awake = awake, looks = looks, beside](const std::filesystem::path&) {
      ++*looks;
      awake.wait();
      return beside;
    };
  }
  void wake() { alarm.set_value(); }
};

std::optional<EpisodeSearch::Step> landed(EpisodeSearch& search, std::chrono::milliseconds limit = 10s) {
  const auto end = std::chrono::steady_clock::now() + limit;
  while (std::chrono::steady_clock::now() < end) {
    if (auto step = search.take_step(kCurrent)) return step;
    std::this_thread::sleep_for(1ms);
  }
  return std::nullopt;
}

}  // namespace

TEST_CASE("Neighbouring episodes: a sleeping folder holds neither the titles nor a step", "[app][episodes]") {
  SleepingFolder folder;
  EpisodeSearch search(folder.look());
  const auto asked = std::chrono::steady_clock::now();
  CHECK(search.follow(kCurrent) == nullptr);
  CHECK_FALSE(search.take_step(kCurrent));  // nothing asked for
  search.step(1);
  CHECK_FALSE(search.take_step(kCurrent));
  CHECK_FALSE(search.silent());
  CHECK(std::chrono::steady_clock::now() - asked < 1s);
  folder.wake();
  const auto step = landed(search);
  REQUIRE(step);
  CHECK(step->answered);
  CHECK(step->direction == 1);
  CHECK(step->file == kBeside.next);
  CHECK_FALSE(search.take_step(kCurrent));  // once
  // The titles and the step came out of one reading of the folder.
  REQUIRE(search.follow(kCurrent) != nullptr);
  CHECK(search.follow(kCurrent)->previous == kBeside.previous);
  CHECK(*folder.looks == 1);
}

TEST_CASE("Neighbouring episodes: a step reads the folder again, the last request counts",
          "[app][episodes]") {
  SleepingFolder folder;
  folder.wake();
  EpisodeSearch search(folder.look({.previous = "ep01.mkv", .next = std::nullopt}));
  search.step(-1);
  search.step(1);
  auto step = landed(search);
  REQUIRE(step);
  CHECK(step->answered);
  CHECK_FALSE(step->file);  // the last episode: said as such, not as a silent folder
  const int before = *folder.looks;
  search.step(-1);
  step = landed(search);
  REQUIRE(step);
  CHECK(step->file == std::filesystem::path("ep01.mkv"));
  CHECK(*folder.looks == before + 1);
}

TEST_CASE("Neighbouring episodes: a silent folder is told, and the video's end takes the step back",
          "[app][episodes]") {
  SleepingFolder folder;
  EpisodeSearch search(folder.look(), 20ms);
  search.step(1);
  const auto step = landed(search);
  REQUIRE(step);
  CHECK_FALSE(step->answered);
  CHECK_FALSE(step->file);
  CHECK(search.silent());
  search.step(-1);
  CHECK(search.give_up_step() == -1);
  CHECK_FALSE(search.give_up_step());
  CHECK_FALSE(search.take_step(kCurrent));
  folder.wake();
}

}  // namespace kirari::app::play
