// Several videos opened with one gesture (app/play/player/opened_together.h): the first episode plays,
// whatever the order in which the launches arrive.
#include "app/play/player/opened_together.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_init.h>
#include <catch2/catch_test_macros.hpp>

#include "app/play/player/drop_check.h"
#include "app/play/player/single_instance.h"
#include "app/play/ui/home_screen.h"
#include "core/types.h"

namespace kirari::app::play {
namespace {

using namespace std::chrono_literals;

constexpr std::uint64_t kMs = 1'000'000;

// The video that plays once every file has arrived, `apart_ms` from one another.
std::filesystem::path played(OpenedTogether& together, std::span<const std::string_view> arrivals,
                             std::uint64_t at_ms, std::uint64_t apart_ms) {
  std::filesystem::path playing;
  for (const std::string_view file : arrivals) {
    if (together.opens(file, at_ms * kMs)) playing = file;
    at_ms += apart_ms;
  }
  return playing;
}

}  // namespace

TEST_CASE("Opened together: a season plays its first episode, in any order of arrival", "[app][drop]") {
  constexpr std::array<std::string_view, 4> kSeason{"/s/ep4.mkv", "/s/ep1.mkv", "/s/ep12.mkv", "/s/ep3.mkv"};
  constexpr std::array<std::string_view, 3> kTens{"/s/ep10.mkv", "/s/ep2.mkv", "/s/ep11.mkv"};
  OpenedTogether together;
  CHECK(played(together, kSeason, 5'000, 0) == "/s/ep1.mkv");
  // Another gesture, slower: twelve episodes take more than a second in all.
  CHECK(played(together, kTens, 60'000, 900) == "/s/ep2.mkv");
}

TEST_CASE("Opened together: a video opened later or from another folder always plays", "[app][drop]") {
  OpenedTogether together;
  CHECK(together.opens("/s/ep1.mkv", 5'000 * kMs));
  CHECK(together.opens("/s/ep2.mkv", 6'200 * kMs));
  CHECK(together.opens("/films/z.mkv", 6'300 * kMs));  // would not follow ep2
  // The same one again: whether it plays already is DropCheck's question.
  CHECK(together.opens("/films/z.mkv", 6'400 * kMs));
}

TEST_CASE("Opened together: the launch that became the player is of the gesture", "[app][drop]") {
  constexpr std::array<std::string_view, 2> kAfter{"/s/ep3.mkv", "/s/ep5.mkv"};
  constexpr std::array<std::string_view, 2> kBefore{"/s/ep3.mkv", "/s/ep1.mkv"};
  OpenedTogether second;
  CHECK(second.opens("/s/ep2.mkv", 0));
  CHECK(played(second, kAfter, 40, 300).empty());
  OpenedTogether fourth;
  CHECK(fourth.opens("/s/ep4.mkv", 0));
  CHECK(played(fourth, kBefore, 40, 300) == "/s/ep1.mkv");
}

TEST_CASE("Opened together: a season passed to the player asks the disk once, for its first episode",
          "[app][drop]") {
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
  std::atomic<int> asked = 0;
  DropCheck check([&asked](const std::filesystem::path&, const std::filesystem::path&) {
    ++asked;
    return std::expected<bool, Refusal>(true);
  });
  // A round of the loop between two arrivals, as during a playback.
  std::optional<DropCheck::Answer> answer;
  for (const char* const file :
       {"/season/ep4.mkv", "/season/ep1.mkv", "/season/ep12.mkv", "/season/ep3.mkv"}) {
    REQUIRE(push_forwarded_files({file}));
    SDL_Event event;
    while (SDL_PollEvent(&event))
      if (auto drop = dropped(event)) check.start(drop->path, "/films/current.mkv");
    CHECK_FALSE(check.take());
    std::this_thread::sleep_for(20ms);
  }
  const auto until = std::chrono::steady_clock::now() + 10s;
  while (!answer && std::chrono::steady_clock::now() < until) {
    answer = check.take();
    std::this_thread::sleep_for(1ms);
  }
  REQUIRE(answer);
  CHECK(answer->video == std::filesystem::path("/season/ep1.mkv"));
  CHECK(asked == 1);
  SDL_Quit();
}

TEST_CASE("Opened together: of two videos opened during a wait, the later one plays", "[app][drop]") {
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
  const std::string first = "/wait/ep1.mkv";
  const std::string later = "/wait/ep2.mkv";
  const auto drop = [](const std::string& path, std::uint64_t at_ns) {
    SDL_Event event{};
    event.type = SDL_EVENT_DROP_FILE;
    event.common.timestamp = at_ns;
    event.drop.data = path.c_str();
    return event;
  };
  {
    DeferredDrops drops;
    CHECK(drops.keep(drop(first, 1'000 * kMs)));
    CHECK(drops.keep(drop(later, 31'000 * kMs)));
  }
  std::filesystem::path playing;
  SDL_Event event;
  while (SDL_PollEvent(&event))
    if (auto back = dropped(event)) playing = back->path;
  CHECK(playing == std::filesystem::path(later));
  SDL_Quit();
}

}  // namespace kirari::app::play
