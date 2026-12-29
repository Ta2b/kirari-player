// Several videos opened with one gesture (app/play/player/opened_together.h): the first episode plays,
// whatever the order in which the launches arrive.
#include "app/play/player/opened_together.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_init.h>
#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/player/drop_check.h"
#include "app/play/player/single_instance.h"
#include "app/play/session/episodes.h"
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
    if (const auto opened = together.opens(file, at_ms * kMs)) playing = *opened;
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

TEST_CASE("Opened together: the first is the one the others follow, in any order of arrival", "[app][drop]") {
  struct Folder {
    std::string_view name;
    std::vector<std::string_view> played;  // one after the other, from the first
    std::vector<std::string_view> left;    // their own lists (EpisodesBeside)
  };
  const std::vector<Folder> folders{
      {"groups", {"[B] Show - 01.mkv", "[A] Show - 02.mkv", "[B] Show - 03.mkv"}, {}},
      {"one-group", {"Show - 01.mkv", "Show - 02.mkv", "[SubsPlease] Show - 03.mkv"}, {}},
      {"specials", {"Show S01E01.mkv", "Show S01E02.mkv"}, {"Show S00E01.mkv"}},
      {"extras", {"Show S01E01.mkv", "Show S01E02.mkv"}, {"NCOP.mkv"}},
      {"all", {"Show S01E01.mkv", "Show S01E02.mkv"}, {"Show S00E01.mkv", "NCOP.mkv"}},
      // Names that only read together (episodes.h): the year of the series, a season then its episodes, a
      // number that ends the title.
      {"year", {"Show (2019) - 01.mkv", "Show - 02.mkv", "Show - 03.mkv"}, {}},
      {"season-dash", {"01-01.mkv", "01-02.mkv", "02-01.mkv", "02-02.mkv"}, {}},
      {"titles",
       {"11 - Toys in the Attic.mkv", "12 - Jupiter Jazz 1.mkv", "13 - Jupiter Jazz 2.mkv",
        "14 - Bohemian Rhapsody.mkv"},
       {}},
      // A title that starts with a number, its folder named after it, and one file written otherwise.
      {"86 - Eighty Six",
       {"[G] 86 - Eighty Six - 09.mkv", "86 - Eighty Six 10.mkv", "[G] 86 - Eighty Six - 11.mkv"},
       {}},
      {"gaps", {"03 - Honky Tonk Women.mkv", "12 - Jupiter Jazz 1.mkv"}, {}},
      {"next-season", {"Show - 11.mkv", "Show - 12.mkv", "Show 2 - Phantom Bullet 01.mkv"}, {}},
      {"three-series", {"Akira Quest - 12.mkv", "Banana Fish - 01.mkv", "Zeta - 03.mkv"}, {}},
  };
  const std::filesystem::path root = kirari::test::scratch_root() / "kirari-opened-together";
  std::filesystem::remove_all(root);
  for (const Folder& folder : folders) {
    const std::filesystem::path dir = root / folder.name;
    std::filesystem::create_directories(dir);
    std::vector<std::string> files;
    for (const auto* list : {&folder.played, &folder.left})
      for (const std::string_view file : *list) {
        files.push_back((dir / file).string());
        std::ofstream(dir / file) << "video";
      }
    std::ranges::sort(files);
    std::uint64_t at_ms = 5'000;
    OpenedTogether together;
    do {
      const std::vector<std::string_view> arrivals(files.begin(), files.end());
      std::vector<std::string> chain;
      for (std::optional next = played(together, arrivals, at_ms, 300); next;) {
        chain.push_back(next->filename().string());
        const EpisodesBeside beside = episodes_beside(*next, together.videos());
        next = beside.goes_on ? beside.next : std::nullopt;
      }
      CAPTURE(folder.name, files);
      CHECK(chain == std::vector<std::string>(folder.played.begin(), folder.played.end()));
      at_ms += 60'000;  // another gesture
    } while (std::ranges::next_permutation(files).found);
  }
  std::filesystem::remove_all(root);
}

// The neighbours that tell the numbers of a whole folder (episodes.h) are not opened.
TEST_CASE("Opened together: a few episodes of a folder start with the lowest number before the titles",
          "[app][drop]") {
  constexpr std::array<std::array<std::string_view, 2>, 4> kPairs{{
      {"/s/03 - Honky Tonk Women.mkv", "/s/12 - Jupiter Jazz 1.mkv"},
      {"/s/12 - Jupiter Jazz 1.mkv", "/s/25 - The Real Folk Blues 2.mkv"},
      {"/s/13 - Jupiter Jazz 2.mkv", "/s/25 - The Real Folk Blues 1.mkv"},
      {"/s/86 - Eighty Six 09.mkv", "/s/86 - Eighty Six 11.mkv"},  // the title's number, not an episode
  }};
  std::uint64_t at_ms = 5'000;
  OpenedTogether together;
  for (const auto& pair : kPairs) {
    const std::array<std::string_view, 2> reversed{pair[1], pair[0]};
    CAPTURE(pair);
    CHECK(played(together, pair, at_ms, 200) == pair[0]);
    CHECK(played(together, reversed, at_ms + 60'000, 200) == pair[0]);
    at_ms += 120'000;
  }
}

// Without an episode, in the order of the names; two files of one name, whichever comes first.
TEST_CASE("Opened together: specials, extras and copies have an order too", "[app][drop]") {
  constexpr std::array<std::string_view, 2> kExtras{"/s/NCED.mkv", "/s/Show S00E02.mkv"};
  constexpr std::array<std::string_view, 2> kCopies{"/s/Show - 01.mp4", "/s/Show - 01.mkv"};
  constexpr std::array<std::string_view, 2> kReversed{kCopies[1], kCopies[0]};
  OpenedTogether together;
  CHECK(played(together, kExtras, 5'000, 0) == "/s/Show S00E02.mkv");
  CHECK(played(together, kCopies, 60'000, 0) == "/s/Show - 01.mkv");
  CHECK(played(together, kReversed, 120'000, 0) == "/s/Show - 01.mkv");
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

// Through the gesture the process keeps, as the player reads it at each end of a video.
TEST_CASE("Opened together: a series goes on by itself, then the next video opened follows", "[app][drop]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-opened-series";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  for (const char* name : {"Akira Quest - 11", "Akira Quest - 12", "Banana Fish - 01", "Zeta - 03"})
    std::ofstream(dir / (std::string(name) + ".mkv")) << "video";
  const auto chain = [&dir] {
    std::vector<std::string> names;
    for (std::optional next(dir / "Akira Quest - 11.mkv"); next;) {
      names.push_back(next->stem().string());
      const EpisodesBeside beside = episodes_beside(*next, opened_with(*next));
      next = beside.goes_on ? beside.next : std::nullopt;
    }
    return names;
  };
  const std::uint64_t before = videos_received();
  CHECK(opens_now(dir / "Zeta - 03.mkv", 900'000 * kMs));
  CHECK(opens_now(dir / "Akira Quest - 11.mkv", 900'300 * kMs) == dir / "Akira Quest - 11.mkv");
  CHECK(videos_received() == before + 2);
  CHECK(chain() == std::vector<std::string>{"Akira Quest - 11", "Akira Quest - 12", "Zeta - 03"});
  CHECK(opened_with(dir.parent_path() / "Akira Quest - 12.mkv").empty());  // another folder
  // Picked by hand later: alone.
  forget_gesture();
  CHECK(videos_received() == before + 3);
  CHECK(chain() == std::vector<std::string>{"Akira Quest - 11", "Akira Quest - 12"});
  std::filesystem::remove_all(dir);
}

TEST_CASE("Opened together: a season passed to the player asks the disk once, for its first episode",
          "[app][drop]") {
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  // The question leaves 150 ms after the last video that takes the place: a machine that takes longer between
  // two arrivals is not the gesture tested here, which starts
  // again.
  bool in_time = false;
  for (int attempt = 0; attempt < 50 && !in_time; ++attempt) {
    forget_gesture();
    SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
    std::atomic<int> asked = 0;
    DropCheck check([&asked](const std::filesystem::path&, const std::filesystem::path&) {
      ++asked;
      return std::expected<bool, Refusal>(true);
    });
    const auto start = std::chrono::steady_clock::now();
    // A round of the loop between two arrivals, as during a playback.
    std::optional<DropCheck::Answer> answer;
    for (const char* const file :
         {"/season/ep4.mkv", "/season/ep1.mkv", "/season/ep12.mkv", "/season/ep3.mkv"}) {
      REQUIRE(push_forwarded_files({file}));
      SDL_Event event;
      while (SDL_PollEvent(&event))
        if (auto drop = dropped(event)) check.start(drop->path, "/films/current.mkv");
      if (!answer) answer = check.take();
      // Not a sleep: a loaded Mac makes one of 20 ms last 40 to 140, at every attempt.
      const auto next = std::chrono::steady_clock::now() + 5ms;
      while (std::chrono::steady_clock::now() < next) std::this_thread::yield();
    }
    if (std::chrono::steady_clock::now() - start >= 150ms) continue;
    in_time = true;
    CHECK_FALSE(answer);
    const auto until = std::chrono::steady_clock::now() + 10s;
    while (!answer && std::chrono::steady_clock::now() < until) {
      answer = check.take();
      std::this_thread::sleep_for(1ms);
    }
    REQUIRE(answer);
    CHECK(answer->video == std::filesystem::path("/season/ep1.mkv"));
    CHECK(asked == 1);
  }
  REQUIRE(in_time);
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
