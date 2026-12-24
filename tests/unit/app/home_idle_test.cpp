// The idle home screen's pace (app/play/ui/home_idle.h).
#include "app/play/ui/home_idle.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_init.h>
#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/ui/home_recent.h"
#include "app/play/ui/home_screen.h"
#include "app/play/ui/home_view.h"

namespace kirari::app::play {
namespace {

// The frames of one minute of home screen, one event at each instant of `events` (µs, increasing).
int frames_in_a_minute(std::initializer_list<std::int64_t> events, bool busy) {
  int frames = 0;
  std::int64_t last_event = 0;
  const auto* next = events.begin();
  for (std::int64_t now = 0; now < 60'000'000;) {
    ++frames;
    std::int64_t wake = now + home_wait_ms(now, last_event, busy) * 1'000LL;
    if (next != events.end() && *next < wake) {  // an event wakes the wait
      wake = *next;
      last_event = *next++;
    }
    now = wake;
  }
  return frames;
}

}  // namespace

TEST_CASE("Home: at rest, one frame every 100 ms instead of 16 (A24-17)", "[app][home]") {
  // Before: 3,750 frames per minute, whatever happens (60,000 / 16). After: two seconds at full pace, then
  // ten frames per second.
  CHECK(frames_in_a_minute({}, false) == 125 + 580);
  // Something moves without an event (message, file dialog, scripted session): full pace.
  CHECK(frames_in_a_minute({}, true) == 3'750);
}

TEST_CASE("Home: an event restores the full pace at once", "[app][home]") {
  CHECK(home_wait_ms(10'000'000, 0, false) == kHomeIdleMs);
  CHECK(home_wait_ms(10'000'000, 9'999'000, false) == kHomeFrameMs);
  CHECK(home_wait_ms(10'000'000, 8'000'000, false) == kHomeIdleMs);
  CHECK(home_wait_ms(10'000'000, 8'000'001, false) == kHomeFrameMs);
  // A mouse movement at 30 s: the 100 ms wait is cut, then two seconds at full pace.
  const int moved = frames_in_a_minute({30'000'000}, false);
  CHECK(moved > 705);
  CHECK(moved < 705 + 130);
}

TEST_CASE("Home: a dropped file is sorted by its extension, without reading the disk (A24-15)",
          "[app][home]") {
  CHECK(drop_kind("/nowhere/Épisode 01.MKV") == DropKind::Video);
  CHECK(drop_kind("episode.mp4") == DropKind::Video);
  CHECK(drop_kind("episode.fr.ASS") == DropKind::Subtitles);
  CHECK(drop_kind("episode.srt") == DropKind::Subtitles);
  CHECK(drop_kind("episode.fr.vtt") == DropKind::Subtitles);
  CHECK(drop_kind("poster.png") == DropKind::Other);
  CHECK(drop_kind("folder") == DropKind::Other);
  // An event other than a dropped file: nothing, and the window is not touched.
  SDL_Event other{};
  other.type = SDL_EVENT_KEY_DOWN;
  CHECK_FALSE(dropped(other));
  raise_for_forwarded(other);
}

TEST_CASE("Home: a dropped video or a clicked line opens without asking the disk", "[app][home]") {
  // Neither exists: a share that does not answer would hold the window during the question. The probe that
  // opens the video says what is wrong with it, on its thread.
  const std::string path = "/nowhere/kirari/ep05.mkv";
  SDL_Event event{};
  event.type = SDL_EVENT_DROP_FILE;
  event.drop.data = path.c_str();
  const std::optional<Dropped> drop = dropped(event);
  REQUIRE(drop);
  CHECK(drop->kind == DropKind::Video);
  CHECK(drop->path == path);

  HomeView view;
  CHECK(dropped_on_home(view, *drop) == std::filesystem::path(path));
  CHECK(view.problem.empty());
  view.recent = {RecentRow{.file = path}};
  view.open_recent = 0;
  CHECK(recent_actions(view, RecentStore{}) == std::filesystem::path(path));
  CHECK(view.problem.empty());
  CHECK_FALSE(view.open_recent);
}

TEST_CASE("Home: the arrows go through the videos to resume, Enter opens one", "[app][home]") {
  HomeView view;
  const auto press = [&view](SDL_Keycode code, SDL_Keymod mod = SDL_KMOD_NONE, bool repeat = false) {
    SDL_KeyboardEvent key{};
    key.type = SDL_EVENT_KEY_DOWN;
    key.key = code;
    key.mod = mod;
    key.down = true;
    key.repeat = repeat;
    return recent_key(view, key);
  };
  CHECK_FALSE(press(SDLK_DOWN));  // no list
  CHECK_FALSE(press(SDLK_RETURN));

  view.recent = {RecentRow{.file = "/a/1.mkv"}, RecentRow{.file = "/a/2.mkv"}, RecentRow{.file = "/a/3.mkv"}};
  CHECK_FALSE(press(SDLK_RETURN));  // no line chosen yet
  CHECK(press(SDLK_DOWN));
  CHECK(view.chosen_recent == 0U);
  CHECK(press(SDLK_UP));  // the first one stays
  CHECK(view.chosen_recent == 0U);
  CHECK(press(SDLK_DOWN));
  CHECK(press(SDLK_DOWN, SDL_KMOD_NONE, true));  // held
  CHECK(press(SDLK_DOWN));
  CHECK(view.chosen_recent == 2U);  // and the last one
  CHECK_FALSE(press(SDLK_UP, SDL_KMOD_CTRL));
  CHECK_FALSE(press(SDLK_RETURN, SDL_KMOD_ALT));  // full screen
  CHECK_FALSE(press(SDLK_Q));
  CHECK(press(SDLK_RETURN, SDL_KMOD_NONE, true));  // held since the video before
  CHECK_FALSE(view.open_recent);
  CHECK(press(SDLK_RETURN));
  CHECK(recent_actions(view, RecentStore{}) == std::filesystem::path("/a/3.mkv"));

  view.behind = true;
  CHECK_FALSE(press(SDLK_UP));
  CHECK_FALSE(press(SDLK_RETURN));
  CHECK(view.chosen_recent == 2U);
  CHECK_FALSE(view.open_recent);
  view.behind = false;

  view.chosen_recent.reset();
  CHECK(press(SDLK_UP));  // from the end
  CHECK(view.chosen_recent == 2U);
  // A line removed with the mouse: the choice does not slide to another video.
  RecentStore{}.load(view);
  CHECK_FALSE(view.chosen_recent);
}

TEST_CASE("Home: what is dropped and does not play is named on the card", "[app][home]") {
  i18n::set_language(i18n::Language::English);
  HomeView view;
  CHECK_FALSE(dropped_on_home(view, {.path = "/anime/Frieren S1", .kind = DropKind::Other}));
  CHECK(view.problem == "Not a video: Frieren S1");
  CHECK_FALSE(dropped_on_home(view, {.path = "/anime/ep05.ass", .kind = DropKind::Subtitles}));
  CHECK(view.problem == "Not a video: ep05.ass");
}

TEST_CASE(
    "Waiting: a video received during the wizard, the installation or the calibration is not lost "
    "(B29-04)",
    "[app][home]") {
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-deferred-drops";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::string video = (dir / "ep02.mkv").string();
  const std::string text = (dir / "notes.txt").string();
  std::ofstream(video) << "v";
  std::ofstream(text) << "t";
  const auto drop = [](const std::string& path) {
    SDL_Event event{};
    event.type = SDL_EVENT_DROP_FILE;
    event.drop.data = path.c_str();
    return event;
  };
  SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
  {
    DeferredDrops drops;
    SDL_Event key{};
    key.type = SDL_EVENT_KEY_DOWN;
    CHECK_FALSE(drops.keep(key));   // another event goes its way
    CHECK(drops.keep(drop(text)));  // a drop that is not a video is discarded, without keeping anything
    CHECK(drops.files().empty());
    CHECK(drops.keep(drop(video)));
    REQUIRE(drops.files().size() == 1);
  }  // the end of the wait gives the video back to the queue
  std::optional<std::string> back;
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!back && std::chrono::steady_clock::now() < until) {
    SDL_Event event;
    if (SDL_WaitEventTimeout(&event, 50) && event.type == SDL_EVENT_DROP_FILE && event.drop.data != nullptr)
      back = event.drop.data;
  }
  CHECK(back == video);
  SDL_Quit();
  std::filesystem::remove_all(dir);
}

}  // namespace kirari::app::play
