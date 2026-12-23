// The window's events during an export (export_events.h): SDL3 sends a close request and a quit for a single
// click on the last window's close button, which must ask once (D41-03); the cancellation takes two presses;
// a file dropped or forwarded meanwhile is not lost.
#include "app/play/export/export_events.h"

#include <chrono>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_init.h>
#include <SDL3/SDL_keycode.h>
#include <catch2/catch_test_macros.hpp>

#include "app/play/i18n/i18n.h"
#include "app/play/player/drop_check.h"
#include "app/play/player/single_instance.h"

namespace kirari::app::play {
namespace {

void push(SDL_EventType type) {
  SDL_Event event{};
  event.type = type;
  REQUIRE(SDL_PushEvent(&event));
}

void push_key(SDL_Keycode key) {
  SDL_Event event{};
  event.type = SDL_EVENT_KEY_DOWN;
  event.key.key = key;
  REQUIRE(SDL_PushEvent(&event));
}

// The strings outlive the poll that reads them.
void push_drop(const char* path, std::string_view source) {
  SDL_Event event{};
  event.type = SDL_EVENT_DROP_FILE;
  event.drop.data = path;
  event.drop.source = source.empty() ? nullptr : source.data();
  REQUIRE(SDL_PushEvent(&event));
}

TEST_CASE("Export: closing the window asks once, whatever SDL queues", "[app][export]") {
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
  int asked = 0;
  bool answer = false;
  const ExportEventHooks hooks{.confirm_quit = [&] {
    ++asked;
    return answer;
  }};
  bool details = false;
  std::optional<std::int64_t> armed;

  SECTION("Continue: the twin event does not ask again") {
    push(SDL_EVENT_WINDOW_CLOSE_REQUESTED);
    push(SDL_EVENT_QUIT);
    CHECK_FALSE(poll_export_events(hooks, 0, details, armed));
    CHECK(asked == 1);
    CHECK_FALSE(poll_export_events(hooks, 0, details, armed));
    CHECK(asked == 1);
  }
  SECTION("Stop: a single question, then quit") {
    answer = true;
    push(SDL_EVENT_WINDOW_CLOSE_REQUESTED);
    push(SDL_EVENT_QUIT);
    CHECK(poll_export_events(hooks, 0, details, armed) == ExportEnd::Quit);
    CHECK(asked == 1);
  }
  SECTION("Escape twice within the delay cancels, once does not") {
    push_key(SDLK_ESCAPE);
    CHECK_FALSE(poll_export_events(hooks, 0, details, armed));
    CHECK(armed == 0);
    push_key(SDLK_ESCAPE);
    CHECK(poll_export_events(hooks, kCancelConfirmUs / 2, details, armed) == ExportEnd::Cancelled);
    armed.reset();
    push_key(SDLK_Q);
    CHECK_FALSE(poll_export_events(hooks, 0, details, armed));
    push_key(SDLK_Q);
    CHECK_FALSE(poll_export_events(hooks, kCancelConfirmUs + 1, details, armed));  // too late: armed again
    CHECK(armed == kCancelConfirmUs + 1);
  }
  SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
  SDL_Quit();
}

TEST_CASE("Export: a video opened meanwhile is kept for after", "[app][export][drop]") {
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
  i18n::set_language(i18n::Language::English);
  DropCheck check([](const std::filesystem::path&, const std::filesystem::path&) {
    return std::expected<bool, Refusal>(true);
  });
  check.hold(true);
  std::vector<Dropped> waiting;
  const ExportEventHooks hooks{
      .keep_drop = [&](Dropped drop) { keep_drop(std::move(drop), check, "/anime/ep01.mkv", waiting); }};
  bool details = false;
  std::optional<std::int64_t> armed;
  // The file of a second launch (single_instance.h), then subtitles dropped on the window.
  push_drop("/anime/ep02.mkv", kForwardedDrop);
  push_drop("/anime/ep01.ass", {});
  CHECK_FALSE(poll_export_events(hooks, 0, details, armed));
  REQUIRE(check.pending());
  CHECK(held_drop_text(check) == "After the export: ep02.mkv");
  REQUIRE(waiting.size() == 1);
  CHECK(waiting.front().path == std::filesystem::path("/anime/ep01.ass"));
  // It does not stop the export, whose preparation reads the answers too.
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  CHECK_FALSE(check.take());
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  CHECK_FALSE(check.take());
  CHECK(check.pending());
  // The export is over: it opens.
  check.hold(false);
  CHECK(held_drop_text(check).empty());
  const auto answer = check.wait();
  REQUIRE(answer);
  CHECK(answer->video == std::filesystem::path("/anime/ep02.mkv"));
  CHECK_FALSE(check.pending());
  CHECK_FALSE(check.wait());
  SDL_Quit();
}

}  // namespace
}  // namespace kirari::app::play
