// The window's events during an export (export_events.h): SDL3 sends a close request and a quit for a single
// click on the last window's close button, which must ask once (D41-03); the cancellation takes two presses.
#include "app/play/export/export_events.h"

#include <cstdint>
#include <optional>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_init.h>
#include <SDL3/SDL_keycode.h>
#include <catch2/catch_test_macros.hpp>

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

}  // namespace
}  // namespace kirari::app::play
