// The window's events during an export (export_events.h).
#include "app/play/export/export_events.h"

#include <utility>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_keycode.h>

#include "app/play/ui/home_screen.h"

namespace kirari::app::play {

std::optional<ExportEnd> poll_export_events(const ExportEventHooks& hooks, std::int64_t now_us, bool& details,
                                            std::optional<std::int64_t>& armed_at) {
  std::optional<ExportEnd> end;
  if (armed_at && now_us - *armed_at > kCancelConfirmUs) armed_at.reset();
  bool asked = false;  // one question per round, whatever the number of close events
  SDL_Event event;
  while (SDL_PollEvent(&event)) {
    if (event.type == SDL_EVENT_QUIT || event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) {
      if (asked) continue;
      asked = true;
      if (hooks.confirm_quit && hooks.confirm_quit()) end = ExportEnd::Quit;
      // The twin event SDL queued with this one (or a second click during the box) is already answered.
      SDL_FlushEvent(SDL_EVENT_QUIT);
      SDL_FlushEvent(SDL_EVENT_WINDOW_CLOSE_REQUESTED);
    } else if (auto drop = dropped(event)) {
      if (hooks.keep_drop) hooks.keep_drop(std::move(*drop));
    } else if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat) {
      if (event.key.key == SDLK_ESCAPE || event.key.key == SDLK_Q) {
        if (!armed_at) {
          armed_at = now_us;
        } else if (!end) {
          end = ExportEnd::Cancelled;
        }
      } else if (event.key.key == SDLK_TAB) {
        details = !details;
      } else if (event.key.key == SDLK_F) {
        if (hooks.toggle_fullscreen) hooks.toggle_fullscreen();
      }
    }
  }
  return end;
}

}  // namespace kirari::app::play
