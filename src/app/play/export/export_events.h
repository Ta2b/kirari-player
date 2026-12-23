// The window's events during an export: Escape or q twice within kCancelConfirmUs cancel, Tab shows the
// details, f toggles full screen, closing the window asks whether to stop. SDL3 sends both
// SDL_EVENT_WINDOW_CLOSE_REQUESTED and SDL_EVENT_QUIT for a single click on the last window's close button:
// they make a single question. A dropped file goes to the caller: consumed here, it would be lost.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>

#include "app/play/export/export_run.h"
#include "app/play/session/input.h"

namespace kirari::app::play {

inline constexpr std::int64_t kCancelConfirmUs = 5'000'000;

struct ExportEventHooks {
  std::function<bool()> confirm_quit;  // true: stop the export and quit
  std::function<void()> toggle_fullscreen;
  std::function<void(Dropped)> keep_drop;  // a file dropped on the window, or forwarded by another launch
};

// armed_at: instant of the first cancellation request, awaiting its confirmation; details: Tab's toggle.
std::optional<ExportEnd> poll_export_events(const ExportEventHooks& hooks, std::int64_t now_us, bool& details,
                                            std::optional<std::int64_t>& armed_at);

}  // namespace kirari::app::play
