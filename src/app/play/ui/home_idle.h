// The home screen's pace. Without a video, nothing moves on screen as long as nobody touches it: redrawing
// and presenting 60 times per second would keep the GPU and the compositor awake for a still image. After
// kHomeIdleAfterUs without an event, the home screen waits kHomeIdleMs between two frames; an event (mouse,
// keyboard, dropped file) wakes the wait at once and restores the full pace. 10 frames per second at rest:
// what moves without an event (engine download, bench, update check) stays followed. Pure.
#pragma once

#include <cstdint>

namespace kirari::app::play {

inline constexpr std::int32_t kHomeFrameMs = 16;
inline constexpr std::int32_t kHomeIdleMs = 100;
inline constexpr std::int64_t kHomeIdleAfterUs = 2'000'000;

// The wait before the next frame. busy: something moves without an event and is being watched (a displayed
// message, an open file dialog, a session scripted by --keys or --snapshot, whose instants count).
constexpr std::int32_t home_wait_ms(std::int64_t now_us, std::int64_t last_event_us, bool busy) {
  return !busy && now_us - last_event_us >= kHomeIdleAfterUs ? kHomeIdleMs : kHomeFrameMs;
}

}  // namespace kirari::app::play
