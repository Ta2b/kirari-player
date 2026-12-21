// The display loop's wait until the next frame: an SDL event wait until 1.5 ms before the deadline (a
// received frame, a key, wake it), then an absolute wait on the monotonic clock that LoopWake::push still
// cuts short: a timerfd at the deadline polled with an eventfd under Linux, the thread's timer slack brought
// down to 1 ns (a few tens of µs); under Windows, a high-resolution timer
// (CREATE_WAITABLE_TIMER_HIGH_RESOLUTION) waited with an event, otherwise a millisecond wait. Other SDL
// events (keys) are seen at the deadline.
#pragma once

#include <atomic>
#include <cstdint>

namespace kirari::app::play {

// Waking the display loop by a message from the other threads: an SDL event of its own, pushed once per wait
// (pending), which makes SDL_WaitEventTimeout return.
struct LoopWake {
  std::atomic<bool> pending{false};
  std::uint32_t event = 0;  // 0: SDL has no more events to give, the wait runs to its end
  static void push(void* context);
};

// The wakeup SDL event, registered once.
std::uint32_t loop_wake_event();

// Waits at most wait_us, returns earlier on an SDL event during the coarse part, or on LoopWake::push at any
// point.
void wait_loop(std::int64_t wait_us);

}  // namespace kirari::app::play
