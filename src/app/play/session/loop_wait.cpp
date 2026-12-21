// The display loop's wait; the contract is in loop_wait.h.
#include "app/play/session/loop_wait.h"

#include <algorithm>
#include <chrono>
#include <thread>

#include <SDL3/SDL_events.h>

#ifdef __linux__
#include <cerrno>
#include <ctime>
#include <sys/prctl.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif
#endif

#include "core/clock.h"
#include "core/wait_plan.h"

namespace kirari::app::play {
namespace {

// Once, on the thread that waits (main): its timers do not slip by the default 50 µs.
void tighten_timer_slack() {
#ifdef __linux__
  thread_local const bool done = [] {
    (void)prctl(PR_SET_TIMERSLACK, 1UL, 0UL, 0UL, 0UL);
    return true;
  }();
  (void)done;
#endif
}

// The precise absolute wait until until_us (host clock). Under Linux, clock_nanosleep with TIMER_ABSTIME,
// within the slack (1 ns). Under Windows, sleep_until ends in a millisecond Sleep, even with
// timeBeginPeriod(1): the wakeup would slip by 1 to 2 ms, a third of a period at 165 Hz. Hence a
// high-resolution timer (Windows 10 1803 and later) up to kSpinUs from the deadline, then a busy wait.
void sleep_until_precise(std::int64_t until_us) {
#ifdef _WIN32
  constexpr std::int64_t kSpinUs = 200;
  // Closed at the end of the thread.
  struct Timer {
    HANDLE handle =
        CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    Timer() = default;
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;
    ~Timer() {
      if (handle != nullptr) CloseHandle(handle);
    }
  };
  thread_local const Timer owned;
  const HANDLE timer = owned.handle;
  const std::int64_t room_us = until_us - host_now_us() - kSpinUs;
  LARGE_INTEGER due{};
  due.QuadPart = -room_us * 10;  // relative, in 100 ns
  const bool waited = room_us > 0 && timer != nullptr &&
                      SetWaitableTimerEx(timer, &due, 0, nullptr, nullptr, nullptr, 0) != 0 &&
                      WaitForSingleObject(timer, INFINITE) == WAIT_OBJECT_0;
  // Timer missing (Windows too old) or refused: Sleep until 2 ms from the deadline, no busy wait.
  if (!waited && room_us > 2000) std::this_thread::sleep_for(std::chrono::microseconds(room_us - 2000));
  while (host_now_us() < until_us) YieldProcessor();
#elif defined(__linux__)
  // host_now_us is steady_clock, CLOCK_MONOTONIC: the same clock, an absolute deadline. Called directly,
  // since libstdc++ turns sleep_until into a relative sleep (until − now), which a preemption between the
  // two shifts.
  const timespec at{.tv_sec = static_cast<time_t>(until_us / 1'000'000),
                    .tv_nsec = static_cast<long>((until_us % 1'000'000) * 1'000)};
  while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &at, nullptr) == EINTR) {
  }
#else
  std::this_thread::sleep_until(std::chrono::steady_clock::time_point(std::chrono::microseconds(until_us)));
#endif
}

}  // namespace

void LoopWake::push(void* context) {
  auto* self = static_cast<LoopWake*>(context);
  if (self->event == 0 || self->pending.exchange(true, std::memory_order_acq_rel)) return;
  SDL_Event wake{};
  wake.type = self->event;
  (void)SDL_PushEvent(&wake);
}

std::uint32_t loop_wake_event() {
  static const std::uint32_t registered = SDL_RegisterEvents(1);
  return registered;
}

void wait_loop(std::int64_t wait_us) {
  tighten_timer_slack();
  const std::int64_t now = host_now_us();
#ifdef _WIN32
  constexpr std::int64_t kMarginUs = core::kWaitMarginWindowsUs;
#else
  constexpr std::int64_t kMarginUs = core::kWaitMarginUs;
#endif
  const core::WaitPlan plan = core::wait_plan(now, now + std::max<std::int64_t>(wait_us, 0), kMarginUs);
  if (plan.coarse_ms > 0 && SDL_WaitEventTimeout(nullptr, static_cast<Sint32>(plan.coarse_ms))) return;
  if (SDL_HasEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST)) return;
  sleep_until_precise(plan.precise_until_us);
}

}  // namespace kirari::app::play
