// The display loop's wait; the contract is in loop_wait.h.
#include "app/play/session/loop_wait.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>

#include <SDL3/SDL_events.h>

#ifdef __linux__
#include <cerrno>
#include <ctime>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/prctl.h>
#include <sys/timerfd.h>
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <cerrno>
#include <ctime>
#include <fcntl.h>
#include <sys/event.h>
#include <unistd.h>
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

// --- Wake-up of the precise part ---

// LoopWake::push also wakes the precise part of the wait, which SDL's event does not reach: a frame written
// during the last 1.5 ms (2.5 ms under Windows, the whole of it under macOS) of a 4 ms wait would otherwise
// wait for its end, a third to half a period at 165 Hz. Latched: a push between the check of SDL's queue and
// the precise wait is not lost. One waiter, the display loop's thread.
class PreciseWake {
 public:
  static PreciseWake& get() {
    static PreciseWake wake;
    return wake;
  }
  PreciseWake(const PreciseWake&) = delete;
  PreciseWake& operator=(const PreciseWake&) = delete;

  void signal() {
    woken_.store(true, std::memory_order_release);
#ifdef _WIN32
    if (event_ != nullptr) SetEvent(event_);
#elif defined(__linux__)
    if (event_ >= 0) {
      const std::uint64_t one = 1;
      (void)!write(event_, &one, sizeof(one));
    }
#elif defined(__APPLE__)
    struct kevent wake{};
    EV_SET(&wake, kWakeId, EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
    (void)kevent(queue_, &wake, 1, nullptr, 0, nullptr);
#endif
  }

  // Forgets the wake-ups taken by the coarse part's SDL event, at the start of a wait.
  void clear() {
    woken_.store(false, std::memory_order_release);
#ifdef _WIN32
    if (event_ != nullptr) ResetEvent(event_);
#elif defined(__linux__)
    std::uint64_t count = 0;
    if (event_ >= 0) (void)!read(event_, &count, sizeof(count));
#elif defined(__APPLE__)
    struct kevent past[2] = {};
    const timespec none{};
    (void)kevent(queue_, nullptr, 0, static_cast<struct kevent*>(past), 2, &none);
#endif
  }

  // The precise absolute wait until until_us (host clock), cut short by signal().
  void sleep_until(std::int64_t until_us);

 private:
  PreciseWake();
  ~PreciseWake();

  std::atomic<bool> woken_{false};
#ifdef _WIN32
  HANDLE event_ = nullptr;
  HANDLE timer_ = nullptr;
#elif defined(__linux__)
  int event_ = -1;
  int timer_ = -1;
#elif defined(__APPLE__)
  static constexpr uintptr_t kWakeId = 1;
  static constexpr uintptr_t kTimerId = 2;
  int queue_ = -1;
#endif
};

#ifdef _WIN32

PreciseWake::PreciseWake()
    : event_(CreateEventW(nullptr, TRUE, FALSE, nullptr)),
      timer_(CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                    TIMER_ALL_ACCESS)) {}

PreciseWake::~PreciseWake() {
  if (event_ != nullptr) CloseHandle(event_);
  if (timer_ != nullptr) CloseHandle(timer_);
}

// sleep_until ends in a millisecond Sleep, even with timeBeginPeriod(1): the wakeup would slip by 1 to 2 ms,
// a third of a period at 165 Hz. Hence a high-resolution timer (Windows 10 1803 and later) up to kSpinUs from
// the deadline, waited with the wake-up event, then a busy wait that watches the wake-up too.
void PreciseWake::sleep_until(std::int64_t until_us) {
  constexpr std::int64_t kSpinUs = 200;
  const std::int64_t room_us = until_us - host_now_us() - kSpinUs;
  if (room_us > 0) {
    LARGE_INTEGER due{};
    due.QuadPart = -room_us * 10;  // relative, in 100 ns
    const bool armed =
        timer_ != nullptr && SetWaitableTimerEx(timer_, &due, 0, nullptr, nullptr, nullptr, 0) != 0;
    if (armed && event_ != nullptr) {
      const HANDLE both[2] = {timer_, event_};
      if (WaitForMultipleObjects(2, both, FALSE, INFINITE) == WAIT_OBJECT_0 + 1) {
        CancelWaitableTimer(timer_);
        return;
      }
    } else if (armed) {
      (void)WaitForSingleObject(timer_, INFINITE);
    } else if (room_us > 2000) {
      // Timer missing (Windows too old) or refused: a millisecond wait until 2 ms from the deadline.
      const auto ms = static_cast<DWORD>((room_us - 2000) / 1000);
      if (event_ == nullptr)
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
      else if (WaitForSingleObject(event_, ms) == WAIT_OBJECT_0)
        return;
    }
  }
  while (host_now_us() < until_us && !woken_.load(std::memory_order_acquire)) YieldProcessor();
}

#elif defined(__linux__)

PreciseWake::PreciseWake()
    : event_(eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)), timer_(timerfd_create(CLOCK_MONOTONIC, TFD_CLOEXEC)) {}

PreciseWake::~PreciseWake() {
  if (event_ >= 0) close(event_);
  if (timer_ >= 0) close(timer_);
}

// host_now_us is steady_clock, CLOCK_MONOTONIC: the same clock, an absolute deadline, within the timer slack
// (1 ns). A timerfd armed at that deadline is polled with the wake-up's eventfd; without them,
// clock_nanosleep with TIMER_ABSTIME, deaf to the wake-up. Not sleep_until, which libstdc++ turns into a
// relative sleep (until − now) that a preemption between the two shifts.
void PreciseWake::sleep_until(std::int64_t until_us) {
  const timespec at{.tv_sec = static_cast<time_t>(until_us / 1'000'000),
                    .tv_nsec = static_cast<long>((until_us % 1'000'000) * 1'000)};
  const itimerspec deadline{.it_interval = {}, .it_value = at};
  if (event_ >= 0 && timer_ >= 0 && timerfd_settime(timer_, TFD_TIMER_ABSTIME, &deadline, nullptr) == 0) {
    pollfd fds[2] = {{.fd = timer_, .events = POLLIN, .revents = 0},
                     {.fd = event_, .events = POLLIN, .revents = 0}};
    while (poll(fds, 2, -1) < 0 && errno == EINTR) {
    }
    std::uint64_t count = 0;
    if ((fds[0].revents & POLLIN) != 0) (void)!read(timer_, &count, sizeof(count));
    return;
  }
  while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &at, nullptr) == EINTR) {
  }
}

#elif defined(__APPLE__)

PreciseWake::PreciseWake() : queue_(kqueue()) {
  (void)fcntl(queue_, F_SETFD, FD_CLOEXEC);
  struct kevent wake{};
  EV_SET(&wake, kWakeId, EVFILT_USER, EV_ADD | EV_CLEAR, 0, 0, nullptr);
  (void)kevent(queue_, &wake, 1, nullptr, 0, nullptr);
}

PreciseWake::~PreciseWake() {
  if (queue_ >= 0) close(queue_);
}

// A plain sleep is deaf to the wake-up, and macOS groups the timers of the machine by delaying them
// (coalescing), unless they are critical. The deadline is checked again on host_now_us: a timer left by the
// wait before may fire in this one.
void PreciseWake::sleep_until(std::int64_t until_us) {
  while (!woken_.load(std::memory_order_acquire)) {
    const std::int64_t left_us = until_us - host_now_us();
    if (left_us <= 0) return;
    struct kevent due{};
    EV_SET(&due, kTimerId, EVFILT_TIMER, EV_ADD | EV_ONESHOT, NOTE_USECONDS | NOTE_CRITICAL, left_us,
           nullptr);
    struct kevent got{};
    if (kevent(queue_, &due, 1, &got, 1, nullptr) < 0 && errno != EINTR) {
      std::this_thread::sleep_for(std::chrono::microseconds(left_us));
      return;
    }
  }
}

#else

PreciseWake::PreciseWake() = default;
PreciseWake::~PreciseWake() = default;

void PreciseWake::sleep_until(std::int64_t until_us) {
  std::this_thread::sleep_until(std::chrono::steady_clock::time_point(std::chrono::microseconds(until_us)));
}

#endif

}  // namespace

void LoopWake::push(void* context) {
  auto* self = static_cast<LoopWake*>(context);
  if (self->event == 0 || self->pending.exchange(true, std::memory_order_acq_rel)) return;
  SDL_Event wake{};
  wake.type = self->event;
  (void)SDL_PushEvent(&wake);
  PreciseWake::get().signal();
}

std::uint32_t loop_wake_event() {
  static const std::uint32_t registered = SDL_RegisterEvents(1);
  return registered;
}

void wait_loop(std::int64_t wait_us) {
  tighten_timer_slack();
  const std::int64_t now = host_now_us();
#ifdef _WIN32
  constexpr std::int64_t kMarginUs = core::kWaitMarginWideUs;
#elif defined(__APPLE__)
  constexpr std::int64_t kMarginUs = core::kWaitMarginMacUs;
#else
  constexpr std::int64_t kMarginUs = core::kWaitMarginUs;
#endif
  const core::WaitPlan plan = core::wait_plan(now, now + std::max<std::int64_t>(wait_us, 0), kMarginUs);
  PreciseWake& wake = PreciseWake::get();
  wake.clear();  // a wake-up whose SDL event is still queued returns below
  if (plan.coarse_ms > 0 && SDL_WaitEventTimeout(nullptr, static_cast<Sint32>(plan.coarse_ms))) return;
  if (SDL_HasEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST)) return;
  wake.sleep_until(plan.precise_until_us);
}

}  // namespace kirari::app::play
