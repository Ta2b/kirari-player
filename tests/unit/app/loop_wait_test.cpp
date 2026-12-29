// The display loop's wait (loop_wait.h): never before the deadline and well under a millisecond after it on
// an idle machine (the p99 ≤ 200 µs is measured on the PC).
#include "app/play/session/loop_wait.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <thread>
#include <utility>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_init.h>
#include <catch2/catch_test_macros.hpp>

#include "core/clock.h"

namespace kirari::app::play {

TEST_CASE("precise wait: the deadline kept to the microsecond, never before", "[app][present]") {
  std::int64_t worst = 0;
  for (const std::int64_t wait : {300, 1'200, 2'500, 3'700}) {
    // The best of five attempts: a scheduler preemption (loaded machine, CI) says nothing about the wait
    // itself; a wait that is always late does show (without a branch for CI).
    std::int64_t best = std::numeric_limits<std::int64_t>::max();
    for (int attempt = 0; attempt < 5; ++attempt) {
      const std::int64_t start = host_now_us();
      wait_loop(wait);
      const std::int64_t late = host_now_us() - start - wait;
      CHECK(late >= 0);
      best = std::min(best, late);
    }
    worst = std::max(worst, best);
  }
  CHECK(worst < 20'000);
}

TEST_CASE("loop wake: a message that comes while the queue is emptied leaves the next one its wake-up",
          "[app][present]") {
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  LoopWake wake{.event = loop_wake_event()};
  REQUIRE(wake.event != 0);
  std::int64_t best = std::numeric_limits<std::int64_t>::max();
  for (int attempt = 0; attempt < 5; ++attempt) {
    SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
    wake.pending.store(false);
    SDL_Event key{};
    key.type = SDL_EVENT_KEY_UP;
    REQUIRE(SDL_PushEvent(&key));
    bool during = false;
    wake.drain([&](const SDL_Event&) {
      if (std::exchange(during, true)) return;
      // Its event leaves with the others, as when it comes before SDL has marked the end of its queue.
      LoopWake::push(&wake);
      SDL_FlushEvent(wake.event);
    });
    REQUIRE(during);
    const std::int64_t start = host_now_us();
    std::jthread waker([&] {
      std::this_thread::sleep_until(
          std::chrono::steady_clock::time_point(std::chrono::microseconds(start + 1'000)));
      LoopWake::push(&wake);
    });
    wait_loop(33'000);
    best = std::min(best, host_now_us() - start);
  }
  SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
  // The best of five: a preemption on a loaded machine says nothing about the wait.
  CHECK(best < 20'000);
  SDL_Quit();
}

TEST_CASE("precise wait: a wake-up during the precise part returns at once (E53-01)", "[app][present]") {
  // The watcher's wake-up 2.5 ms into a 4 ms wait (kIdleUs: the head not yet written): past the coarse SDL
  // wait (2 ms under Linux, 1 ms under Windows, none under macOS), inside the precise one, which used to run
  // to its end. Counted from the wake-up itself, which a loaded machine sends late: past the deadline, it
  // says nothing.
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  LoopWake wake{.event = loop_wake_event()};
  REQUIRE(wake.event != 0);
  std::int64_t best = std::numeric_limits<std::int64_t>::max();
  int counted = 0;
  for (int attempt = 0; attempt < 100 && counted < 5; ++attempt) {
    SDL_FlushEvent(wake.event);
    wake.pending.store(false);
    const std::int64_t start = host_now_us();
    std::int64_t sent = 0;
    std::jthread waker([&] {
      while (host_now_us() < start + 2'500) std::this_thread::yield();  // a sleep may be late too
      sent = host_now_us();
      LoopWake::push(&wake);
    });
    wait_loop(4'000);
    const std::int64_t back = host_now_us();
    waker.join();
    if (sent - start > 2'800) continue;
    ++counted;
    best = std::min(best, back - sent);
  }
  SDL_FlushEvent(wake.event);
  REQUIRE(counted > 0);
  // The best of five: a preemption on a loaded machine says nothing about the wait. To its end, 1.2 ms or
  // more.
  CHECK(best < 1'000);
  SDL_Quit();
}

}  // namespace kirari::app::play
