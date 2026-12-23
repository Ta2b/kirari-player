// The closing guard (app/play/player/close_watch.h).
#include "app/play/player/close_watch.h"

#include <atomic>
#include <chrono>
#include <optional>
#include <thread>

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {

using namespace std::chrono_literals;

TEST_CASE("Close guard: a wait that ends in time triggers nothing (A10-04)", "[app][close]") {
  std::atomic<int> stuck{0};
  const auto since = std::chrono::steady_clock::now();
  {
    const CloseWatch watch(30s, [&] { ++stuck; });
    std::this_thread::sleep_for(5ms);  // GPU teardown, fast
  }
  CHECK(stuck == 0);
  CHECK(std::chrono::steady_clock::now() - since < 5s);  // the guard does not hold back the closing
}

// The guard of a loop left without trouble lives some microseconds: the stop then comes while its thread
// starts to wait, up to once in 130 closings around these times.
TEST_CASE("Close guard: a stop that comes as the thread starts to wait is not a delay passed (P74-01)",
          "[app][close]") {
  std::atomic<int> stuck{0};
  for (int k = 0; k < 5'000; ++k) {
    const CloseWatch watch(60s, [&] { ++stuck; });
    const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(5 + k % 16);
    while (std::chrono::steady_clock::now() < until) {
    }
  }
  CHECK(stuck == 0);
}

TEST_CASE("Close guard: a GPU that does not answer triggers the exit, only once (A10-04)", "[app][close]") {
  std::atomic<int> stuck{0};
  {
    const CloseWatch watch(20ms, [&] { ++stuck; });
    // The GPU blocked: before, this wait had no end and nothing happened.
    for (int k = 0; k < 400 && stuck == 0; ++k) std::this_thread::sleep_for(5ms);
    CHECK(stuck == 1);
    std::this_thread::sleep_for(60ms);
  }
  CHECK(stuck == 1);
}

TEST_CASE("Close guard: armed only as the scope is left, over what it was declared after", "[app][close]") {
  std::atomic<int> stuck{0};
  struct Held {  // joins a thread that a system call holds
    std::atomic<int>& stuck;
    ~Held() {
      for (int k = 0; k < 400 && stuck == 0; ++k) std::this_thread::sleep_for(5ms);
    }
  };
  {
    std::optional<CloseWatch> guard;
    const Held held{stuck};
    const CloseWatchOnExit arm(guard, 20ms, [&] { ++stuck; });
    std::this_thread::sleep_for(60ms);
    CHECK(stuck == 0);  // as long as the scope lives, nothing is watched
  }
  CHECK(stuck == 1);
}

}  // namespace kirari::app::play
