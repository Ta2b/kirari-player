// The watch on the window's thread: a loop that stops turning is told once, then its end.
#include "app/play/player/loop_watch.h"

#include <atomic>
#include <chrono>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "../../support/eventually.h"
#include "app/play/player/pumped_task.h"

namespace kirari::app::play {
namespace {

using namespace std::chrono_literals;
using kirari::test::eventually;

struct Told {
  std::atomic<int> frozen{0};
  std::atomic<int> over{0};
  LoopWatch::Events events() {
    return {.frozen = [this](std::chrono::milliseconds) { ++frozen; },
            .over = [this](std::chrono::milliseconds) { ++over; }};
  }
};

TEST_CASE("Loop watch: a loop that no longer turns is told once, then its return", "[app][loop_watch]") {
  Told told;
  const LoopWatch watch(told.events(), 40ms, 10ms);
  REQUIRE(eventually([&] { return told.frozen == 1; }));
  std::this_thread::sleep_for(100ms);
  CHECK(told.frozen == 1);
  CHECK(told.over == 0);
  loop_turned();
  REQUIRE(eventually([&] { return told.over == 1; }));
  // The next freeze is another one.
  CHECK(eventually([&] { return told.frozen == 2; }));
}

TEST_CASE("Loop watch: a wait that pumps the window is not a freeze", "[app][loop_watch]") {
  Told told;
  const LoopWatch watch(told.events(), 2s, 10ms);
  for (const auto until = std::chrono::steady_clock::now() + 3s; std::chrono::steady_clock::now() < until;
       std::this_thread::sleep_for(20ms))
    pump_window_events();
  CHECK(told.frozen == 0);
}

}  // namespace
}  // namespace kirari::app::play
