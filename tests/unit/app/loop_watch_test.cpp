// The watch on the window's thread: a loop that stops turning is told once, then its end.
#include "app/play/player/loop_watch.h"

#include <atomic>
#include <chrono>
#include <memory>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "../../support/eventually.h"
#include "app/play/player/pumped_task.h"
#include "app/play/session/present_watch.h"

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

// The waits come before the watch, whose limit is short: a busy machine must not count the time between them.
TEST_CASE("Loop watch: a box that waits for the user is not a freeze", "[app][loop_watch]") {
  Told told;
  auto box = std::make_unique<LoopPause>();
  const LoopWatch watch(told.events(), 40ms, 10ms);
  std::this_thread::sleep_for(400ms);
  CHECK(told.frozen == 0);
  // A loop that does not turn after the answer is one.
  box.reset();
  CHECK(eventually([&] { return told.frozen == 1; }));
}

// A compositor that does not say the window hidden holds the call for as long as it stays so (stall_limit).
TEST_CASE("Loop watch: a swapchain call left without its guard is not a freeze", "[app][loop_watch]") {
  Told told;
  const PresentWatch::Scope call(nullptr, "presentation");
  const LoopWatch watch(told.events(), 40ms, 10ms);
  std::this_thread::sleep_for(400ms);
  CHECK(told.frozen == 0);
}

}  // namespace
}  // namespace kirari::app::play
