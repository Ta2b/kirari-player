// Windows ends the session: the player is asked to quit, and the system waits for it, for a bounded time.
#include "app/play/player/session_end.h"

#include <atomic>
#include <chrono>
#include <future>
#include <thread>

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

using namespace std::chrono_literals;

std::atomic<int> quits{0};

void count_quit() {
  ++quits;
}

}  // namespace

TEST_CASE("Session end: the player is asked to quit, the system waits until it is gone", "[session-end]") {
  quits = 0;
  EndGate gate(&count_quit);
  auto ended = std::async(std::launch::async, [&] { return gate.ask(5000ms); });
  while (quits.load() == 0) std::this_thread::sleep_for(1ms);
  gate.leave_queue();
  CHECK(ended.wait_for(20ms) == std::future_status::timeout);  // leaving, not gone
  gate.finished();
  CHECK(ended.get());
  CHECK(quits.load() == 1);
}

TEST_CASE("Session end: a player that does not close does not hold the shutdown", "[session-end]") {
  quits = 0;
  EndGate gate(&count_quit);
  CHECK_FALSE(gate.ask(30ms));
  CHECK(quits.load() == 1);
}

TEST_CASE("Session end: a player already leaving is awaited, not asked again", "[session-end]") {
  quits = 0;
  EndGate gate(&count_quit);
  gate.leave_queue();
  CHECK_FALSE(gate.ask(10ms));
  gate.finished();
  CHECK(gate.ask(5000ms));
  CHECK(quits.load() == 0);
}

}  // namespace kirari::app::play
