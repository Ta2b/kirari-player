// The system ends the player (session, terminal): it is asked to quit, and Windows waits for it, for a
// bounded time.
#include "app/play/player/session_end.h"

#include <atomic>
#include <chrono>
#include <future>
#include <thread>
#include <tuple>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_init.h>
#include <catch2/catch_test_macros.hpp>

#ifndef _WIN32
#include <csignal>
#endif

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

#ifndef _WIN32
TEST_CASE("Session end: a terminal that closes asks the player to quit", "[session-end]") {
  // Catch2 takes SIGTERM; SDL only takes it over from the system, as in the player.
  const auto catch_handler = std::signal(SIGTERM, SIG_DFL);
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
  {
    SessionEnd session_end;
    session_end.listen();
    REQUIRE(std::raise(SIGHUP) == 0);
    SDL_PumpEvents();
    CHECK(SDL_HasEvent(SDL_EVENT_QUIT));
  }
  // Left as it was found: a player launched with nohup keeps outliving its terminal.
  struct sigaction ignored{};
  ignored.sa_handler = SIG_IGN;
  struct sigaction before{};
  REQUIRE(sigaction(SIGHUP, &ignored, &before) == 0);
  CHECK(before.sa_handler == SIG_DFL);
  {
    SessionEnd session_end;
    session_end.listen();
    struct sigaction now{};
    REQUIRE(sigaction(SIGHUP, nullptr, &now) == 0);
    CHECK(now.sa_handler == SIG_IGN);
  }
  sigaction(SIGHUP, &before, nullptr);
  SDL_Quit();
  std::ignore = std::signal(SIGTERM, catch_handler);
}
#endif

}  // namespace kirari::app::play
