// The announced sleep goes to the main thread, which pauses before it arrives.
#include "app/play/player/sleep_notice.h"

#include <atomic>
#include <chrono>
#include <future>
#include <thread>

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

using namespace std::chrono_literals;

void count(void* context) {
  ++*static_cast<std::atomic<int>*>(context);
}

}  // namespace

TEST_CASE("B31-01 : la veille annoncée réveille la boucle et attend sa pause", "[sleep]") {
  std::atomic<int> wakes{0};
  SleepGate gate(&count, &wakes);
  CHECK_FALSE(gate.take());
  // The system thread announces the sleep and waits.
  auto announced = std::async(std::launch::async, [&] { return gate.announce(2000ms); });
  while (wakes.load() == 0) std::this_thread::sleep_for(1ms);
  // The loop, woken, takes the announcement once, pauses, then returns.
  CHECK(gate.take());
  CHECK_FALSE(gate.take());
  CHECK(announced.wait_for(20ms) == std::future_status::timeout);  // not before the pause
  gate.ready();
  CHECK(announced.get());
}

TEST_CASE("B31-01 : une boucle qui ne répond pas ne retient pas la veille", "[sleep]") {
  SleepGate gate(nullptr, nullptr);
  const auto start = std::chrono::steady_clock::now();
  CHECK_FALSE(gate.announce(30ms));
  CHECK(std::chrono::steady_clock::now() - start < 1s);
  CHECK_FALSE(gate.take());  // the expired announcement no longer applies on waking
}

TEST_CASE("C2-10 : une deuxième veille attend sa propre pause, pas celle de la première", "[sleep]") {
  std::atomic<int> wakes{0};
  SleepGate gate(&count, &wakes);
  auto first = std::async(std::launch::async, [&] { return gate.announce(2000ms); });
  while (wakes.load() == 0) std::this_thread::sleep_for(1ms);
  CHECK(gate.take());
  gate.ready();
  CHECK(first.get());
  // The first sleep's pause does not apply to the second: without a new pause, the announcement expires.
  CHECK_FALSE(gate.announce(30ms));
}

TEST_CASE("C29-06 : un réveil dit par le système se prend une fois et réveille la boucle", "[sleep]") {
  std::atomic<int> wakes{0};
  SleepGate gate(&count, &wakes);
  CHECK_FALSE(gate.take_resumed());
  gate.resumed();  // sleep cancelled: lid reopened, a program prevented it
  CHECK(wakes.load() == 1);
  CHECK(gate.take_resumed());
  CHECK_FALSE(gate.take_resumed());
}

}  // namespace kirari::app::play
