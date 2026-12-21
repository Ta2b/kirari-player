// The reading that only runs as long as it is read (sample_demand.h).
#include "app/play/player/sample_demand.h"

#include <atomic>
#include <chrono>
#include <stop_token>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "../../support/eventually.h"

namespace kirari::app::play {
namespace {

using std::chrono::milliseconds;

using test::eventually;

}  // namespace

TEST_CASE("On-demand sampling: it runs while it is read, sleeps afterwards, restarts on reading (A24-22)",
          "[app][stats]") {
  SampleDemand demand;
  std::atomic<int> rounds = 0;
  std::atomic<bool> reading = true;
  std::jthread sampler([&](const std::stop_token& stop) {
    while (!stop.stop_requested()) {
      ++rounds;
      if (!demand.wait(stop, milliseconds(2), milliseconds(60))) break;
    }
  });
  // The OSD shown: it reads constantly, the rounds follow one another.
  std::jthread reader([&](const std::stop_token& stop) {
    while (!stop.stop_requested()) {
      if (reading) demand.asked();
      std::this_thread::sleep_for(milliseconds(5));
    }
  });
  REQUIRE(eventually([&] { return rounds >= 5; }));

  // The OSD hidden: no more reading, the reading falls asleep (at most one round still under way).
  // Waits until no round has started for 100 ms (a loaded runner may take longer than a fixed 200 ms to let
  // the round under way end), then checks that it stays asleep.
  reading = false;
  int asleep = rounds;
  REQUIRE(eventually([&] {
    const int seen = rounds;
    std::this_thread::sleep_for(milliseconds(100));
    asleep = rounds;
    return asleep == seen;
  }));
  std::this_thread::sleep_for(milliseconds(300));
  CHECK(rounds <= asleep + 1);

  // It reappears: the first read wakes the reading.
  const int before = rounds;
  demand.asked();
  CHECK(eventually([&] { return rounds > before; }));
}

TEST_CASE("On-demand sampling: stopping wakes a sleeping sampler", "[app][stats]") {
  SampleDemand demand;
  std::atomic<bool> left = false;
  std::jthread sampler([&](const std::stop_token& stop) {
    while (demand.wait(stop, milliseconds(1), milliseconds(10))) {
    }
    left = true;
  });
  std::this_thread::sleep_for(milliseconds(50));  // never read: it sleeps
  CHECK_FALSE(left);
  sampler.request_stop();
  CHECK(eventually([&] { return left.load(); }));
}

}  // namespace kirari::app::play
