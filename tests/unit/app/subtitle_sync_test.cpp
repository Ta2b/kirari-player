// The alignment of subtitles in the background (subtitle_sync.h): its result once, and a read that a silent
// disk holds never holds the window.
#include "app/play/session/subtitle_sync.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <future>
#include <memory>
#include <optional>
#include <stop_token>
#include <thread>

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

using namespace std::chrono_literals;

template <class Seen>
bool within(std::chrono::milliseconds limit, Seen seen) {
  const auto end = std::chrono::steady_clock::now() + limit;
  while (std::chrono::steady_clock::now() < end) {
    if (seen()) return true;
    std::this_thread::sleep_for(2ms);
  }
  return seen();
}

}  // namespace

TEST_CASE("Subtitle sync: the result is given once", "[app][subtitle_sync]") {
  SubtitleSyncJob job([](const std::filesystem::path&, const std::filesystem::path&, const std::stop_token&) {
    return audio::OffsetFound{.offset_us = 1'500'000};
  });
  CHECK_FALSE(job.running());
  job.start("a.mkv", "a.srt");
  REQUIRE(within(10s, [&] { return !job.running(); }));
  const auto done = job.finished();
  REQUIRE(done);
  REQUIRE(*done);
  CHECK((*done)->offset_us == 1'500'000);
  CHECK_FALSE(job.finished());
}

TEST_CASE("Subtitle sync: a read stuck on a silent disk does not hold its cancellation",
          "[app][subtitle_sync]") {
  // A read blocked in the kernel sees no stop request.
  std::promise<void> alarm;
  const auto awake = std::make_shared<std::shared_future<void>>(alarm.get_future().share());
  const auto started = std::make_shared<std::atomic<int>>(0);
  SubtitleSyncJob job(
      [awake, started](const std::filesystem::path&, const std::filesystem::path&, const std::stop_token&) {
        if (started->fetch_add(1) == 0) awake->wait();
        return audio::OffsetFound{.offset_us = 500'000};
      });
  job.start("silent.mkv", "a.srt");
  REQUIRE(within(10s, [&] { return started->load() == 1; }));
  std::jthread rescue([&](const std::stop_token& stop) {  // without the bound, the test would never end
    if (!within(5s, [&] { return stop.stop_requested(); })) alarm.set_value();
  });
  const auto begun = std::chrono::steady_clock::now();
  job.cancel();
  CHECK(std::chrono::steady_clock::now() - begun < 3s);
  CHECK_FALSE(job.running());
  // The next one has its own state: what the stuck read ends up giving does not reach it.
  job.start("b.mkv", "b.srt");
  CHECK(within(10s, [&] { return !job.running(); }));
  CHECK(job.finished());
  rescue.request_stop();
  rescue.join();
  if (awake->wait_for(0s) != std::future_status::ready) alarm.set_value();
  std::this_thread::sleep_for(100ms);
  CHECK_FALSE(job.finished());
}

}  // namespace kirari::app::play
