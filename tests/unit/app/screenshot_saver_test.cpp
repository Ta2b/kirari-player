// The screenshots written in the background (screenshot_saver.h): those pending at the end are written, and a
// folder that no longer answers does not hold the player.
#include "app/play/export/screenshot_saver.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <future>
#include <memory>
#include <optional>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "app/play/player/pumped_task.h"

namespace kirari::app::play {

using namespace std::chrono_literals;

TEST_CASE("Screenshots: the pending ones are written before closing", "[app][screenshot]") {
  const auto written = std::make_shared<std::atomic<int>>(0);
  {
    ScreenshotSaver saver([written](const std::filesystem::path&, const ScreenCapture&) {
      std::this_thread::sleep_for(50ms);
      written->fetch_add(1);
      return std::expected<void, Refusal>{};
    });
    CHECK(saver.save({}, "one.png"));
    CHECK(saver.save({}, "two.png"));
    CHECK(saver.reserved("two.png"));
    CHECK_FALSE(saver.save({}, "three.png"));  // kPending
  }
  CHECK(written->load() == 2);
}

TEST_CASE("Screenshots: a folder that no longer answers does not hold the player", "[app][screenshot]") {
  std::promise<void> answer;  // of the share
  const auto answered = std::make_shared<std::shared_future<void>>(answer.get_future().share());
  std::optional<ScreenshotSaver> saver;
  saver.emplace(
      [answered](const std::filesystem::path&, const ScreenCapture&) {
        answered->wait_for(20s);
        return std::expected<void, Refusal>{};
      },
      50ms);
  REQUIRE(saver->save({}, "silent.png"));
  const auto begun = std::chrono::steady_clock::now();
  saver.reset();
  CHECK(std::chrono::steady_clock::now() - begun < 5s);
  answer.set_value();
  CHECK(settle_abandoned_threads(10s));  // the share answers again: the thread left behind ends
}

}  // namespace kirari::app::play
