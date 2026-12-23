// The screenshots written in the background (screenshot_saver.h): those pending at the end are written, and a
// folder that no longer answers does not hold the player.
#include "app/play/export/screenshot_saver.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <memory>
#include <optional>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/export/screenshot_files.h"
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

// A folder on a sleeping disk takes seconds to answer: the name is looked for where the file is written, and
// two screenshots of the same instant (with and without subtitles) still get two.
TEST_CASE("Screenshots: a slow folder does not hold the caller", "[app][screenshot]") {
  const std::filesystem::path wanted = kirari::test::scratch_root() / "kirari-screenshot-slow" / "one.png";
  std::filesystem::remove_all(wanted.parent_path());
  std::vector<std::expected<std::filesystem::path, Refusal>> done;
  {
    ScreenshotSaver saver(
        [](const std::filesystem::path& file, const ScreenCapture&) {
          std::filesystem::create_directories(file.parent_path());
          std::ofstream(file) << 'x';
          return std::expected<void, Refusal>{};
        },
        10s,
        [](const std::filesystem::path& path) {
          std::this_thread::sleep_for(500ms);
          return free_screenshot_path(path);
        });
    const auto begun = std::chrono::steady_clock::now();
    CHECK(saver.save({}, wanted));
    CHECK(saver.save({}, wanted));
    CHECK(std::chrono::steady_clock::now() - begun < 250ms);
    for (int i = 0; i < 1000 && done.size() < 2; ++i) {
      std::ranges::move(saver.finished(), std::back_inserter(done));
      std::this_thread::sleep_for(10ms);
    }
  }
  REQUIRE(done.size() == 2);
  REQUIRE(done[0]);
  REQUIRE(done[1]);
  CHECK(*done[0] == wanted);
  CHECK(done[1]->filename() == "one (2).png");
  std::filesystem::remove_all(wanted.parent_path());
}

TEST_CASE("Screenshots: without a free name, the refusal says so", "[app][screenshot]") {
  const auto written = std::make_shared<std::atomic<int>>(0);
  ScreenshotSaver saver(
      [written](const std::filesystem::path&, const ScreenCapture&) {
        written->fetch_add(1);
        return std::expected<void, Refusal>{};
      },
      10s, [](const std::filesystem::path&) { return std::filesystem::path(); });
  REQUIRE(saver.save({}, "one.png"));
  std::vector<std::expected<std::filesystem::path, Refusal>> done;
  for (int i = 0; i < 1000 && done.empty(); ++i) {
    done = saver.finished();
    std::this_thread::sleep_for(10ms);
  }
  REQUIRE(done.size() == 1);
  REQUIRE_FALSE(done.front());
  CHECK(done.front().error().key == kNoFreeNameKey);
  CHECK(written->load() == 0);
}

}  // namespace kirari::app::play
