// A dropped video checked off the window's thread (app/play/player/drop_check.h), and what a refused one
// says.
#include "app/play/player/drop_check.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_init.h>
#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/player/player_probe.h"
#include "app/play/player/pumped_task.h"
#include "app/play/ui/visible_error.h"

namespace kirari::app::play {
namespace {

using namespace std::chrono_literals;

// The answer of a local disk, as the loop that turns receives it; nothing if none came.
std::optional<DropCheck::Answer> answer_of(DropCheck& check) {
  const auto until = std::chrono::steady_clock::now() + 10s;
  while (check.pending() && std::chrono::steady_clock::now() < until) {
    if (auto answer = check.take()) return answer;
    std::this_thread::sleep_for(1ms);
  }
  return std::nullopt;
}

struct Folder {
  std::filesystem::path dir = kirari::test::scratch_root() / "kirari-drop-check";
  Folder() {
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir / "folder.mkv");
    std::ofstream(dir / "ep01.mkv") << "v";
    std::ofstream(dir / "ep02.mkv") << "v";
  }
  ~Folder() { std::filesystem::remove_all(dir); }
  Folder(const Folder&) = delete;
  Folder& operator=(const Folder&) = delete;
};

}  // namespace

TEST_CASE("Subtitles dropped during a preparation wait for the video to open", "[app][drop]") {
  const Folder at;
  DropCheck check;
  std::vector<Dropped> waiting;
  keep_drop({.path = at.dir / "ep01.ass", .kind = DropKind::Subtitles}, check, at.dir / "ep01.mkv", waiting);
  keep_drop({.path = at.dir / "notes.txt", .kind = DropKind::Other}, check, at.dir / "ep01.mkv", waiting);
  CHECK_FALSE(check.pending());
  REQUIRE(waiting.size() == 2);
  CHECK(waiting.front().path == at.dir / "ep01.ass");
  CHECK(waiting.front().kind == DropKind::Subtitles);
  CHECK(waiting.back().kind == DropKind::Other);  // refused with a message by the chain
  // A video asks the disk at once: it can stop the preparation.
  keep_drop({.path = at.dir / "ep02.mkv", .kind = DropKind::Video}, check, at.dir / "ep01.mkv", waiting);
  CHECK(check.pending());
  CHECK(waiting.size() == 2);
}

TEST_CASE("dropped video: another file takes the place of the current one", "[app][drop]") {
  const Folder at;
  DropCheck check;
  CHECK_FALSE(check.pending());
  CHECK_FALSE(check.take());
  check.start(at.dir / "ep02.mkv", at.dir / "ep01.mkv");
  CHECK(check.pending());
  const auto answer = answer_of(check);
  REQUIRE(answer);
  CHECK_FALSE(answer->refused);
  CHECK(answer->video == at.dir / "ep02.mkv");
  CHECK_FALSE(check.pending());  // once
}

TEST_CASE("dropped video: the current one, a folder or a missing file does not close playback",
          "[app][drop]") {
  const Folder at;
  DropCheck check;
  // The current video by another path: nothing to do, nothing to say.
  check.start(at.dir / "folder.mkv" / ".." / "ep01.mkv", at.dir / "ep01.mkv");
  CHECK_FALSE(answer_of(check));
  CHECK_FALSE(check.pending());
  check.start(at.dir / "folder.mkv", at.dir / "ep01.mkv");
  const auto folder = answer_of(check);
  REQUIRE(folder);
  REQUIRE(folder->refused);
  CHECK(folder->refused->key == kFolderKey);
  check.start(at.dir / "ep99.mkv", at.dir / "ep01.mkv");
  const auto missing = answer_of(check);
  REQUIRE(missing);
  REQUIRE(missing->refused);
  CHECK(missing->refused->key == kFileMissingKey);
  CHECK(missing->video == at.dir / "ep99.mkv");
}

TEST_CASE("dropped video: a silent share does not hold the window", "[app][drop]") {
  REQUIRE(settle_abandoned_threads(5s));
  std::atomic<bool> release = false;
  DropCheck check([&release](const std::filesystem::path&, const std::filesystem::path&) {
    while (!release.load()) std::this_thread::sleep_for(1ms);
    return std::expected<bool, Refusal>(true);
  });
  const auto start = std::chrono::steady_clock::now();
  check.start("/share/ep05.mkv", "ep01.mkv");
  CHECK_FALSE(check.take());
  CHECK_FALSE(check.take());
  CHECK(std::chrono::steady_clock::now() - start < 1s);
  CHECK(check.pending());
  // The current video ends meanwhile: the dropped one follows it, without waiting for the disk.
  CHECK(check.give_up() == std::filesystem::path("/share/ep05.mkv"));
  CHECK_FALSE(check.pending());
  CHECK_FALSE(check.give_up());
  release = true;
  CHECK(settle_abandoned_threads(5s));
}

TEST_CASE("dropped video: the window closed during the wait ends it", "[app][drop]") {
  REQUIRE(settle_abandoned_threads(5s));
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
  std::atomic<bool> release = false;
  DropCheck check([&release](const std::filesystem::path&, const std::filesystem::path&) {
    for (int i = 0; i < 3'000 && !release.load(); ++i) std::this_thread::sleep_for(1ms);
    return std::expected<bool, Refusal>(true);
  });
  check.start("/share/ep05.mkv", "ep01.mkv");
  SDL_Event quit{};
  quit.type = SDL_EVENT_QUIT;
  REQUIRE(SDL_PushEvent(&quit));
  const auto start = std::chrono::steady_clock::now();
  CHECK_FALSE(check.wait());
  CHECK(std::chrono::steady_clock::now() - start < 1s);
  CHECK(window_close_requested());  // left for the caller
  release = true;
  static_cast<void>(check.give_up());
  SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
  CHECK(settle_abandoned_threads(5s));
  SDL_Quit();
}

TEST_CASE("dropped video: a current file whose share is silent does not refuse a local one", "[app][drop]") {
  REQUIRE(settle_abandoned_threads(5s));
  const Folder at;
  const auto released = std::make_shared<std::atomic<bool>>(false);
  DropCheck check([released](const std::filesystem::path& video, const std::filesystem::path& current) {
    return replaces_video(video, current, [released](const auto&, const auto&) {
      for (int i = 0; i < 10'000 && !released->load(); ++i) std::this_thread::sleep_for(1ms);
      return false;
    });
  });
  const auto start = std::chrono::steady_clock::now();
  check.start(at.dir / "ep02.mkv", "/share/ep01.mkv");
  const auto answer = answer_of(check);
  CHECK(std::chrono::steady_clock::now() - start < 5s);
  *released = true;
  REQUIRE(answer);
  CHECK_FALSE(answer->refused);
  CHECK(answer->video == at.dir / "ep02.mkv");
  CHECK(settle_abandoned_threads(5s));
}

TEST_CASE("dropped videos: a whole season dropped at once asks the disk for the last one only",
          "[app][drop]") {
  REQUIRE(settle_abandoned_threads(5s));
  std::atomic<int> asked = 0;
  DropCheck check([&asked](const std::filesystem::path&, const std::filesystem::path&) {
    ++asked;
    return std::expected<bool, Refusal>(true);
  });
  for (int i = 1; i <= 12; ++i) check.start("ep" + std::to_string(i) + ".mkv", {});
  const auto answer = answer_of(check);
  REQUIRE(answer);
  CHECK(answer->video == std::filesystem::path("ep12.mkv"));
  CHECK(asked == 1);
}

TEST_CASE("probe: a missing file and a folder are said as such", "[app][drop]") {
  const Folder at;
  const auto missing = probe_once(at.dir / "ep99.mkv");
  REQUIRE_FALSE(missing);
  CHECK(missing.error().key == kFileMissingKey);
  const auto folder = probe_once(at.dir / "folder.mkv");
  REQUIRE_FALSE(folder);
  CHECK(folder.error().key == kFolderKey);
  CHECK(visible_error(missing.error()) != visible_error(folder.error()));
}

}  // namespace kirari::app::play
