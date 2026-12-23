// A question put to a disk by the thread that draws (disk_question.h), and the folders of the settings menu
// that go through it: a disk that does not answer never holds the caller.
#include "app/play/player/disk_question.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <thread>

#include <catch2/catch_test_macros.hpp>
#include <imgui.h>

#include "../../support/scratch_dir.h"
#include "app/play/session/resume.h"
#include "app/play/ui/menu/settings_engines.h"
#include "app/play/ui/menu/settings_export.h"
#include "app/play/ui/menu/settings_panel.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

using namespace std::chrono_literals;
namespace fs = std::filesystem;

// A disk that answers only once woken; its looks outlive the test that gave up on them.
struct SleepingDisk {
  std::promise<void> alarm;
  std::shared_future<void> awake = alarm.get_future().share();
  std::shared_ptr<std::atomic<int>> looks = std::make_shared<std::atomic<int>>(0);

  template <class Answer>
  std::function<Answer(const std::string&)> answering(Answer answer) const {
    return [awake = awake, looks = looks, answer](const std::string&) {
      ++*looks;
      awake.wait();
      return answer;
    };
  }
  void wake() { alarm.set_value(); }
};

template <class Follow>
bool within(std::chrono::milliseconds limit, Follow answered) {
  const auto end = std::chrono::steady_clock::now() + limit;
  while (std::chrono::steady_clock::now() < end) {
    if (answered()) return true;
    std::this_thread::sleep_for(2ms);
  }
  return false;
}

}  // namespace

TEST_CASE("A disk question gives its answer at a later frame, without holding the caller", "[app][panel]") {
  SleepingDisk disk;
  DiskQuestion<std::string, int> question(disk.answering(7));
  const auto began = std::chrono::steady_clock::now();
  CHECK(question.follow("share") == nullptr);
  CHECK(std::chrono::steady_clock::now() - began < 2s);
  CHECK(question.waiting());
  CHECK_FALSE(question.silent());
  disk.wake();
  REQUIRE(within(5s, [&] { return question.follow("share") != nullptr; }));
  CHECK(*question.follow("share") == 7);
  CHECK_FALSE(question.waiting());
  CHECK(*disk.looks == 1);  // known: not asked at each frame
  CHECK(question.follow("other") == nullptr);
}

TEST_CASE("A silent disk holds one look, and its late answer still counts", "[app][panel]") {
  SleepingDisk disk;
  DiskQuestion<std::string, int> question(disk.answering(7), 40ms);
  CHECK(question.follow("share", 1ms) == nullptr);
  CHECK(within(5s, [&] {
    CHECK(question.follow("share", 1ms) == nullptr);
    return question.silent();
  }));
  CHECK_FALSE(question.waiting());
  for (int i = 0; i < 50; ++i) {
    CHECK(question.follow("share", 1ms) == nullptr);
    std::this_thread::sleep_for(2ms);
  }
  CHECK(*disk.looks == 1);
  disk.wake();
  CHECK(within(5s, [&] { return question.follow("share") != nullptr; }));
}

TEST_CASE("Another disk question waits for the running one, at most its limit", "[app][panel]") {
  auto stuck = std::make_shared<std::promise<void>>();
  DiskQuestion<std::string, std::string> question(
      [silence = stuck->get_future().share()](const std::string& asked) {
        if (asked == "share") silence.wait();
        return asked;
      },
      40ms);
  CHECK(question.follow("share") == nullptr);
  CHECK(question.follow("local") == nullptr);
  REQUIRE(within(5s, [&] { return question.follow("local") != nullptr; }));
  CHECK(*question.follow("local") == "local");
  stuck->set_value();
}

TEST_CASE("A disk answer is renewed past its age, and asked again once forgotten", "[app][panel]") {
  auto looks = std::make_shared<std::atomic<int>>(0);
  DiskQuestion<std::string, int> question([looks](const std::string&) { return ++*looks; });
  REQUIRE(within(5s, [&] { return question.follow("folder") != nullptr; }));
  CHECK(within(5s, [&] {
    const int* answer = question.follow("folder", 1ms);
    REQUIRE(answer != nullptr);  // the previous answer serves meanwhile
    return *answer >= 3;
  }));
  REQUIRE(within(5s, [&] {
    question.follow("folder");
    return !question.waiting();
  }));
  const int before = *looks;
  question.forget();
  REQUIRE(within(5s, [&] { return question.follow("folder") != nullptr; }));
  CHECK(*looks == before + 1);
}

TEST_CASE("The state of a folder typed in the menu", "[app][panel]") {
  const test::ScratchDir dir("folder-state");
  CHECK(folder_state(core::to_utf8(dir.path())) == FolderState::Usable);
  CHECK(fs::is_empty(dir.path()));  // the write test leaves nothing
  CHECK(folder_state(core::to_utf8(dir.path() / "new")) == FolderState::Usable);
  CHECK(folder_state(core::to_utf8(dir.path() / "missing" / "new")) == FolderState::Missing);
  std::ofstream(dir.path() / "file") << 'x';
  CHECK(folder_state(core::to_utf8(dir.path() / "file")) == FolderState::File);
}

TEST_CASE("Leaving a video: the size its position is kept under is that of the file now", "[app][resume]") {
  const test::ScratchDir dir("last-look");
  const fs::path file = dir.path() / "episode.mkv";
  const fs::path store = dir.path() / "resume.tsv";
  std::ofstream(file) << std::string(16, 'x');
  const std::optional<VideoIdentity> looked = video_identity(file);
  std::ofstream(file, std::ios::app) << std::string(16, 'x');  // the download ends after the last look
  const auto last = ask_once_more([file] { return video_identity(file); }, looked);
  REQUIRE(last);
  constexpr std::int64_t kWatchedUs = 600'000'000;
  REQUIRE(remember_position(store, *last, kWatchedUs, 0));
  CHECK(resume_position(store, file) == kWatchedUs);
  // A disk that went silent: what it last said, without waiting for it.
  SleepingDisk disk;
  const auto silent = disk.answering(std::optional<VideoIdentity>());
  const auto begun = std::chrono::steady_clock::now();
  const auto kept = ask_once_more([silent] { return silent({}); }, last, 40ms);
  CHECK(std::chrono::steady_clock::now() - begun < 5s);
  REQUIRE(kept);
  CHECK(kept->size == 32);
  disk.wake();
}

TEST_CASE("The state of an export's output file", "[app][panel]") {
  const test::ScratchDir dir("output-state");
  const fs::path source = dir.path() / "episode.mkv";
  std::ofstream(source) << 'x';
  std::ofstream(dir.path() / "taken.mkv") << 'x';
  const auto state = [&](const fs::path& output) {
    return output_state({.output = output, .source = source});
  };
  CHECK(state(dir.path() / "export.mkv") == OutputState::New);
  CHECK(state(dir.path() / "taken.mkv") == OutputState::Exists);
  CHECK(state(source) == OutputState::Source);
  CHECK(state(dir.path() / "missing" / "export.mkv") == OutputState::NoFolder);
}

// The Enter key in the field, then frames: none waits for the disk.
TEST_CASE("A folder typed in the menu is taken once its disk has answered", "[app][panel]") {
  ImGui::CreateContext();
  ImGuiIO& io = ImGui::GetIO();
  io.IniFilename = nullptr;
  io.DisplaySize = ImVec2(800.0F, 600.0F);
  io.DeltaTime = 1.0F / 60.0F;
  unsigned char* pixels = nullptr;
  int side = 0;
  io.Fonts->GetTexDataAsRGBA32(&pixels, &side, &side);
  {
    SleepingDisk disk;
    std::string value;
    FolderField field{.disk =
                          DiskQuestion<std::string, FolderState>(disk.answering(FolderState::Usable), 40ms)};
    const auto frame = [&](bool focus = false) {
      ImGui::NewFrame();
      ImGui::SetNextWindowSize(ImVec2(700.0F, 400.0F));
      ImGui::Begin("menu");
      if (focus) ImGui::SetKeyboardFocusHere();
      folder_field("captures", value, field);
      ImGui::End();
      ImGui::Render();
    };
    const std::string share = core::to_utf8(fs::temp_directory_path() / "share");
    frame(true);
    frame();
    io.AddInputCharactersUTF8(share.c_str());
    frame();
    io.AddKeyEvent(ImGuiKey_Enter, true);
    const auto began = std::chrono::steady_clock::now();
    frame();
    io.AddKeyEvent(ImGuiKey_Enter, false);
    frame();
    CHECK(std::chrono::steady_clock::now() - began < 2s);
    REQUIRE(field.asked == share);
    CHECK(value.empty());
    CHECK(within(5s, [&] {
      frame();
      return !field.problem.empty();  // the folder does not answer
    }));
    CHECK(value.empty());
    disk.wake();
    CHECK(within(5s, [&] {
      frame();
      return value == share;
    }));
    CHECK(field.problem.empty());
    CHECK(field.asked.empty());
  }
  ImGui::DestroyContext();
}

}  // namespace kirari::app::play
