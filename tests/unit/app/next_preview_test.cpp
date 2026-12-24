// The readers of the next episode's image and of the seek bar thumbnails, stopped from the window's thread: a
// read blocked in the kernel (here the open(2) of a FIFO without a writer, like a silent network share) does
// not hold the window.
#ifndef _WIN32
#include "app/play/ui/next_preview.h"

#include <chrono>
#include <fcntl.h>
#include <filesystem>
#include <optional>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

#include <catch2/catch_test_macros.hpp>
#include <imgui.h>

#include "../../support/scratch_dir.h"
#include "app/play/player/pumped_task.h"
#include "app/play/ui/seek_previews.h"
#include "core/utf8_path.h"
#include "media/bench_clip.h"

namespace kirari::app::play {
namespace {

using namespace std::chrono_literals;

struct StuckFile {
  std::filesystem::path path;
  StuckFile() {
    path = std::filesystem::temp_directory_path() /
           ("kirari-stuck-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    REQUIRE(mkfifo(core::to_utf8(path).c_str(), 0600) == 0);
  }
  // Opens the writing side, then closes it, as long as a reader is still blocked: it gets its end of file and
  // its thread returns.
  ~StuckFile() {
    const auto until = std::chrono::steady_clock::now() + 5s;
    while (abandoned_running() != 0 && std::chrono::steady_clock::now() < until) {
      if (const int fd = open(core::to_utf8(path).c_str(), O_WRONLY | O_NONBLOCK); fd >= 0) close(fd);
      std::this_thread::sleep_for(10ms);
    }
    settle_abandoned_threads(5s);
    std::filesystem::remove(path);
  }
};

}  // namespace

TEST_CASE("Next episode preview: a reader stuck in open does not hold the next one", "[app][threads]") {
  const StuckFile stuck;
  const auto start = std::chrono::steady_clock::now();
  {
    NextPreview preview;
    preview.set(stuck.path, std::filesystem::temp_directory_path() / "kirari-no-themes.tsv");
    std::this_thread::sleep_for(100ms);  // the reader is in open(2)
    preview.set(std::nullopt, {});
  }
  CHECK(std::chrono::steady_clock::now() - start < 3s);
}

TEST_CASE("Seek bar thumbnails: a reader stuck in open does not hold the closing", "[app][threads]") {
  const StuckFile stuck;
  const auto start = std::chrono::steady_clock::now();
  {
    SeekPreviews previews;
    previews.set_file(stuck.path);
    CHECK_FALSE(previews.tile(0).has_value());  // starts the reader
    std::this_thread::sleep_for(100ms);
  }
  CHECK(std::chrono::steady_clock::now() - start < 3s);
}

TEST_CASE("The thumbnails are read at the size they are drawn", "[app][threads]") {
  const kirari::test::ScratchDir scratch("preview-sizes");
  const std::filesystem::path clip = scratch.path() / "clip.mkv";
  REQUIRE(media::write_bench_clip(clip, {.width = 1280, .height = 720, .fps = 24, .seconds = 1}));
  ImGui::CreateContext();
  const auto width_of = [](const auto& tile) {
    for (const auto until = std::chrono::steady_clock::now() + 20s;
         std::chrono::steady_clock::now() < until;) {
      if (const std::optional<PreviewTile> shown = tile()) return shown->width;
      std::this_thread::sleep_for(5ms);
    }
    return 0.0F;
  };
  {
    SeekPreviews previews;
    previews.set_file(clip);
    const auto thumbnail = [&] { return previews.tile(0); };
    CHECK(width_of(thumbnail) == kPreviewWidth);
    // A 4K display at 200 %: the interface's scale changes with the video open.
    previews.set_scale(2.0F);
    CHECK(width_of(thumbnail) == 2.0F * kPreviewWidth);
    previews.release_texture();
    NextPreview next;
    next.set_scale(1.5F);
    next.set(clip, scratch.path() / "themes.tsv");
    const auto image = [&] { return next.tile(); };
    CHECK(width_of(image) == 1.5F * kNextImageWidth);
    next.release_texture();
  }
  ImGui::DestroyContext();
}

}  // namespace kirari::app::play
#endif
