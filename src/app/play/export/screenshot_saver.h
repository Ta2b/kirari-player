// Screenshots written in the background: the frame read back from the card (PlaceboScreen::take_capture) is
// encoded to PNG (media/png_writer.h) by a single thread, a few hundred ms in 4K, while playback goes on; the
// player reads the result on the next round to say so on screen. A 4K frame weighs 33 MB: at most kPending
// wait or are being written, one more screenshot is dropped.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <expected>
#include <filesystem>
#include <mutex>
#include <optional>
#include <stop_token>
#include <thread>
#include <vector>

#include "app/play/screen/placebo_screen.h"
#include "core/types.h"

namespace kirari::app::play {

class ScreenshotSaver {
 public:
  static constexpr std::size_t kPending = 2;

  ScreenshotSaver() = default;
  ~ScreenshotSaver();  // the pending screenshots are written before closing
  ScreenshotSaver(const ScreenshotSaver&) = delete;
  ScreenshotSaver& operator=(const ScreenshotSaver&) = delete;

  // False: kPending screenshots are already waiting, this one is dropped.
  bool save(ScreenCapture capture, std::filesystem::path file);
  // A screenshot waiting or being written goes to this file: screenshot_path does not hand it out again.
  bool reserved(const std::filesystem::path& file);
  // The screenshots finished since the last call: the file written, or why it was not.
  std::vector<std::expected<std::filesystem::path, Refusal>> finished();

 private:
  struct Job {
    ScreenCapture capture;
    std::filesystem::path file;
  };
  void run(const std::stop_token& stop);

  std::mutex mutex_;
  std::condition_variable_any wake_;
  std::deque<Job> queue_;
  std::optional<std::filesystem::path> writing_;  // the file being written
  std::vector<std::expected<std::filesystem::path, Refusal>> done_;
  std::jthread thread_;  // started at the first screenshot
};

}  // namespace kirari::app::play
