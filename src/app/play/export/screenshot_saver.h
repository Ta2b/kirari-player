// Screenshots written in the background: the frame read back from the card (PlaceboScreen::take_capture) is
// encoded to PNG (media/png_writer.h) by a single thread, a few hundred ms in 4K, while playback goes on; the
// player reads the result on the next round to say so on screen. The same thread looks for a free name, just
// before writing: two screenshots of the same instant do not share one, and the folder is only ever asked
// there. A 4K frame weighs 33 MB: at most kPending wait or are being written, one more screenshot is dropped.
// The thread only touches a state it shares: a folder on a share that no longer answers holds it, not the
// player (stop_or_abandon).
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <stop_token>
#include <string_view>
#include <thread>
#include <vector>

#include "app/play/player/pumped_task.h"
#include "app/play/screen/placebo_screen.h"
#include "core/types.h"

namespace kirari::app::play {

// The key of the refusal of a screenshot whose instant has no free name left (free_screenshot_path).
inline constexpr std::string_view kNoFreeNameKey = "screenshot.no-free-name";

class ScreenshotSaver {
 public:
  static constexpr std::size_t kPending = 2;
  // Two 4K screenshots take about a second on a local disk.
  static constexpr std::chrono::milliseconds kLastWrites{5000};
  using Write =
      std::function<std::expected<void, Refusal>(const std::filesystem::path&, const ScreenCapture&)>;
  using FreeName = std::function<std::filesystem::path(const std::filesystem::path& wanted)>;

  ScreenshotSaver();
  // Exposed for the tests.
  explicit ScreenshotSaver(Write write, std::chrono::milliseconds last_writes = kLastWrites,
                           FreeName free_name = {});
  // The pending screenshots are written before closing, for last_writes at most.
  ~ScreenshotSaver();
  ScreenshotSaver(const ScreenshotSaver&) = delete;
  ScreenshotSaver& operator=(const ScreenshotSaver&) = delete;

  // To wanted (screenshot_path), or to the first free name after it. The disk is not asked here. False:
  // kPending screenshots are already waiting, this one is dropped.
  bool save(ScreenCapture capture, std::filesystem::path wanted);
  // The screenshots finished since the last call: the file written, or why it was not.
  std::vector<std::expected<std::filesystem::path, Refusal>> finished();

 private:
  struct Job {
    ScreenCapture capture;
    std::filesystem::path wanted;
  };
  struct Shared {
    Write write;
    FreeName free_name;
    std::mutex mutex;
    std::condition_variable_any wake;
    std::deque<Job> queue;
    bool writing = false;  // one more than queue holds
    std::vector<std::expected<std::filesystem::path, Refusal>> done;
  };
  static std::expected<std::filesystem::path, Refusal> write_free(const Shared& shared, const Job& job);
  static void run(Shared& shared, const std::stop_token& stop);

  std::shared_ptr<Shared> shared_ = std::make_shared<Shared>();
  std::chrono::milliseconds last_writes_;
  ExitFlag exited_;
  std::jthread thread_;  // started at the first screenshot
};

}  // namespace kirari::app::play
