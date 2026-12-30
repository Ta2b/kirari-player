// "Trim black bars": the bars encoded in the picture (media/black_bars.h) are measured once per video, by a
// background thread, the first time the setting is on; playback does not wait for it. The screen then leaves
// them out of what it enlarges: decoding, the chain and the export keep the whole picture.
#pragma once

#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

#include "app/play/player/pumped_task.h"
#include "core/shown_area.h"

namespace kirari::app::play {

class BarTrim {
 public:
  BarTrim() = default;
  ~BarTrim();
  BarTrim(const BarTrim&) = delete;
  BarTrim& operator=(const BarTrim&) = delete;

  // Once per round: the current video, and whether its bars are to be trimmed.
  void follow(const std::filesystem::path& file, bool wanted);
  // What the screen shows now: the whole picture until the measurement ends, or if it fails.
  ShownArea area() const;
  // The answer to a setting turned on during playback, given once: true if there are bars.
  std::optional<bool> take_answer();

 private:
  struct Shared {
    std::mutex mutex;
    std::optional<ShownArea> found;
  };
  std::optional<ShownArea> found() const;
  void stop();

  std::filesystem::path file_;
  std::optional<bool> wanted_;  // nothing before the video's first round
  bool asked_ = false;          // turned on during playback, not answered yet
  std::shared_ptr<Shared> shared_;
  std::jthread thread_;
  ExitFlag exited_;
};

}  // namespace kirari::app::play
