// The episodes beside the video in its folder, asked to the disk on a thread without holding the picture: the
// titles the bar shows, and the one a key steps to. A share that wakes its disks takes seconds.
#pragma once

#include <chrono>
#include <filesystem>
#include <functional>
#include <optional>
#include <utility>

#include "app/play/player/disk_question.h"
#include "app/play/session/episodes.h"

namespace kirari::app::play {

class EpisodeSearch {
 public:
  using Look = std::function<EpisodesBeside(const std::filesystem::path& file)>;
  // Where a requested step leads. answered false: the folder did not answer within the limit.
  struct Step {
    int direction = 0;
    bool answered = false;
    std::optional<std::filesystem::path> file;  // nothing: no episode that way
  };

  EpisodeSearch() : EpisodeSearch(&episodes_beside) {}
  // The question to the disk and its limit, for the tests.
  explicit EpisodeSearch(Look look, std::chrono::milliseconds limit = kFolderIoLimit)
      : question_(std::move(look), limit) {}

  // The episodes beside file, null until its folder answers. Never waits, like the calls below.
  const EpisodesBeside* follow(const std::filesystem::path& file) { return question_.follow(file); }
  // The folder did not answer within the limit; its answer still counts if it comes.
  bool silent() const { return question_.silent(); }

  // Asks for the neighbour that way. The folder is read again, an episode may have arrived since the opening;
  // the last request counts.
  void step(int direction) {
    step_ = direction;
    question_.forget();
  }
  // Once per round of the loop: where the requested step leads, once.
  std::optional<Step> take_step(const std::filesystem::path& file);
  // The video ends before the answer: the direction asked, to search on the way out.
  std::optional<int> give_up_step() { return std::exchange(step_, std::nullopt); }

 private:
  DiskQuestion<std::filesystem::path, EpisodesBeside> question_;
  std::optional<int> step_;
};

}  // namespace kirari::app::play
