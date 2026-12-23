// Several videos opened with one gesture. The system starts a launch per file ("%1" on Windows, %f on Linux),
// and the order in which they reach the player says nothing; a drop on the window sends one event per file.
// The first one plays (first_to_play, episodes.h): the others follow it on their own.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

namespace kirari::app::play {

class OpenedTogether {
 public:
  // The video to open in place of what plays: this one when it is opened later, in another folder, or before
  // the others in theirs; another of the gesture when this name makes the others read otherwise. Nothing when
  // it only follows one received less than kTogetherNs before. at_ns: its arrival, on SDL's clock.
  std::optional<std::filesystem::path> opens(const std::filesystem::path& video, std::uint64_t at_ns);

  static constexpr std::uint64_t kTogetherNs = 1'000'000'000;

 private:
  // The names read again at each arrival: a season and more, but not a whole library.
  static constexpr std::size_t kReadTogether = 64;

  std::vector<std::filesystem::path> videos_;  // of the gesture, the latest kReadTogether
  std::filesystem::path first_;
  std::uint64_t last_ns_ = 0;
};

// The gesture this process is receiving, whatever the screen that reads it. From any thread.
std::optional<std::filesystem::path> opens_now(const std::filesystem::path& video, std::uint64_t at_ns);

}  // namespace kirari::app::play
