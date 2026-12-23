// Several videos opened with one gesture. The system starts a launch per file ("%1" on Windows, %f on Linux),
// and the order in which they reach the player says nothing; a drop on the window sends one event per file.
// The first in the order of their folder plays: the others follow it on their own (episodes.h).
#pragma once

#include <cstdint>
#include <filesystem>

namespace kirari::app::play {

class OpenedTogether {
 public:
  // False when the video only follows one received less than kTogetherNs before; true when it takes the place
  // of what plays: opened later, in another folder, or before the others in theirs. at_ns: its arrival, on
  // SDL's clock.
  bool opens(const std::filesystem::path& video, std::uint64_t at_ns);

  static constexpr std::uint64_t kTogetherNs = 1'000'000'000;

 private:
  std::filesystem::path first_;
  std::uint64_t last_ns_ = 0;
};

// The gesture this process is receiving, whatever the screen that reads it. From any thread.
bool opens_now(const std::filesystem::path& video, std::uint64_t at_ns);

}  // namespace kirari::app::play
