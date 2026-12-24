// The next or previous episode of a series: the videos of the same folder, in the "natural" order of names
// ("ep2" before "ep10"), as a file manager would sort them.
#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>

namespace kirari::app::play {

// Compares two names in natural reading: consecutive digits form a number, case does not count. Negative,
// zero or positive like strcmp.
int natural_compare(std::string_view a, std::string_view b);

// The first to play of videos of one folder (at least one): the others follow it in the order of
// EpisodesBeside. The episodes come first, then the specials, then the extras. Their names are read
// together, as the folder's are, without touching the disk.
std::filesystem::path first_to_play(std::span<const std::filesystem::path> videos);

// The videos on both sides of `current` in its folder; nothing at the ends of the list or if the folder
// cannot be read. Only known video extensions enter (default_player.h). The specials of season 0 and the
// extras (NCOP, PV, menu) have their own lists: the last episode of a season is not followed by them, nor one
// of them by an episode.
struct EpisodesBeside {
  std::optional<std::filesystem::path> previous;
  std::optional<std::filesystem::path> next;
  // The next one goes on with the series of current, or with a sequel that keeps its title ("Overlord II"
  // after "Overlord"): continuous playback starts it. After the last episode of a series, the folder can hold
  // another one, which only a key opens. Names without an episode number do not tell: true.
  bool goes_on = false;
};
// together: the videos of this folder opened by the last gesture (opened_together.h). After the last episode
// of a series, the next of them follows, whatever its series.
EpisodesBeside episodes_beside(const std::filesystem::path& current,
                               std::span<const std::filesystem::path> together = {});

// A file still being downloaded. Its read end is not the end of the video: if it has grown since opening, or
// grows during a short wait (written in the last 10 seconds), playback reopens it at the same place, duration
// read again, instead of moving on to the next episode.
struct GrowingFile {
  std::uintmax_t size = 0;
  static GrowingFile of(const std::filesystem::path& file);
  bool grew(const std::filesystem::path& file,
            std::chrono::milliseconds wait = std::chrono::milliseconds(3000)) const;
};

}  // namespace kirari::app::play
