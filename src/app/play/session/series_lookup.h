// The series of the current video, requested from AniList once per file, in the background, and requested
// again as long as the question fails (no network, AniList down): after 30 s, 1 min, 2 min, 4 min, then every
// 5 min. A new episode requests again at once. No separate network test: the question itself stands in for
// one (a test would succeed while AniList is down, or the reverse). The online theme search (theme_finder.h)
// and Discord (discord_presence.h) share it: one question per episode, and a network that comes back during
// an episode benefits both.
#pragma once

#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <mutex>
#include <optional>
#include <stop_token>
#include <thread>

#include "app/play/session/anilist.h"
#include "app/play/session/episode_name.h"

namespace kirari::app::play {

// The wait after failures failed questions (1: the first).
std::chrono::seconds series_retry_delay(int failures);

class SeriesLookup {
 public:
  explicit SeriesLookup(std::filesystem::path file);
  ~SeriesLookup();
  SeriesLookup(const SeriesLookup&) = delete;
  SeriesLookup& operator=(const SeriesLookup&) = delete;

  const std::filesystem::path& file() const { return file_; }
  // The title and the episode read in the name, without network; nothing without an episode number (probably
  // not an anime).
  const std::optional<EpisodeName>& name() const { return name_; }
  // The series, once found.
  std::optional<AniListSeries> series() const;
  // Waits for the answer: the series, or nothing for an unknown title (or no name read); nothing too if stop
  // is requested before.
  std::optional<AniListSeries> wait(const std::stop_token& stop);
  // The same wait, bounded: nothing if the answer has not come in time (no network).
  std::optional<AniListSeries> wait_for(const std::stop_token& stop, std::chrono::milliseconds patience);

 private:
  void run(const std::stop_token& stop);

  std::filesystem::path file_;
  std::optional<EpisodeName> name_;
  mutable std::mutex mutex_;
  std::condition_variable_any changed_;
  bool settled_ = false;  // found, unknown or without a name: nothing more will come
  std::optional<AniListSeries> series_;
  std::jthread thread_;  // last: stopped and joined before the rest
};

}  // namespace kirari::app::play
