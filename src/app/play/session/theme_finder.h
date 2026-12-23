// The search for the opening and the ending of the current video, in the background: the memory first
// (theme_cache.h), then AniSkip and AnimeThemes if the options want it (aniskip.h, animethemes.h), then, for
// what is still missing or without network, the comparison with a neighbouring episode of the folder
// (theme_search.h), whose result is kept for both episodes. Playback continues meanwhile; the chapters arrive
// when the search answers (one to a few seconds of audio decoding).
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include "app/play/player/pumped_task.h"
#include "app/play/session/chapters.h"
#include "app/play/session/series_lookup.h"
#include "app/play/session/theme_search.h"

namespace kirari::app::play {

// The ways of searching the settings allow; the memory always answers.
struct ThemeSources {
  bool compare = true;       // skip_button: the episode comparison
  bool aniskip = false;      // online_themes
  bool animethemes = false;  // animethemes
  friend bool operator==(const ThemeSources&, const ThemeSources&) = default;
};

class ThemeFinder;

// Destroying a ThemeFinder stops its search from the window's thread: the search is waited for at most
// kReaderStopLimit, then left to its fate with the object it reads (a read stuck on a silent network share
// does not freeze the window at the next episode or at closing).
struct ThemeFinderRetire {
  void operator()(ThemeFinder* finder) const;
};
using ThemeFinderPtr = std::unique_ptr<ThemeFinder, ThemeFinderRetire>;

class ThemeFinder {
 public:
  // neighbour: the next episode of the folder, otherwise the previous one; duration_us: the video's (0:
  // unknown, AniSkip is not asked); series: the file's series (series_lookup.h), which AniSkip and
  // AnimeThemes wait for, even for long if the network is missing; null without them.
  ThemeFinder(std::filesystem::path file, std::optional<std::filesystem::path> neighbour,
              std::filesystem::path store, ThemeSources sources, std::int64_t duration_us,
              std::shared_ptr<SeriesLookup> series);
  ~ThemeFinder();
  ThemeFinder(const ThemeFinder&) = delete;
  ThemeFinder& operator=(const ThemeFinder&) = delete;

  const std::filesystem::path& file() const { return file_; }
  const ThemeSources& sources() const { return sources_; }
  // The result, as soon as it is there (nothing before, or if nothing could be searched).
  std::optional<EpisodeThemes> result();
  // The count of skipped or missed playback frames (FrameStats): if it goes up, reading the episodes pauses
  // (read_episode_audio).
  void follow_playback(std::int64_t late_frames) {
    late_frames_.store(late_frames, std::memory_order_relaxed);
  }

 private:
  void run(const std::stop_token& stop, std::optional<std::filesystem::path> neighbour);
  // known: what the network has already given, kept in what is announced during the comparison.
  std::optional<EpisodeThemes> compare(const std::stop_token& stop, const std::filesystem::path& neighbour,
                                       const EpisodeThemes& known);
  // What is already found, returned by result() before the end of the search; keep: also kept in the store,
  // for a reopened video, with finished false as long as the search is not finished.
  void publish(const EpisodeThemes& themes, bool keep, bool finished = false);
  // Fills the opening or the ending missing from themes through AniSkip, then AnimeThemes, each answering
  // once; true if it added one. patience: the wait for the series (AniList), without a limit if empty.
  bool complete_online(const std::stop_token& stop, EpisodeThemes& themes,
                       std::optional<std::chrono::milliseconds> patience);
  bool ask_online_first(const std::stop_token& stop, std::optional<EpisodeThemes>& themes);
  bool retry_online(const std::stop_token& stop, EpisodeThemes& themes);
  bool compare_missing(const std::stop_token& stop, const std::filesystem::path& neighbour,
                       std::optional<EpisodeThemes>& themes);
  bool complete_from_aniskip(const std::stop_token& stop, int mal_id, int episode, EpisodeThemes& themes);
  bool complete_from_animethemes(const std::stop_token& stop, int mal_id, int episode, MissingThemes wanted,
                                 EpisodeThemes& themes);

  std::filesystem::path file_;
  std::filesystem::path store_;
  ThemeSources sources_;
  std::int64_t duration_us_ = 0;
  std::shared_ptr<SeriesLookup> series_;
  std::optional<EpisodeAudio> mine_;  // the episode's sound, once read
  bool aniskip_asked_ = false;
  MissingThemes animethemes_left_;  // those AnimeThemes has not answered for yet
  bool compared_ = false;           // the comparison with the neighbour went to its end
  bool outage_ = false;             // the last AniSkip or AnimeThemes request got no answer
  std::mutex mutex_;
  std::optional<EpisodeThemes> found_;
  std::atomic<std::int64_t> late_frames_{0};
  // Each long loop of the search checks for the stop; ThemeFinderRetire waits for it at most
  // kReaderStopLimit.
  ExitFlag exited_;
  std::jthread thread_;
  friend struct ThemeFinderRetire;
};

}  // namespace kirari::app::play
