// The episode being watched shown on Discord (setting off by default): "Watching Kirari", the series and the
// episode, with the remaining time. The series comes from AniList when it is found there (series_lookup.h),
// otherwise from the title read in the file name, whole; the file name only if no episode is read in it (a
// truncated name would mislead more than help). The Discord application is looked for locally every 15 s
// (discord_ipc.h), without waiting for the network; a separate thread talks to it, the playback loop only
// posts what it shows.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "app/play/session/anilist.h"
#include "app/play/session/episode_name.h"

namespace kirari::app::play {

// The "Kirari" application registered with Discord (Discord's developer portal); a public identifier, as with
// every player that does it.
inline constexpr std::string_view kDiscordClientId = "1578330862087307296";
// The activity's image: the application's "kirari" asset.
inline constexpr std::string_view kDiscordImage = "kirari";

// The activity's two lines: the series (or the file), then the season and the episode.
struct DiscordLines {
  std::string details;
  std::string state;
  bool operator==(const DiscordLines&) const = default;
};

// The title already says the season ("Season 2", "Part 2", "II", "2nd Season", a final "2"): it is not
// written a second time.
bool title_says_season(std::string_view title, int season);
DiscordLines discord_lines(const std::filesystem::path& file, const std::optional<EpisodeName>& name,
                           const std::optional<AniListSeries>& series, bool paused);

// What playback shows: the lines, and the end of the episode if it is moving (nothing while paused).
struct DiscordShown {
  DiscordLines lines;
  std::optional<std::int64_t> start_ms;  // Unix time of the episode's start, at this speed
  std::optional<std::int64_t> end_ms;
  bool operator==(const DiscordShown&) const = default;
};

// Discord refuses an activity whose details or state exceed 128 characters: each is cut to 128 UTF-8 bytes,
// never in the middle of a character. It also refuses a single character ("K"): a zero-width space completes
// it.
inline constexpr std::size_t kDiscordFieldBytes = 128;
std::string discord_field(std::string_view text);

// The SET_ACTIVITY command; without shown, the activity cleared.
std::string discord_activity_command(const std::optional<DiscordShown>& shown, long pid,
                                     std::string_view nonce);

class DiscordPresence {
 public:
  DiscordPresence();
  // Where the Discord application is looked for (discord_ipc_paths by default; a test gives its own).
  explicit DiscordPresence(std::vector<std::filesystem::path> places);
  ~DiscordPresence();
  DiscordPresence(const DiscordPresence&) = delete;
  DiscordPresence& operator=(const DiscordPresence&) = delete;

  // What to show; nothing: the activity cleared (setting off, home screen). The thread starts at the first
  // call that shows something. A time that slides by less than 2 s sends nothing.
  void show(std::optional<DiscordShown> shown);

 private:
  void run(const std::stop_token& stop);

  std::vector<std::filesystem::path> places_;
  std::mutex mutex_;
  std::condition_variable_any changed_;
  std::optional<DiscordShown> wanted_;
  bool asked_ = false;  // wanted_ has changed since the last send
  std::jthread thread_;
};

}  // namespace kirari::app::play
