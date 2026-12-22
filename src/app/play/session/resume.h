// Playback memory: where each file stopped, to resume at the same place at the next opening. A text file
// (resume.tsv, next to play.toml), one line per video: position, file size, duration (0: unknown, missing
// from the lines from before the "Resume" list) and absolute path. A replaced video (other size) starts from
// the beginning; the oldest ones beyond kResumeEntries are forgotten. A moved video is found again by its
// name and its size; under Windows and macOS, the path is compared regardless of case.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "core/types.h"

namespace kirari::app::play {

inline constexpr std::size_t kResumeEntries = 500;
// No resume if playback stopped before this time, or in the end part: a tenth of the duration, between
// kResumeTailMinUs and kResumeTailUs (an episode's ending and preview, 2 min 30); the episode is watched, the
// next opening starts from the beginning.
inline constexpr std::int64_t kResumeMinUs = 30'000'000;
inline constexpr std::int64_t kResumeTailMinUs = 30'000'000;
inline constexpr std::int64_t kResumeTailUs = 150'000'000;
// During playback, the position is kept at this pace (and at closing).
inline constexpr std::int64_t kResumeEveryUs = 15'000'000;

// Do two paths designate the same video? Absolute paths without . or .., compared like the kept positions
// (case ignored under Windows). A path that does not resolve is never the same.
bool same_video_file(const std::filesystem::path& a, const std::filesystem::path& b);

// The position to resume for this file, or nothing.
std::optional<std::int64_t> resume_position(const std::filesystem::path& store,
                                            const std::filesystem::path& file);

// A video as it is kept: absolute path without . or .., and size.
struct VideoIdentity {
  std::string path;
  std::uintmax_t size = 0;
};
// Asked to the video's disk; nothing for a file that is gone or a path a line cannot carry.
std::optional<VideoIdentity> video_identity(const std::filesystem::path& file);

// Keeps the position, or forgets the video if it is too close to the start or the end (playback that went to
// the end stops there), without touching the video's disk: a share that went silent would hold the settings,
// written on the same thread. duration_us: 0 if unknown. Refusal: writing impossible, memory present but
// unreadable, or lock held for more than 2 s by another player; the memory then stays as it is.
std::expected<void, Refusal> remember_position(const std::filesystem::path& store, const VideoIdentity& video,
                                               std::int64_t position_us, std::int64_t duration_us);

// The duration to keep a position with: the one the file announces (0: unknown), except once playback went to
// the end of what it holds (Session::played_out). A cut file ends far before: its last frame, kept as the
// point to resume at, would end every later opening at once.
constexpr std::int64_t resume_duration(std::int64_t position_us, std::int64_t announced_us, bool played_out) {
  return played_out ? position_us : announced_us;
}

// A video of the home screen's "Resume" list.
struct RecentVideo {
  std::filesystem::path file;
  std::int64_t position_us = 0;
  std::int64_t duration_us = 0;  // 0: unknown
};

// The videos to resume, the most recent first, at most count. Does not touch the videos themselves: a missing
// network or removable drive does not hold up the home screen; a vanished video says so when it is opened.
std::vector<RecentVideo> recent_videos(const std::filesystem::path& store, std::size_t count);

// Removes one video from the memory (its path as recent_videos returned it), or all of them.
std::expected<void, Refusal> forget_video(const std::filesystem::path& store,
                                          const std::filesystem::path& file);
std::expected<void, Refusal> forget_all_videos(const std::filesystem::path& store);

}  // namespace kirari::app::play
