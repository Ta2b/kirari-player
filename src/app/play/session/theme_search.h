// The opening and the ending of an episode without chapters, found by comparing its audio with that of a
// neighbouring episode of the folder (the method of Jellyfin's Intro Skipper plugin): the first six minutes
// of one against those of the other give the opening, the last five the ending (audio/common_passage.h).
// Nothing leaves the machine; only the audio is decoded, in the background.
#pragma once

#include <atomic>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <stop_token>

#include "app/play/session/chapters.h"
#include "audio/fingerprint.h"
#include "core/types.h"

namespace kirari::app::play {

inline constexpr std::int64_t kThemeHeadUs = 360'000'000;  // the opening is searched in the first 6 minutes
inline constexpr std::int64_t kThemeTailUs = 300'000'000;  // the ending in the last 5

// The fingerprint of the start and the end of an episode.
struct EpisodeAudio {
  audio::Fingerprint head;  // from 0
  audio::Fingerprint tail;  // from tail_from_us
  std::int64_t tail_from_us = 0;
  std::int64_t duration_us = 0;
};

// Decodes the first audio track of file (start and end) in mono 8 kHz and derives the fingerprints from it.
// late_frames: the count of skipped or missed playback frames (FrameStats); if it goes up, reading the file
// slows down for kSlowUs (audio_read.h). Refusal: unreadable file, no decodable audio, unknown duration,
// Cancelled.
std::expected<EpisodeAudio, Refusal> read_episode_audio(
    const std::filesystem::path& file, const std::stop_token& stop,
    const std::atomic<std::int64_t>* late_frames = nullptr);

// The start alone (tail empty, tail_from_us and duration_us set), then the end in the same EpisodeAudio: the
// comparison announces the opening before having read the ends. Same refusals as read_episode_audio.
std::expected<EpisodeAudio, Refusal> read_episode_head(
    const std::filesystem::path& file, const std::stop_token& stop,
    const std::atomic<std::int64_t>* late_frames = nullptr);
std::expected<void, Refusal> read_episode_tail(const std::filesystem::path& file, EpisodeAudio& episode,
                                               const std::stop_token& stop,
                                               const std::atomic<std::int64_t>* late_frames = nullptr);

struct ThemePair {
  EpisodeThemes first;
  EpisodeThemes second;
};

// The opening and the ending common to two episodes, for each of them; nothing found if stop is requested.
// compare_heads only fills the opening, compare_tails only the ending.
ThemePair compare_episodes(const EpisodeAudio& first, const EpisodeAudio& second,
                           const std::stop_token& stop = {});
void compare_heads(ThemePair& pair, const EpisodeAudio& first, const EpisodeAudio& second,
                   const std::stop_token& stop = {});
void compare_tails(ThemePair& pair, const EpisodeAudio& first, const EpisodeAudio& second,
                   const std::stop_token& stop = {});

// The fingerprint of the middle of the episode, between its start and its end: a first episode often plays
// its opening late, after a long introduction (Komi-san, episode 1: at 17 min 30). Empty for a short episode
// whose start and end touch. Same refusal as read_episode_audio.
std::expected<audio::Fingerprint, Refusal> read_episode_middle(
    const std::filesystem::path& file, const EpisodeAudio& episode, const std::stop_token& stop,
    const std::atomic<std::int64_t>* late_frames = nullptr);

// What first is still missing, searched in a middle: the start (for the opening) and the end (for the ending)
// of other found in middle, the middle of first (first_has_middle) or that of other. True if something was
// added.
bool complete_from_middle(ThemePair& pair, const EpisodeAudio& first, const EpisodeAudio& second,
                          const audio::Fingerprint& middle, bool middle_of_first,
                          const std::stop_token& stop = {});

// --- A single theme (animethemes.h) ---

inline constexpr std::int64_t kThemeAudioUs = 180'000'000;  // a long version of a theme fits in 3 min

// The fingerprint of a theme audio file, its first kThemeAudioUs seconds at most.
std::expected<audio::Fingerprint, Refusal> read_theme_audio(const std::filesystem::path& file,
                                                            const std::stop_token& stop);
// This theme found in the start (opening true) or the end of the episode; nothing if it is not there.
EpisodeThemes find_theme(const EpisodeAudio& episode, const audio::Fingerprint& theme, bool opening,
                         const std::stop_token& stop = {});

}  // namespace kirari::app::play
