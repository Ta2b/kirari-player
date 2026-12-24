// Track choice when opening a file, by language priority.
#pragma once

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "media/track.h"

namespace kirari::media {

// A preset: the audio and subtitles wanted together. Empty audio: the track the file prefers (its language
// does not count); empty subtitles: no subtitles. The audio language "original": the track the file marks as
// the content's original language (Matroska's FlagOriginal flag), whatever its language; no track marked, the
// preset does not apply.
inline constexpr std::string_view kOriginalAudio = "original";

struct LanguagePreset {
  std::string audio;
  std::string subtitles;
  friend bool operator==(const LanguagePreset&, const LanguagePreset&) = default;
};

// Wanted languages, from most to least wanted: "jpn", "ja", "en-US"… presets: audio + subtitle pairs, from
// preferred to least preferred; the first whose audio AND subtitles exist in the file is taken as is (without
// subtitles if its rank says so). If none is whole, we fall back on the lists below, completed with the
// presets' languages, track by track.
struct LanguagePriorities {
  std::vector<std::string> audio;
  std::vector<std::string> subtitles;
  std::vector<LanguagePreset> presets;
};

// Chosen stream indices; std::nullopt: no track of this type.
struct TrackChoice {
  std::optional<int> video;
  std::optional<int> audio;
  std::optional<int> subtitle;
};

// The subtitle module can read this codec (ASS, SSA, SubRip, text, mov_text, WebVTT). An unknown codec
// (empty) counts as readable. Unreadable tracks are never chosen automatically.
bool subtitle_readable(std::string_view codec);
// Image subtitles (PGS, VobSub, DVB): not read, reported at opening.
bool subtitle_image(std::string_view codec);

// The player has a decoder for this audio track. Without codec parameters it counts as readable.
bool audio_readable(const TrackInfo& track);

// A subtitle track of dialogue, by its title: neither signs, songs, commentary nor for the hard of hearing,
// unless it also calls itself complete ("Full Subtitles (Dialogue + Signs)"). Never one the container flags
// as a commentary.
bool is_full_dialogue(const TrackInfo& track);

// The video track of the file: the default one, otherwise the largest, otherwise the first, never a cover
// image. The thumbnails and the shot analysis open the file on their own, and must read the track that is
// played.
std::optional<int> played_video(std::span<const TrackInfo> tracks);

// The tracks the sound and the subtitles are chosen among: without those nothing here reads, then without
// those of another broadcast program than played_video's (another channel, or this one's mobile version),
// each time as long as one of the kind is left. Sound from elsewhere is worth more than silence, and a file
// that has nothing else says at its opening what is missing. A track no program names stays.
std::vector<TrackInfo> tracks_to_choose(std::span<const TrackInfo> tracks);

// Among tracks_to_choose, and video: played_video. A track's language: its tag, otherwise the one its title
// names (track_language.h). Audio: best language, then default flag, then file order. Subtitles: best
// language, preferring a dialogue track (neither "Signs & Songs", nor commentary, nor SDH), then a complete
// track over a forced one; without a wanted language, the forced track in the audio's language, otherwise the
// default track, otherwise none. Tracks the subtitle module cannot read (PGS, VobSub…) are never chosen.
TrackChoice choose_tracks(std::span<const TrackInfo> all, const LanguagePriorities& priorities);

}  // namespace kirari::media
