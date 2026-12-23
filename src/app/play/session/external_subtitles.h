// The subtitles next to the video: "Épisode 01.fr.srt" or "Épisode 01.ass" for "Épisode 01.mkv", offered in
// the menu like the container's tracks.
#pragma once

#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace kirari::app::play {

struct ExternalSubtitle {
  std::filesystem::path path;
  std::string label;     // "External · French · Épisode 01.fr.srt"
  std::string language;  // the tag read in the name ("fr", "eng"); empty without a known language
  bool forced = false;   // "forced" in the name: signs and foreign lines only, never the dialogue track
  // What the name adds to the video's (".fr.forced"), without a word of the title; nothing: the file is not
  // named after the video.
  std::optional<std::string> tags = std::nullopt;
  std::string groups;  // its [ ] and ( ) tags that the video's name does not have (" [english]")
};

// What the choice of a dialogue track reads as the file's title (media::is_full_dialogue): what its name adds
// to the video's, whose words ("Song", "Sign") say nothing of the track; the whole name for the other files.
std::string choice_title(const ExternalSubtitle& subtitle);

// Menu index of the first external track: beyond any container stream.
inline constexpr int kExternalSubtitleBase = 100'000;
inline constexpr std::size_t kMaxExternalSubtitles = 16;

// .ass, .ssa, .srt and .vtt of `video`'s folder (and of its Subs/ folders) whose name starts with the
// video's, followed by nothing or a dot (".fr", ".eng.forced"), but not by what names another video (".5"
// after "Episode 01": the recap 01.5; ".v2", ".part2"); and any file of a Subs/<video name>/ folder. Only in
// a folder where no name matches as it is, names are compared without their [ ] and ( ) tags, episode numbers
// ("[05]", "(05)") kept. Sorted by wanted language (`wanted`, the most wanted first), then the dialogue
// before forced, signs, songs or SDH tracks, then by name, before being cut at kMaxExternalSubtitles; empty
// if the folder cannot be read.
std::vector<ExternalSubtitle> find_external_subtitles(const std::filesystem::path& video,
                                                      std::span<const std::string> wanted = {});

// ExternalSubtitle::tags of a file added by hand while `video` plays.
std::optional<std::string> tags_after_video(const std::filesystem::path& subtitles,
                                            const std::filesystem::path& video);

}  // namespace kirari::app::play
