// The audio and subtitle tracks that can be chosen during playback, as the bar shows them: a readable label
// (language, title) and the chosen track.
#pragma once

#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "media/track.h"

namespace kirari::app::play {

struct TrackEntry {
  int index = -1;       // stream index in the container
  std::string label;    // "French · CR_French"
  bool styled = false;  // ASS or SSA subtitles, which carry their own look
};

struct TrackMenu {
  std::vector<TrackEntry> audio;
  std::vector<TrackEntry> subtitles;
  std::optional<int> audio_selected;     // stream index
  std::optional<int> subtitle_selected;  // nothing: subtitles off
  std::filesystem::path subtitle_file;   // the chosen subtitles, when it is an external file
};

// A language the interface names. code: ISO 639-2/B, the form of media::canonical_language.
struct Language {
  std::string_view code;
  const char* name;   // English key of i18n::tr
  bool menu = false;  // offered in the preferred language menus (Languages tab)
};

// The name of a container language ("jpn", "fr", "en-US") in the interface's language; the tag as it is if it
// is unknown, empty if it is missing or undetermined ("und").
std::string language_name(std::string_view tag);
// The languages of the preferred language menus, in their order.
std::span<const Language> menu_languages();
// Same primary language, whatever the form: "fra", "fr-CA" and "FRE" are equal.
bool same_language(std::string_view a, std::string_view b);

// "Language · title", without repeating the language if the title already contains it; the codec for a
// subtitle that is not ASS; "Track N" without a language or a title.
std::string track_label(const media::TrackInfo& track);

// The next subtitle track in the menu, then none, then the first one (j key).
std::optional<int> next_subtitle(const TrackMenu& menu);
// The next audio track, looping (a key); nothing without an audio track.
std::optional<int> next_audio(const TrackMenu& menu);

// A track chosen by hand, kept by what the next episode has in common with this one: the language, the title
// and the forced flag. The stream number changes from one release to the next: it only settles a tie.
struct TrackLike {
  std::string language;  // container tag; empty: the track says nothing about it
  std::string title;
  bool forced = false;
  int index = -1;
};

// The tracks chosen by hand during the session: they hold for the following videos as long as a track of the
// same language exists, before the language presets, and in the picture's broadcast program if the file has
// several (media::tracks_to_choose). subtitles: nothing = no choice; nullopt inside = turned
// off (j key or menu), which holds for any video.
struct ManualTracks {
  std::optional<TrackLike> audio;
  std::optional<std::optional<TrackLike>> subtitles;
};

// The kept choice of a track; nothing if it does not say its language (nothing to recognise elsewhere).
std::optional<TrackLike> track_like(const media::TrackInfo& track);
// In tracks, the track of this type that resembles wanted, among those of its language that can be read: the
// same title, then the same forced flag. Tracks that nothing tells apart: the one at the same place, then
// fallback, then the first. Nothing if none has this language.
std::optional<int> matching_track(std::span<const media::TrackInfo> tracks, media::TrackKind kind,
                                  const TrackLike& wanted, std::optional<int> fallback);

}  // namespace kirari::app::play
