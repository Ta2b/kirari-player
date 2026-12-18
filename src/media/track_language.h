// A track's language when the container does not give it: many anime files leave the tag empty (or "und") and
// name the language in the track's title ("VOSTFR", "Japanese", "日本語").
#pragma once

#include <string>
#include <string_view>

#include "media/track.h"

namespace kirari::media {

// The language a track title names, in ISO 639-2/B ("fre", "jpn"); empty if none. Several languages named:
// the title's first ("Japanese [English subs]": "jpn"). Ambiguous two-letter words ("en", "de", "it") do not
// count.
std::string_view language_from_title(std::string_view title);
// The same title read for an audio track: "VOSTFR", "VOSTA", "VO" mean the original version there and name no
// language ("VOSTFR Japonais": "jpn"; "VOSTFR" alone: empty).
std::string_view audio_language_from_title(std::string_view title);

// The track's tag; empty, "und", "mul" or "zxx": the language of its title, read according to the track type.
std::string track_language(const TrackInfo& track);

}  // namespace kirari::media
