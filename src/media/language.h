// Match between a track's language tag and a priority list.
#pragma once

#include <span>
#include <string>
#include <string_view>

namespace kirari::media {

// Score of the tag `tag` ("jpn", "ja", "en-US") against the priorities, from most to least wanted. 0: no
// match. The higher the score, the better the match: each rank in the list costs 1, each subtag of the track
// that differs or was not requested costs 1000. ISO 639-1, 639-2/B and 639-2/T are equivalent ("fr", "fre",
// "fra").
int language_score(std::span<const std::string> priorities, std::string_view tag);

// Canonical ISO 639-2/B form of a primary language ("ja" → "jpn", "fra" → "fre"); an unknown tag comes back
// as is.
std::string_view canonical_language(std::string_view primary);

}  // namespace kirari::media
