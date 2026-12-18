// The opening and the ending of an episode requested from AniSkip (api.aniskip.com/v2, a community database
// of ranges to skip), optional and off by default: the series' MyAnimeList identifier (anilist.h), the
// episode number (episode_name.h) and its length go to AniSkip, nothing else.
//
// AniSkip's ranges hold for one version of the episode: measured on Frieren 1, three requested lengths (1420,
// 1510, 1560 s) return three different openings (34, 117 and 3 s). A range is only kept if its episode length
// is within kAniSkipLengthSlackS of ours.
#pragma once

#include <cstdint>
#include <expected>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>

#include "app/play/session/chapters.h"
#include "core/types.h"

namespace kirari::app::play {

inline constexpr double kAniSkipLengthSlackS = 3.0;

// --- Questions and answers (without network) ---

std::string aniskip_url(int mal_id, int episode, double length_s);
// The ranges of AniSkip's answer for an episode of length_s seconds: "op" (otherwise "mixed-op") for the
// opening, "ed" (otherwise "mixed-ed") for the ending; a range from another version is set aside.
EpisodeThemes aniskip_themes(std::string_view answer, double length_s);

// --- Network ---

// The question (a few seconds at most). An unknown episode returns empty themes; a refusal says why the
// question could not be asked (no connection, no curl…).
std::expected<EpisodeThemes, Refusal> ask_aniskip(int mal_id, int episode, std::int64_t duration_us,
                                                  const std::stop_token& stop);

}  // namespace kirari::app::play
