// The opening and the ending of an episode found through AnimeThemes (a database of anime themes), optional
// and off by default: the series is looked up by its MyAnimeList identifier (anilist.h) on the GraphQL API
// (graphql.animethemes.moe), the audio of its opening and its ending is downloaded (a few MB,
// a.animethemes.moe), then found in the episode's sound by the same fingerprint as the episode comparison
// (theme_search.h). Only the series identifier goes over the network.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/session/chapters.h"
#include "app/play/session/theme_search.h"
#include "core/types.h"

namespace kirari::app::play {

// Beyond this, it is not a theme's audio (90 s of Ogg Vorbis weigh 2 to 3 MB).
inline constexpr std::int64_t kThemeAudioBytes = std::int64_t{12} << 20;

// --- Questions and answers (without network) ---

// The JSON body of the GraphQL question: the themes of the anime with MyAnimeList identifier mal_id.
std::string animethemes_query(int mal_id);

struct ThemeAudio {
  bool opening = true;   // OP, otherwise ED
  std::string episodes;  // "1-12", "2, 4-6", empty: the whole series
  std::string link;      // https://a.animethemes.moe/….ogg
  bool operator==(const ThemeAudio&) const = default;
};

// The opening and ending audios of the answer, in its order.
std::vector<ThemeAudio> animethemes_audio(std::string_view answer);
// "1-12", "2, 4-6", "13-", empty: is the episode in it?
bool covers_episode(std::string_view episodes, int episode);
// The openings (opening true) or the endings to look for in this episode, in the order of the answer: those
// that cover it, each audio once. Several can: an ending of the series and the one of a single episode. A few
// at most, each is a download of a few MB.
inline constexpr std::size_t kThemesTried = 3;
std::vector<ThemeAudio> themes_for(const std::vector<ThemeAudio>& themes, bool opening, int episode);

// --- Network ---

// Where a theme plays in the episode: nothing when it does not, refused when its audio gets no answer.
using ThemeListener =
    std::function<std::expected<std::optional<ThemeRange>, Refusal>(const ThemeAudio& theme)>;

struct HeardThemes {
  EpisodeThemes themes;
  // Not found, for want of an answer to one of their audios: to ask again later, unlike the others.
  MissingThemes left{.opening = false, .ending = false};
  std::optional<Refusal> refused;  // why, when some are left
};
// The wanted themes among those of the series.
HeardThemes hear_themes(const std::vector<ThemeAudio>& themes, int episode, MissingThemes wanted,
                        const ThemeListener& listen);

// The wanted themes found in the sound of the episode (mine); work: a folder to put the audios in while
// reading them. An unknown series has none.
HeardThemes ask_animethemes(int mal_id, int episode, MissingThemes wanted, const EpisodeAudio& mine,
                            const std::filesystem::path& work, const std::stop_token& stop);

}  // namespace kirari::app::play
