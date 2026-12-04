// Une série demandée à AniList (graphql.anilist.co) par son titre : son nom, que montre Discord
// (discord_presence.h), et son identifiant MyAnimeList, la clé qu'AniSkip et AnimeThemes attendent
// (aniskip.h, animethemes.h). Seul le titre part sur le réseau.
#pragma once

#include <expected>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"

namespace kirari::app::play {

// Le corps JSON de la recherche AniList d'un anime par son titre.
std::string anilist_request(std::string_view search);
// Une série trouvée : son titre tel qu'AniList le montre (romaji, « Sousou no Frieren »), et son identifiant
// MyAnimeList quand elle en a un.
struct AniListSeries {
  std::string title;
  std::optional<int> mal_id;
  int id = 0;        // sur AniList : la clé du suivi (list_sync.h)
  int year = 0;      // l'année de diffusion ; 0 : inconnue
  int episodes = 0;  // 0 : inconnu (série en cours)
  bool operator==(const AniListSeries&) const = default;
};

// La série de la réponse d'AniList ; rien si la réponse n'en a pas (titre inconnu).
std::optional<AniListSeries> anilist_series(std::string_view answer);

// Les séries d'une recherche, la plus proche d'abord (au plus kCandidates) : de quoi choisir la bonne saison.
inline constexpr int kCandidates = 6;
std::string anilist_candidates_request(std::string_view search);
std::vector<AniListSeries> anilist_candidates(std::string_view answer);
std::expected<std::vector<AniListSeries>, Refusal> ask_candidates(std::string_view search,
                                                                  const std::stop_token& stop);

// La question elle-même : rien pour un titre inconnu ; un refus si l'on n'a pas pu demander (réseau absent,
// AniList en panne).
std::expected<std::optional<AniListSeries>, Refusal> ask_series(std::string_view search,
                                                                const std::stop_token& stop);

// Un 404 d'AniList, d'AniSkip ou d'AnimeThemes : « inconnu », pas une panne.
bool unknown_answer(const Refusal& refusal);

}  // namespace kirari::app::play
