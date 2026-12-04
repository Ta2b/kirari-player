// L'identifiant MyAnimeList d'une série, demandé à AniList (graphql.anilist.co) par son titre : la clé
// qu'AniSkip et AnimeThemes attendent (aniskip.h, animethemes.h). Seul le titre part sur le réseau.
#pragma once

#include <expected>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>

#include "core/types.h"

namespace kirari::app::play {

// Le corps JSON de la recherche AniList d'un anime par son titre.
std::string anilist_request(std::string_view search);
// L'identifiant MyAnimeList de la réponse d'AniList ; rien si l'anime n'y a pas d'identifiant.
std::optional<int> anilist_mal_id(std::string_view answer);

// La question elle-même : rien pour un titre inconnu ; un refus si l'on n'a pas pu demander.
std::expected<std::optional<int>, Refusal> ask_mal_id(std::string_view search, const std::stop_token& stop);

// Un 404 d'AniList, d'AniSkip ou d'AnimeThemes : « inconnu », pas une panne.
bool unknown_answer(const Refusal& refusal);

}  // namespace kirari::app::play
