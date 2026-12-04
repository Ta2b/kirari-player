// La progression envoyée aux listes d'AniList et de MyAnimeList (lot 9, réglages désactivés par défaut) : un
// épisode compte pour vu à 85 % de sa durée (le générique de fin et l'aperçu restent après), une fois par
// épisode. La liste n'avance que vers l'avant : un épisode revu ne fait pas reculer une série déjà plus loin.
// Ici les règles et les messages, sans réseau ; la série vient du dossier confirmé (series_folders.h).
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace kirari::app::play {

inline constexpr double kWatchedShare = 0.85;

// L'épisode est vu à cette position (durée inconnue : jamais).
bool episode_watched(std::int64_t position_us, std::int64_t duration_us);

struct ListUpdate {
  int progress = 0;        // épisodes vus
  bool completed = false;  // le dernier épisode de la série : la série passe en « terminée »
  bool operator==(const ListUpdate&) const = default;
};

// Ce qu'il faut écrire après avoir vu episode, la liste étant à current ; rien si elle est déjà aussi loin.
// episodes : le nombre d'épisodes de la série (0 : inconnu, jamais « terminée »).
std::optional<ListUpdate> list_update(int episode, int current, int episodes);

// --- AniList (GraphQL, jeton de l'utilisateur) ---

// La progression de l'utilisateur sur cette série ; rien dans la réponse : pas encore dans sa liste (0).
std::string anilist_progress_request(int media_id);
int anilist_progress(std::string_view answer);
std::string anilist_save_request(int media_id, const ListUpdate& update);

// --- MyAnimeList (API v2, jeton de l'utilisateur) ---

// Le corps du PATCH /v2/anime/{id}/my_list_status, en application/x-www-form-urlencoded.
std::string mal_status_body(const ListUpdate& update);
// num_watched_episodes de la réponse de GET /v2/anime/{id}?fields=my_list_status ; 0 sans entrée.
int mal_progress(std::string_view answer);

}  // namespace kirari::app::play
