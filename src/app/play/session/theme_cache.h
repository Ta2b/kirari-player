// L'opening et l'ending trouvés par comparaison d'épisodes (theme_search.h), gardés pour ne pas réécouter
// les épisodes à chaque ouverture : themes.tsv, à côté de play.toml, une ligne par vidéo (taille, opening,
// ending en microsecondes, -1 pour rien, puis le chemin absolu). Une recherche qui n'a rien trouvé est gardée
// aussi. Une vidéo remplacée (autre taille) est cherchée de nouveau ; au-delà de kThemeEntries, les plus
// anciennes sont oubliées.
#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <optional>

#include "app/play/session/chapters.h"
#include "core/types.h"

namespace kirari::app::play {

inline constexpr std::size_t kThemeEntries = 2000;

// Ce qui est gardé pour ce fichier, ou rien s'il n'a jamais été cherché.
std::optional<EpisodeThemes> cached_themes(const std::filesystem::path& store,
                                           const std::filesystem::path& file);

// La même chose, avec finished faux pour une recherche interrompue (la vidéo fermée avant la fin) : ses
// manques restent à chercher.
struct CachedThemes {
  EpisodeThemes themes;
  bool finished = true;
};
std::optional<CachedThemes> cached_search(const std::filesystem::path& store,
                                          const std::filesystem::path& file);

// Garde le résultat d'une recherche pour ce fichier (il remplace le précédent) ; finished faux : une
// recherche pas encore finie, ce qui manque sera cherché à la prochaine ouverture.
std::expected<void, Refusal> remember_themes(const std::filesystem::path& store,
                                             const std::filesystem::path& file, const EpisodeThemes& themes,
                                             bool finished = true);

// Garde pour l'épisode voisin ce que la comparaison lui a trouvé, seulement si l'opening et l'ending y sont :
// une entrée vide ou partielle l'empêcherait de se comparer à son autre voisin.
std::expected<void, Refusal> remember_neighbour_themes(const std::filesystem::path& store,
                                                       const std::filesystem::path& neighbour,
                                                       const EpisodeThemes& themes);

}  // namespace kirari::app::play
