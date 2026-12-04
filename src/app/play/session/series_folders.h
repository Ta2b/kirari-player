// La série confirmée pour un dossier (lot 9, suivi AniList et MyAnimeList) : les saisons sont souvent mal
// notées dans les noms de fichiers, alors la série trouvée se confirme une fois par dossier, puis elle est
// retenue. series.tsv, à côté de play.toml : une ligne par dossier (suivi ou non, numéro AniList, numéro
// MyAnimeList ou -1, nombre d'épisodes ou 0, titre, chemin absolu du dossier). « Pas ce dossier » est
// retenu aussi : la question ne revient pas.
#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>

#include "core/types.h"

namespace kirari::app::play {

inline constexpr std::size_t kFolderEntries = 2000;

struct FolderSeries {
  bool track = true;  // faux : « ne pas suivre ce dossier »
  int anilist_id = 0;
  std::optional<int> mal_id;
  int episodes = 0;
  std::string title;
  bool operator==(const FolderSeries&) const = default;
};

// Ce qui a été répondu pour ce dossier, ou rien s'il n'a jamais été demandé.
std::optional<FolderSeries> folder_series(const std::filesystem::path& store,
                                          const std::filesystem::path& folder);

// Retient la réponse pour ce dossier (elle remplace la précédente).
std::expected<void, Refusal> remember_folder_series(const std::filesystem::path& store,
                                                    const std::filesystem::path& folder,
                                                    const FolderSeries& series);

}  // namespace kirari::app::play
