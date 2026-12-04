// La recherche de l'opening et de l'ending de la vidéo en cours, en fond : la mémoire d'abord
// (theme_cache.h), sinon la comparaison avec un épisode voisin du dossier (theme_search.h), dont le résultat
// est gardé pour les deux épisodes. La lecture continue pendant ce temps ; les chapitres arrivent quand la
// recherche répond (une à quelques secondes de décodage audio).
#pragma once

#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include "app/play/session/chapters.h"

namespace kirari::app::play {

class ThemeFinder {
 public:
  // neighbour : l'épisode suivant du dossier, sinon le précédent ; rien : seule la mémoire peut répondre.
  ThemeFinder(std::filesystem::path file, std::optional<std::filesystem::path> neighbour,
              std::filesystem::path store);
  ~ThemeFinder();
  ThemeFinder(const ThemeFinder&) = delete;
  ThemeFinder& operator=(const ThemeFinder&) = delete;

  const std::filesystem::path& file() const { return file_; }
  // Le résultat, dès qu'il est là (rien avant, ou si rien n'a pu être cherché).
  std::optional<EpisodeThemes> result();

 private:
  void run(const std::stop_token& stop, std::optional<std::filesystem::path> neighbour);

  std::filesystem::path file_;
  std::filesystem::path store_;
  std::mutex mutex_;
  std::optional<EpisodeThemes> found_;
  std::jthread thread_;
};

}  // namespace kirari::app::play
