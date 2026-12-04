// La série de la vidéo en cours, demandée à AniList une fois par fichier, en fond, et redemandée tant que la
// question échoue (réseau absent, AniList en panne) : après 30 s, 1 min, 2 min, puis toutes les 5 min. Un
// nouvel épisode redemande tout de suite. Pas de test du réseau à part : la question elle-même en tient lieu
// (un test réussirait quand AniList est en panne, ou l'inverse). La recherche des génériques en ligne
// (theme_finder.h) et Discord (discord_presence.h) la partagent : une question par épisode, et le réseau
// revenu en cours d'épisode profite aux deux.
#pragma once

#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <mutex>
#include <optional>
#include <stop_token>
#include <thread>

#include "app/play/session/anilist.h"
#include "app/play/session/episode_name.h"

namespace kirari::app::play {

// L'attente après failures questions échouées (1 : la première).
std::chrono::seconds series_retry_delay(int failures);

class SeriesLookup {
 public:
  explicit SeriesLookup(std::filesystem::path file);
  ~SeriesLookup();
  SeriesLookup(const SeriesLookup&) = delete;
  SeriesLookup& operator=(const SeriesLookup&) = delete;

  const std::filesystem::path& file() const { return file_; }
  // Le titre et l'épisode lus dans le nom, sans réseau ; rien sans numéro d'épisode (pas un anime, sans
  // doute).
  const std::optional<EpisodeName>& name() const { return name_; }
  // La série, une fois trouvée.
  std::optional<AniListSeries> series() const;
  // Attend la réponse : la série, ou rien pour un titre inconnu (ou aucun nom lu) ; rien aussi si stop est
  // demandé avant.
  std::optional<AniListSeries> wait(const std::stop_token& stop);
  // La même attente bornée à limit : rien (optionnel vide) si AniList n'a pas encore répondu, hors ligne
  // par exemple ; sinon la réponse, comme wait.
  std::optional<std::optional<AniListSeries>> wait_for(const std::stop_token& stop,
                                                       std::chrono::seconds limit);

 private:
  void run(const std::stop_token& stop);

  std::filesystem::path file_;
  std::optional<EpisodeName> name_;
  mutable std::mutex mutex_;
  std::condition_variable_any changed_;
  bool settled_ = false;  // trouvée, inconnue ou sans nom : plus rien ne viendra
  std::optional<AniListSeries> series_;
  std::jthread thread_;  // en dernier : arrêté et rejoint avant le reste
};

}  // namespace kirari::app::play
