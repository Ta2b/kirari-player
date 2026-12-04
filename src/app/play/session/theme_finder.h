// La recherche de l'opening et de l'ending de la vidéo en cours, en fond : la mémoire d'abord
// (theme_cache.h), puis AniSkip si l'option le veut (aniskip.h : une requête, une seconde), puis la
// comparaison avec un épisode voisin du dossier (theme_search.h), dont le résultat est gardé pour les deux
// épisodes ; ce qui manque encore est demandé à AnimeThemes si l'option le veut (animethemes.h). La lecture
// continue pendant ce temps ; les chapitres arrivent quand la recherche répond (une à quelques secondes de
// décodage audio).
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include "app/play/session/chapters.h"
#include "app/play/session/series_lookup.h"
#include "app/play/session/theme_search.h"

namespace kirari::app::play {

// Les façons de chercher que les réglages permettent ; la mémoire répond toujours.
struct ThemeSources {
  bool compare = true;       // skip_button : la comparaison d'épisodes
  bool aniskip = false;      // online_themes
  bool animethemes = false;  // animethemes
  friend bool operator==(const ThemeSources&, const ThemeSources&) = default;
};

class ThemeFinder {
 public:
  // neighbour : l'épisode suivant du dossier, sinon le précédent ; duration_us : celle de la vidéo (0 :
  // inconnue, AniSkip n'est pas demandé) ; series : la série du fichier (series_lookup.h), qu'AniSkip et
  // AnimeThemes attendent, même longtemps si le réseau manque ; nulle sans eux.
  ThemeFinder(std::filesystem::path file, std::optional<std::filesystem::path> neighbour,
              std::filesystem::path store, ThemeSources sources, std::int64_t duration_us,
              std::shared_ptr<SeriesLookup> series);
  ~ThemeFinder();
  ThemeFinder(const ThemeFinder&) = delete;
  ThemeFinder& operator=(const ThemeFinder&) = delete;

  const std::filesystem::path& file() const { return file_; }
  const ThemeSources& sources() const { return sources_; }
  // Le résultat, dès qu'il est là (rien avant, ou si rien n'a pu être cherché).
  std::optional<EpisodeThemes> result();
  // Le compte des images sautées ou manquées de la lecture (FrameStats) : s'il monte, la lecture des
  // épisodes se met en pause (read_episode_audio).
  void follow_playback(std::int64_t late_frames) {
    late_frames_.store(late_frames, std::memory_order_relaxed);
  }

 private:
  void run(const std::stop_token& stop, std::optional<std::filesystem::path> neighbour);
  // known : ce qu'AniSkip a déjà donné, gardé dans ce qui est dit pendant la comparaison.
  std::optional<EpisodeThemes> compare(const std::stop_token& stop, const std::filesystem::path& neighbour,
                                       const EpisodeThemes& known);
  // Ce qui est déjà trouvé, rendu par result() avant la fin de la recherche ; keep : gardé aussi dans le
  // magasin, pour une vidéo rouverte, avec finished faux tant que la recherche n'est pas finie.
  void publish(const EpisodeThemes& themes, bool keep, bool finished = false);
  // Comble l'opening ou l'ending absent de themes par AniSkip (une fois), puis AnimeThemes si animethemes ;
  // vrai s'il en a ajouté un. patience : l'attente de la série (AniList), sans limite si vide.
  bool complete_online(const std::stop_token& stop, EpisodeThemes& themes, bool animethemes,
                       std::optional<std::chrono::milliseconds> patience);
  bool ask_aniskip_first(const std::stop_token& stop, std::optional<EpisodeThemes>& themes);
  bool compare_missing(const std::stop_token& stop, const std::filesystem::path& neighbour,
                       std::optional<EpisodeThemes>& themes);
  bool complete_from_aniskip(const std::stop_token& stop, const EpisodeName& name, int mal_id,
                             EpisodeThemes& themes);
  bool complete_from_animethemes(const std::stop_token& stop, int mal_id, int episode, EpisodeThemes& themes);

  std::filesystem::path file_;
  std::filesystem::path store_;
  ThemeSources sources_;
  std::int64_t duration_us_ = 0;
  std::shared_ptr<SeriesLookup> series_;
  std::optional<EpisodeAudio> mine_;  // le son de l'épisode, une fois lu
  bool aniskip_asked_ = false;
  std::mutex mutex_;
  std::optional<EpisodeThemes> found_;
  std::atomic<std::int64_t> late_frames_{0};
  // Chaque boucle longue de la recherche regarde l'arrêt : le destructeur, sur le thread de lecture, le
  // demande et le rejoint sans attendre.
  std::jthread thread_;
};

}  // namespace kirari::app::play
