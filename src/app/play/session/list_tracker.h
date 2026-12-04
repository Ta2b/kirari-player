// Le suivi des listes pendant la lecture (lot 9, AniList et MyAnimeList, désactivé par défaut) : la série du
// dossier se confirme une fois (la carte en haut à gauche, series_card.h, montre la question), puis chaque
// épisode vu à 85 % avance la liste des comptes connectés (list_accounts.h), en fond. La liste n'avance que
// vers l'avant (list_sync.h). Un envoi échoué (réseau absent) se retente comme la recherche de la série
// (series_retry_delay) ; un jeton refusé ne se retente pas, le compte est à reconnecter dans le menu.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <optional>
#include <stop_token>
#include <thread>
#include <vector>

#include "app/play/session/anilist.h"
#include "app/play/session/episode_name.h"
#include "app/play/session/list_accounts.h"
#include "app/play/session/series_folders.h"

namespace kirari::app::play {

// Ce que le lecteur voit à ce tour.
struct ListWatch {
  std::filesystem::path file;
  std::optional<EpisodeName> name;  // rien : pas un épisode (pas de suivi)
  std::int64_t position_us = 0;
  std::int64_t duration_us = 0;
  bool anilist = false;  // les réglages
  bool mal = false;
};

// La série d'un dossier à confirmer : les candidates d'AniList, la plus proche d'abord.
struct SeriesQuestion {
  std::filesystem::path folder;
  std::vector<AniListSeries> candidates;
  bool operator==(const SeriesQuestion&) const = default;
};

// Une liste avancée, ou un jeton refusé (le compte à reconnecter), pour l'annonce à l'écran.
struct ListSent {
  ListService service = ListService::AniList;
  int progress = 0;
  bool completed = false;
  bool signed_out = false;
};

class ListTracker {
 public:
  explicit ListTracker(std::filesystem::path settings_dir);
  ~ListTracker();
  ListTracker(const ListTracker&) = delete;
  ListTracker& operator=(const ListTracker&) = delete;

  // Le tour du lecteur : rapide, les fichiers et le réseau sont lus par le fil.
  void follow(const ListWatch& watch);
  // La question de la carte, tant que le dossier n'a pas de réponse.
  std::optional<SeriesQuestion> question() const;
  // La réponse de la carte : la série choisie, ou rien pour « pas ce dossier » (retenu aussi).
  void answer(const std::filesystem::path& folder, const std::optional<AniListSeries>& chosen);
  // La série retenue pour le dossier en cours, pour le menu ; « Changer » l'oublie et la carte revient.
  std::optional<FolderSeries> folder_series() const;
  void forget_folder();
  // Un compte vient d'être connecté ou déconnecté (menu) : le dossier se relit avec.
  void accounts_changed();
  // Les listes avancées depuis le dernier appel.
  std::vector<ListSent> take_sent();

 private:
  void run(const std::stop_token& stop);
  void settle_folder(const std::stop_token& stop, std::unique_lock<std::mutex>& lock);
  void send(const std::stop_token& stop, std::unique_lock<std::mutex>& lock);

  std::filesystem::path accounts_file_;
  std::filesystem::path folders_file_;
  std::filesystem::path private_dir_;

  mutable std::mutex mutex_;
  std::condition_variable_any changed_;
  ListWatch watch_;
  bool folder_due_ = false;  // le dossier a changé : sa réponse à relire, ses candidates à demander
  bool folder_known_ = false;
  bool reask_ = false;  // « Changer » : la réponse retenue est ignorée, la question revient
  std::optional<FolderSeries> folder_;
  std::optional<SeriesQuestion> question_;
  std::filesystem::path sent_file_;  // l'épisode déjà envoyé
  bool send_due_ = false;
  int failures_ = 0;
  std::chrono::steady_clock::time_point retry_at_{};
  std::vector<ListSent> sent_;
  std::jthread thread_;  // en dernier : arrêté et rejoint avant le reste
};

}  // namespace kirari::app::play
