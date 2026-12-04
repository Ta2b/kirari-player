// La connexion d'un compte AniList ou MyAnimeList depuis le menu (Général > Application > Avancé, listes
// d'anime), en fond pour que le menu reste fluide : le jeton collé se vérifie (AniList), ou le retour de la
// page d'autorisation s'attend sur 127.0.0.1 et s'échange contre un jeton (MyAnimeList, list_login.h). Le
// compte trouvé est gardé dans list-accounts.tsv (list_accounts.h). Une connexion à la fois.
#pragma once

#include <expected>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <thread>

#include "app/play/session/list_accounts.h"
#include "app/play/session/list_login.h"

namespace kirari::app::play {

struct ListLoginState {
  std::optional<ListService> busy;  // une connexion en cours
  bool waiting_browser = false;     // MyAnimeList : le retour de la page n'est pas encore venu
  std::optional<ListService> failed;
  std::string error;  // la dernière connexion refusée, lisible
  int serial = 0;     // compte les connexions et déconnexions abouties : de quoi relire les comptes
};

class ListLoginJob {
 public:
  explicit ListLoginJob(std::filesystem::path settings_dir);
  ~ListLoginJob();
  ListLoginJob(const ListLoginJob&) = delete;
  ListLoginJob& operator=(const ListLoginJob&) = delete;

  // AniList : le jeton (ou l'adresse) collé depuis la page que le menu a ouverte (anilist_login_url).
  void paste_anilist(std::string pasted);
  // MyAnimeList : l'attente du retour commence ; l'adresse à ouvrir dans le navigateur.
  std::string start_mal();
  // MyAnimeList : l'adresse de la page d'erreur, si le retour n'a pas pu venir (port pris).
  void paste_mal(std::string pasted);
  void cancel();
  void disconnect(ListService service);

  ListLoginState state() const;
  ListAccounts accounts() const;

 private:
  // browser : l'attente du retour de MyAnimeList, que paste_mal arrête.
  void launch(ListService service, std::function<void(const std::stop_token&)> work,
              std::optional<std::stop_source> browser = std::nullopt);
  void finish(ListService service, std::expected<ListAccount, Refusal> found);

  std::filesystem::path settings_dir_;
  std::filesystem::path accounts_file_;
  mutable std::mutex mutex_;
  ListLoginState state_;
  ListAccounts accounts_;
  std::optional<MalLogin> mal_;
  std::optional<std::string> mal_pasted_;
  std::stop_source browser_wait_;  // arrêté par paste_mal : l'adresse collée prend la place du retour
  std::jthread thread_;            // en dernier : arrêté et rejoint avant le reste
};

}  // namespace kirari::app::play
