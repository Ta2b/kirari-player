// Général > En ligne : tout ce qui passe par Internet ou se montre ailleurs, réuni en un onglet et désactivé
// par défaut. Les listes d'AniList et de MyAnimeList avancées à chaque épisode vu (list_tracker.h) : la
// connexion de chaque compte (list_login_job.h) vient avant sa case, la page d'autorisation s'ouvre dans le
// navigateur, puis le jeton se colle (AniList) ou le retour vient seul (MyAnimeList) ; en lecture, la série
// retenue pour le dossier et « Change ». Puis les génériques cherchés en ligne et l'activité Discord.
#pragma once

#include <array>
#include <filesystem>
#include <memory>

#include "app/play/session/list_login_job.h"
#include "app/play/session/list_tracker.h"
#include "app/play/settings/settings.h"

namespace kirari::app::play {

struct ListsNote {
  std::unique_ptr<ListLoginJob> job;  // créé à la première vue de la section
  std::array<char, 2048> anilist_pasted{};
  std::array<char, 2048> mal_pasted{};
  bool anilist_opened = false;  // la page d'AniList ouverte : le champ du jeton paraît
  int seen_serial = 0;          // les connexions déjà dites au suivi (ListTracker::accounts_changed)
};

void online_page(PlaySettings& d, ListsNote& lists, ListTracker* tracker,
                 const std::filesystem::path& settings_dir);

}  // namespace kirari::app::play
