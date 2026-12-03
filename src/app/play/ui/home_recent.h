// La liste « Reprendre » dans la boucle de l'accueil (home_screen.cpp) : la mémoire de reprise lue à
// l'ouverture, puis ce que l'image dessinée a demandé (ouvrir, retirer, tout effacer).
#pragma once

#include <filesystem>
#include <optional>

#include "app/play/ui/home_view.h"

namespace kirari::app::play {

struct HomeScreen;
struct HomeState;

// La mémoire de reprise vue par l'accueil ; éteinte par --no-resume ou settings.toml, la liste aussi.
struct RecentStore {
  std::filesystem::path file;  // resume.tsv
  bool on = false;
  void load(HomeView& view) const;
};

// La mémoire de reprise de l'accueil (resume.tsv à côté de play.toml), et la liste de view remplie depuis
// elle.
RecentStore recent_store(const HomeScreen& h, const HomeState& st, HomeView& view);

// La vidéo d'une ligne cliquée ; un retrait ou l'effacement demandé change la mémoire et la liste. Un fichier
// absent ne s'ouvre pas : l'accueil le dit, et la ligne reste à retirer d'un clic. Lit le disque seulement
// pour la ligne cliquée.
std::optional<std::filesystem::path> recent_actions(HomeView& view, const RecentStore& store);

}  // namespace kirari::app::play
