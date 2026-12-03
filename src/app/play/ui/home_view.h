// L'image de l'écran d'accueil (home_screen.h) : « Ouvrir une vidéo », l'invite à glisser un
// fichier sur la fenêtre, pourquoi la vidéo précédente n'a pas pu être lue, et la liste « Reprendre »
// (recent_list.h). Le menu des
// paramètres se dessine à côté (PlayerUi::home).
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "app/play/ui/recent_list.h"

struct ImTextureData;

namespace kirari::app::play {

struct HomeView {
  std::string problem;                       // la vidéo choisie ne se lit pas : pourquoi ; vide sinon
  bool dialog_open = false;                  // la boîte « Ouvrir une vidéo » est à l'écran
  bool open_file = false;                    // rendu : « Ouvrir une vidéo » cliqué
  bool show_settings = false;                // rendu : « Paramètres » cliqué (menu fermé)
  std::vector<RecentRow> recent;             // « Reprendre », vide si la mémoire de reprise est éteinte
  std::optional<std::size_t> open_recent;    // rendu : une ligne de « Reprendre » cliquée
  std::optional<std::size_t> forget_recent;  // rendu : son × cliqué
  bool forget_all = false;                   // rendu : « Effacer l'historique » confirmé
  bool confirm_forget_all = false;           // « Effacer l'historique » attend sa confirmation
};

// Le menu des paramètres ouvert, de son bord gauche à son bord droit, en pixels de la fenêtre.
struct PanelSpan {
  float left = 0.0F;
  float right = 0.0F;
};

// Dans le cadre ImGui en cours ; au milieu de la plus grande place que le menu laisse à côté de lui s'il est
// ouvert (il se déplace), sinon de la fenêtre.
// logo : la texture du logo, nulle s'il ne s'est pas décodé (le titre reste seul).
void draw_home(HomeView& view, float scale, std::optional<PanelSpan> settings, ImTextureData* logo);

}  // namespace kirari::app::play
