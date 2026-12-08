// Couleurs et icônes de la barre de lecture (controls_draw.cpp), dessinées au trait avec Dear
// ImGui : aucune police d'icônes ni image à charger.
#pragma once

#include <imgui.h>

namespace kirari::app::play::icons {

// Couleurs sRGB : blanc pour le texte et les icônes, un bleu clair pour la progression.
ImU32 white(float a);
ImU32 black(float a);
ImU32 accent(float a);

// Ce que les dessins partagent : la liste, l'échelle, l'opacité de la barre.
struct Pen {
  ImDrawList* list = nullptr;
  float scale = 1.0F;
  float opacity = 1.0F;
};

// Chaque icône est centrée sur c, dans un carré de côté size.
void icon_play(const Pen& pen, ImVec2 c, float size);
void icon_pause(const Pen& pen, ImVec2 c, float size);
// Entre les deux : shape 0 la lecture, 1 la pause. Le triangle coupé en deux trapèzes devient les deux
// barres.
void icon_play_pause(const Pen& pen, ImVec2 c, float size, float shape);
// muted : de 0 (les ondes) à 1 (la croix), en glissant de l'un à l'autre ; reach : les ondes poussées vers
// l'extérieur, en unités de la grille (le survol).
void icon_volume(const Pen& pen, ImVec2 c, float size, float volume, float muted, float reach = 0.0F);
// Quatre équerres : tournées vers l'extérieur pour entrer en plein écran, vers le centre pour en
// sortir. spread : les équerres poussées dans le sens où elles pointent, en unités de la grille (négatif :
// rentrées), comme celles de YouTube au survol.
void icon_fullscreen(const Pen& pen, ImVec2 c, float size, bool leave, float spread = 0.0F);
// Sous-titres : un cadre arrondi et deux lignes de texte, soulignées quand une piste est choisie.
void icon_subtitles(const Pen& pen, ImVec2 c, float size, bool on);
// Piste audio : un globe, pour la langue de la piste ; turn fait tourner son méridien (radians).
void icon_audio_track(const Pen& pen, ImVec2 c, float size, float turn = 0.0F);
// La roue dentée, tournée de angle radians.
void icon_gear(const Pen& pen, ImVec2 c, float size, float angle = 0.0F);
// Épisode précédent (direction −1) ou suivant (+1) : un triangle contre une barre (⏮ ⏭), le signe que
// tous les lecteurs donnent à la piste voisine.
void icon_episode(const Pen& pen, ImVec2 c, float size, int direction);
// Chapitre précédent (−1) ou suivant (+1) : un chevron (‹ ›), plus discret que les épisodes.
void icon_chevron(const Pen& pen, ImVec2 c, float size, int direction);

}  // namespace kirari::app::play::icons
