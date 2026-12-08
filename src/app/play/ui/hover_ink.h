// Le survol qui s'étale : quand le pointeur entre sur un bouton, une case, une liste ou un onglet, sa couleur
// de survol part du point d'entrée et gagne tout le contrôle en un cercle qui grandit (l'« ink » de Material
// Design, sans l'onde au clic). ImGui ne trace le survol qu'en aplat, d'un coup ; ses couleurs de survol
// reçoivent donc une marque (un bit de différence, invisible) qui laisse retrouver, après le tracé, le fond
// du contrôle survolé dans la liste de sa fenêtre. Ce fond reprend sa couleur de repos, et le cercle, découpé
// à sa forme, se glisse juste après lui : sous le texte, la coche et la bordure.
#pragma once

#include <cstdint>

#include <imgui.h>

namespace kirari::app::play {

// À la fin du thème : marque les couleurs de survol des boutons, champs, listes et onglets.
void mark_hover_colors(ImGuiStyle& style);

// Une couleur de survol poussée par un contrôle (PushStyleColor(ImGuiCol_ButtonHovered, inked(…))) : elle
// s'étale elle aussi. Sa couleur de repos se lit à l'image d'avant.
ImVec4 inked(ImVec4 hovered);

// Avant ImGui::Render : fait grandir le survol du contrôle sous le pointeur.
void spread_hover_ink(std::int64_t now_us);

}  // namespace kirari::app::play
