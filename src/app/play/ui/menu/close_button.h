// La croix qui ferme le panneau des réglages. Celle d'ImGui, au survol, posait un petit carré bleu à angles
// vifs collé à la croix ; celle-ci prend le survol des boutons ronds de la barre : un disque clair centré.
#pragma once

namespace kirari::app::play::panel {

// Juste après ImGui::Begin d'une fenêtre ouverte sans p_open : trace la croix à la place de celle d'ImGui,
// dans la barre de titre, et rend true au clic.
bool close_button();

}  // namespace kirari::app::play::panel
