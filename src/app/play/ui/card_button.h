// Le bouton des cartes posées sur la vidéo (« Épisode suivant », série d'un dossier) : plein et clair pour
// l'action principale, sombre pour l'autre.
#pragma once

namespace kirari::app::play {

// Vrai s'il vient d'être pressé. width en pixels, la hauteur celle d'une ligne.
bool card_button(const char* label, float width, bool primary);

}  // namespace kirari::app::play
