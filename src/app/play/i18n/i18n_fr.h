// Les tables françaises de l'interface, une par zone (i18n_fr_*.cpp) ; french_entries() (i18n.h) les
// réunit.
#pragma once

#include <span>

#include "app/play/i18n/i18n.h"

namespace kirari::app::play::i18n {

std::span<const Entry> french_player();    // barre de lecture, pistes, notifications
std::span<const Entry> french_settings();  // pages de réglages
std::span<const Entry> french_image();     // Vidéo > Agrandissement et Interpolation
std::span<const Entry> french_system();    // Export, moteurs, application, mises à jour, configuration
std::span<const Entry> french_wizard();    // assistant de premier lancement, écran des moteurs
std::span<const Entry> french_visible();   // préparation du mode Performance, écran, moteurs, erreurs
std::span<const Entry> french_stats();     // statistiques à l'écran, export, accueil
std::span<const Entry> french_sound();     // Audio : sortie, délai, synchronisation
std::span<const Entry> french_menu();      // le menu des paramètres : infobulles, encadrés, pied du panneau
std::span<const Entry>
french_messages();  // lecteur par défaut, mises à jour, benchmark, installation des moteurs

}  // namespace kirari::app::play::i18n
