// Les couleurs et le HDR du menu des paramètres : la sortie de Vidéo > Général, et l'onglet Vidéo > Image
// (couleurs du grade anime, en HDR comme en SDR ; pic de l'écran, blanc des surfaces, flashs ; en avancé, les
// LUT et le calcul du grade).
#pragma once

#include "app/play/settings/settings.h"
#include "app/play/ui/menu/settings_panel.h"
#include "core/profile.h"

namespace kirari::app::play {

// Un curseur sur un réglage du grade (double) ; true s'il a bougé. La valeur revient arrondie au centième et
// bornée.
bool grade_slider(const char* label, double& value, core::Range<double> range);
// Vidéo > Général : la sortie HDR voulue (Auto, Activé, Désactivé) et ce qui tourne.
void output_section(PlaySettings& d, const SettingsChoices& choices);
// Vidéo > Image : couleurs, luminosité HDR, et en avancé les LUT et le grade.
void image_page(PlaySettings& d, const SettingsChoices& choices);

}  // namespace kirari::app::play
