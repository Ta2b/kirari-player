// Les choix d'interpolation retirés du menu (docs/interpolation.md) : RIFE 4.26 sur 4.25, 4.25 lite sur
// 4.22 lite. --rife-model charge encore ces fichiers pour un essai. Le TOML migre ses anciens mélanges
// dans settings_toml.cpp ; GMFSS union reste GMFSS, avec ou sans ses noyaux CUDA.
#pragma once

#include <string>
#include <string_view>

#include "app/play/settings/settings.h"

namespace kirari::app::play {

// Le modèle RIFE du menu le plus proche d'un modèle retiré ; les autres noms, et le nom vide (le défaut),
// tels quels.
std::string_view nearest_rife_model(std::string_view model);

// play.toml relu : modèle retiré remplacé.
void retire_interpolation(PlaySettings& settings);

}  // namespace kirari::app::play
