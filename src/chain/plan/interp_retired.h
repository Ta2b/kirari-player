// Les choix d'interpolation retirés (docs/interpolation.md) : RIFE 4.26 sur 4.25, 4.25 lite sur 4.22 lite.
// Le lecteur ne les livre ni ne les découpe plus ; un ancien play.toml qui les nomme se relit. Le TOML migre
// ses anciens mélanges dans settings_toml.cpp ; GMFSS union reste GMFSS, avec ou sans ses noyaux CUDA.
#pragma once

#include <string>
#include <string_view>

#include "chain/plan/chain_settings.h"

namespace kirari::app::play {

// Le modèle RIFE du menu le plus proche d'un modèle retiré ; les autres noms, et le nom vide (le défaut),
// tels quels.
std::string_view nearest_rife_model(std::string_view model);

// play.toml relu : modèle retiré remplacé.
void retire_interpolation(ChainSettings& settings);

}  // namespace kirari::app::play
