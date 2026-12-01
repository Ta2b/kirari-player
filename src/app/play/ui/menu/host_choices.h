// Les champs du menu des paramètres qui ne dépendent que du poste, remplis à l'accueil comme en lecture.
#pragma once

#include <filesystem>

#include "app/play/engines/engine_install.h"
#include "app/play/player/player.h"
#include "app/play/ui/menu/settings_panel.h"

namespace kirari::app::play {

class PlaceboScreen;

// Les champs du menu qui ne dépendent que du poste (carte, tranche, sorties son, dossiers, lecteur par
// défaut) : les mêmes à l'accueil et en lecture. settings_dir : le dossier de play.toml et de bench.toml.
void fill_host_choices(SettingsChoices& choices, const PlaceboScreen& screen, const PlayerPaths& paths,
                       const EngineCatalog& catalog, const std::filesystem::path& settings_dir);

// Ce qui change pendant la séance : les sorties son, la place libre du dossier des moteurs, et si Kirari est
// le lecteur par défaut (la première réponse du système est asynchrone : relue, elle finit par paraître).
void refresh_host_choices(SettingsChoices& choices, const EngineCatalog& catalog);

}  // namespace kirari::app::play
