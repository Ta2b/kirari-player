// Les moteurs dans le menu des paramètres (Vidéo > Général et son Avancé) : le moteur de SPAN et RIFE parmi
// ceux installés (engine_switch.h), l'écran des moteurs rouvert sans relancer le lecteur, les moteurs
// construits.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/session/input.h"
#include "app/play/ui/menu/settings_panel.h"
#include "core/engines.h"

namespace kirari::app::play {

// Le chemin tel que l'Explorateur le donne (« Copier comme chemin » met des guillemets) : blancs et
// guillemets doubles de part et d'autre retirés (C23-08).
std::string clean_folder_text(std::string_view typed);
// Un champ de dossier et son bouton « Par défaut » (vide) : la saisie est prise une fois finie, si le chemin
// est complet, existe (ou son parent) et s'écrit ; sinon folder.problem le dit sous le champ. id distingue
// les champs d'un même écran.
void folder_field(const char* id, std::string& value, FolderField& folder);

// Vidéo > Général, l'encadré Moteur : le moteur des réseaux (draft : choisi et pas encore appliqué, rien :
// celui en service ; le pied du panneau pousse UseEngine à « Appliquer »), la carte de la lecture (gpu) et
// « Installer d'autres moteurs » (OpenEngineScreen).
// native_cuda : « Toujours utiliser CUDA natif » sous TensorRT (play.toml, experimental.rife_cuda_direct, clé
// gardée pour les anciens fichiers).
void engine_section(const SettingsChoices& choices, std::optional<core::EngineId>& draft,
                    std::vector<Input>& actions, std::string& gpu, bool& native_cuda);
// Vidéo > Général > Avancé : le dossier d'installation (engines.install_dir ; folder, son champ de saisie)
// et les moteurs construits. La précision sous Vulkan est dans Agrandissement > Avancé (vulkan_precision).
void engines_advanced(const SettingsChoices& choices, std::string& engines_dir, FolderField& folder);

// En tête de Vidéo > Général : les étages que la chaîne joue sans eux (SPAN, interpolation refusés ou
// annulés, cran ramené à Équilibre), l'interpolation coupée faute de carte (motion_cut.h) et « Réessayer »,
// qui pousse RetryStages. Rien quand la chaîne demandée tourne.
void stages_note(const SettingsChoices& choices, std::vector<Input>& actions);

}  // namespace kirari::app::play
