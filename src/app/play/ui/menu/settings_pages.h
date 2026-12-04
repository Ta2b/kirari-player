// Le contenu des onglets Général > Application, Général > Statistiques et Vidéo > Général du menu des
// paramètres (settings_panel.cpp les place). Les onglets de la chaîne sont dans settings_chain_tabs.h,
// ceux du HDR dans settings_color_tabs.h, l'audio dans settings_sound.h, les langues dans
// settings_languages.h, l'export dans settings_export.h.
#pragma once

#include <functional>
#include <optional>
#include <vector>

#include "app/play/session/input.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/menu/settings_lists.h"
#include "app/play/ui/menu/settings_panel.h"
#include "app/play/ui/menu/settings_system.h"
#include "core/engines.h"

namespace kirari::app::play {

// Général > Application : la langue de l'interface, l'épisode suivant, les mises à jour, le lecteur par
// défaut, la machine, l'assistant et « Signaler un problème ».
void application_page(PlaySettings& d, const SettingsChoices& choices, UpdateNote& updates,
                      SystemNote& system, std::vector<Input>& actions);
// Général > Application > Avancé : les génériques passés seuls, ce qui passe par Internet (génériques en
// ligne, Discord), les listes d'anime (settings_lists.h) et le dossier des captures (screenshots, son champ
// de saisie).
void application_advanced(PlaySettings& d, FolderField& screenshots, ListsNote& lists, ListTracker* tracker,
                          const std::filesystem::path& settings_dir);
// Général > Application > Avancé : « Tout réinitialiser ». Vrai quand il est confirmé : le panneau rouvre
// alors la vidéo avec les réglages par défaut, sans attendre « Appliquer ».
bool reset_section(PlaySettings& draft);
void statistics_page(PlaySettings& d);

// Vidéo > Général : le préréglage, le moteur, la sortie HDR, les couleurs et « Afficher les FPS ».
void video_general_page(PlaySettings& d, const SettingsChoices& choices, std::vector<Input>& actions);
// Vidéo > Général > Avancé : la composition finale (filtre, débandage), below empilé dessous (la
// calibration), et l'OLED à côté. Rend ce que rend below.
bool display_section(PlaySettings& d, const SettingsChoices& choices, const std::function<bool()>& below);

}  // namespace kirari::app::play
