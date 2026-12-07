// play.toml, version 2 : une entrée par réglage, dans l'ordre du menu (section, clé, champ de PlaySettings,
// mode d'application). La lecture, l'écriture et le rapport des réglages changés viennent tous de cette table
// (settings_schema.cpp) : ajouter un réglage au fichier, c'est y ajouter une ligne. Un fichier d'une version
// plus ancienne est supprimé au chargement, les défauts le remplacent (load_settings).
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/settings/settings.h"

namespace kirari::app::play {

// Ce que demande un réglage changé seul, depuis les défauts, une vidéo ouverte avec RIFE chargé
// (change_between) : en direct, rouvrir la vidéo, relancer le lecteur ; Varies, selon l'état (le facteur,
// le préréglage, le moteur du mouvement), que change_between seul tranche.
enum class SettingApply : std::uint8_t { Live, Reload, Restart, Varies };

// Une clé du fichier, sans sa lecture : pour le menu, les tests et le rapport.
struct SettingKey {
  std::string_view section;
  std::string_view name;
  SettingApply apply = SettingApply::Live;
};

// Les clés de play.toml, dans l'ordre où le fichier les écrit (celui du menu).
std::vector<SettingKey> setting_keys();

// La valeur de cette clé diffère-t-elle entre a et b ? copy_setting pose dans `to` la valeur de `from`.
bool setting_differs(const SettingKey& key, const PlaySettings& a, const PlaySettings& b);
void copy_setting(const SettingKey& key, const PlaySettings& from, PlaySettings& to);
// Les noms qu'un énuméré écrit dans le fichier, dans l'ordre de ses valeurs ; vide pour une autre clé.
std::vector<std::string> setting_names(const SettingKey& key);

}  // namespace kirari::app::play
