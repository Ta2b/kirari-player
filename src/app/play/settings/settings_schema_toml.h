// La table de play.toml (settings_schema.h) côté toml++ : la lecture d'une table, l'écriture des réglages, et
// la mise en texte dans l'ordre du menu. Écrite dans settings_schema.cpp, lue par settings_toml.cpp.
#pragma once

#include <expected>
#include <string>

#include "app/play/settings/settings.h"

#ifndef TOML_EXCEPTIONS
#define TOML_EXCEPTIONS 0
#endif
#include <toml++-kirari/toml.hpp>

namespace kirari::app::play {

// Les réglages d'une table de play.toml : une clé absente garde son défaut, une clé inconnue est ignorée,
// une valeur fautive refusée en la nommant (Refusal::key, « section.clé ») ; puis validate().
std::expected<PlaySettings, Refusal> settings_from_table(const toml::table& root);

// La table que le fichier écrit pour ces réglages, version comprise.
toml::table settings_table(const PlaySettings& settings);

// Le texte d'une table de play.toml : les sections et les clés connues dans l'ordre du menu, puis celles
// qu'une version plus récente a ajoutées.
std::string ordered_text(const toml::table& root);

}  // namespace kirari::app::play
