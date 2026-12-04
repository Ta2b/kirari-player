// Un fichier lisible du seul utilisateur : les jetons des listes d'anime (list_accounts.h) et la
// configuration de curl qui les porte (web_query.h). Il est créé vide, réservé à l'utilisateur (0600 ; sous
// Windows, le dossier des réglages de %APPDATA% l'est déjà), puis rempli, et renommé sur sa place comme le
// fait core::write_text_atomically : un autre compte de la machine ne le lit à aucun moment.
#pragma once

#include <expected>
#include <filesystem>
#include <string_view>

#include "core/types.h"

namespace kirari::app::play {

std::expected<void, Refusal> write_private_file(const std::filesystem::path& path, std::string_view text);

// Un nom qui n'existe pas encore dans dir : prefix, seize chiffres hexadécimaux au hasard, suffix.
std::filesystem::path private_scratch_name(const std::filesystem::path& dir, std::string_view prefix,
                                           std::string_view suffix);

}  // namespace kirari::app::play
