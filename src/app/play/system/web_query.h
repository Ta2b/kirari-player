// Une petite question à un service web (AniList, AniSkip) : curl du système, https seulement, réponse lue
// sur sa sortie et bornée à kMaxAnswerBytes. Pour un fichier à garder, c'est fetch_https (updater.h).
#pragma once

#include <cstddef>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>

#include "core/types.h"

namespace kirari::app::play {

// Une réponse d'API tient en quelques Ko ; au-delà, ce n'est pas ce qu'on attendait.
inline constexpr std::size_t kMaxAnswerBytes = std::size_t{64} * 1024;

// GET url, ou POST de json_body (Content-Type: application/json) quand il est donné. Le corps de la réponse,
// ou le refus lisible de curl (pas de connexion, HTTP 404…).
std::expected<std::string, Refusal> query_https(std::string_view url,
                                                std::optional<std::string_view> json_body, int max_seconds,
                                                const std::stop_token& stop,
                                                std::size_t max_bytes = kMaxAnswerBytes);

}  // namespace kirari::app::play
