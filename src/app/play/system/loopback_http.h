// Le retour d'une page d'autorisation OAuth dans le navigateur (list_login.h, MyAnimeList) : Kirari écoute un
// port de 127.0.0.1 le temps de la connexion, lit la première requête GET de son chemin, répond une page
// courte (« Kirari est connecté ») et rend la requête (« code=…&state=… »). Rien d'autre ne passe par ce
// port : une requête d'un autre chemin reçoit un 404, et l'écoute se ferme dès le retour lu. RFC 8252, § 7.3.
#pragma once

#include <chrono>
#include <cstdint>
#include <expected>
#include <stop_token>
#include <string>
#include <string_view>

#include "core/types.h"

namespace kirari::app::play {

inline constexpr std::chrono::minutes kLoopbackPatience{10};

// La requête du retour, ou un refus : port déjà pris (l'utilisateur colle alors l'adresse), délai écoulé,
// arrêt demandé (Cancelled).
std::expected<std::string, Refusal> await_loopback_return(
    std::uint16_t port, std::string_view path, std::string_view page_html, const std::stop_token& stop,
    std::chrono::milliseconds patience = kLoopbackPatience);

// La requête de la ligne « GET /kirari?code=… HTTP/1.1 » si son chemin est path ; rien sinon (exposé pour les
// tests).
std::optional<std::string> loopback_query(std::string_view request_line, std::string_view path);

}  // namespace kirari::app::play
