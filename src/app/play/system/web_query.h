// Une petite question à un service web (AniList, AniSkip, MyAnimeList) : curl du système, https seulement,
// réponse lue sur sa sortie et bornée à kMaxAnswerBytes. Pour un fichier à garder, c'est fetch_https
// (updater.h). Une question qui porte un secret (jeton, code de connexion) le passe à curl par un fichier de
// configuration (-K) lisible du seul utilisateur et retiré aussitôt : la ligne de commande, que `ps` montre à
// tous, n'en a rien.
#pragma once

#include <cstddef>
#include <filesystem>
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

struct PrivateQuery {
  std::string_view url;
  std::string_view method;        // vide : GET, ou POST s'il y a un corps ; sinon « PATCH »…
  std::string bearer;             // le jeton de « Authorization: Bearer » ; vide : sans
  std::string body;               // envoyé tel quel ; vide : sans
  std::string_view content_type;  // celui du corps
};

// La réponse, même refusée par le serveur : un jeton expiré (401) se lit à son statut.
struct PrivateAnswer {
  int status = 0;
  std::string body;
};

// Le fichier de configuration s'écrit dans private_dir (le dossier des réglages). Refusé sans même lancer
// curl si un secret contient un retour à la ligne : il ne doit rien ajouter à la configuration.
std::expected<PrivateAnswer, Refusal> query_https_private(const PrivateQuery& query,
                                                          const std::filesystem::path& private_dir,
                                                          int max_seconds, const std::stop_token& stop);

// Les lignes du fichier de configuration de curl pour query (exposé pour les tests).
std::expected<std::string, Refusal> curl_private_config(const PrivateQuery& query);

}  // namespace kirari::app::play
