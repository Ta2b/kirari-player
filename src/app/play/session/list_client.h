// Les questions aux listes d'AniList et de MyAnimeList avec le jeton de l'utilisateur (lot 9, suivi) : la
// connexion (vérifier le jeton, lire le nom du compte), le renouvellement du jeton de MyAnimeList, et l'envoi
// d'un épisode vu. Les messages viennent de list_login.h et list_sync.h ; le jeton passe par
// query_https_private (web_query.h), jamais par la ligne de commande de curl.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>

#include "app/play/session/list_accounts.h"
#include "app/play/session/list_login.h"
#include "app/play/session/list_sync.h"
#include "core/types.h"

namespace kirari::app::play {

// Le jeton refusé par le service (expiré, révoqué) : le compte est à reconnecter, ce n'est pas une panne.
bool signed_out(const Refusal& refusal);

// Le compte AniList du jeton collé, vérifié par la question de son nom.
std::expected<ListAccount, Refusal> connect_anilist(std::string_view pasted,
                                                    const std::filesystem::path& private_dir,
                                                    const std::stop_token& stop);
// Le compte MyAnimeList du code de retour de la page d'autorisation.
std::expected<ListAccount, Refusal> connect_mal(std::string_view code, const MalLogin& login,
                                                const std::filesystem::path& private_dir,
                                                const std::stop_token& stop);
// Le jeton de MyAnimeList renouvelé s'il finit dans moins d'un jour ; le même sinon.
std::expected<ListAccount, Refusal> fresh_mal(const ListAccount& account, std::int64_t now_s,
                                              const std::filesystem::path& private_dir,
                                              const std::stop_token& stop);

// Ce que l'envoi d'un épisode vu a fait : la liste avancée, ou rien (elle était déjà aussi loin, ou l'épisode
// sort de la série).
std::expected<std::optional<ListUpdate>, Refusal> send_watched(ListService service,
                                                               const ListAccount& account, int series_id,
                                                               int episode, int episodes,
                                                               const std::filesystem::path& private_dir,
                                                               const std::stop_token& stop);

}  // namespace kirari::app::play
