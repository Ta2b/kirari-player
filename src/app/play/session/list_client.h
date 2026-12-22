// The questions to the AniList and MyAnimeList lists with the user's token (tracking): the connection (check
// the token, read the account's name), the renewal of the MyAnimeList token, and sending a watched episode.
// The messages come from list_login.h and list_sync.h; the token goes through query_https_private
// (web_query.h), never through curl's command line.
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

// The token refused by the service (expired, revoked): the account needs reconnecting, it is not an outage.
bool signed_out(const Refusal& refusal);

// An answer the service will give again however often it is asked (a 4xx other than 401, 403, 408 and
// 429: an entry or a series it refuses; a 403 can also be a service that blocks everyone for a while): the
// send is dropped, not retried every few minutes. Exposed for the tests.
bool refused_for_good(int status);
bool refused_for_good(const Refusal& refusal);

// What a token is used for: a question to the list, or the renewal of the MyAnimeList token.
enum class TokenUse : std::uint8_t { Api, Renewal };
// Whether an answer refuses the token (exposed for the tests): 401 or "invalid token" for a question; for a
// renewal, also 400 or "invalid_grant", the refresh token being dead.
bool refused_token(int status, std::string_view body, TokenUse use);

// The AniList account of the pasted token, checked by asking for its name.
std::expected<ListAccount, Refusal> connect_anilist(std::string_view pasted,
                                                    const std::filesystem::path& private_dir,
                                                    const std::stop_token& stop);
// The MyAnimeList account of the return code from the authorization page.
std::expected<ListAccount, Refusal> connect_mal(std::string_view code, const MalLogin& login,
                                                const std::filesystem::path& private_dir,
                                                const std::stop_token& stop);
// The MyAnimeList token renewed if it ends in less than a day; the same one otherwise.
std::expected<ListAccount, Refusal> fresh_mal(const ListAccount& account, std::int64_t now_s,
                                              const std::filesystem::path& private_dir,
                                              const std::stop_token& stop);

// What sending a watched episode did: the list moved forward, or nothing (it was already that far, or the
// episode is outside the series).
std::expected<std::optional<ListUpdate>, Refusal> send_watched(ListService service,
                                                               const ListAccount& account, int series_id,
                                                               int episode, int episodes,
                                                               const std::filesystem::path& private_dir,
                                                               const std::stop_token& stop);

}  // namespace kirari::app::play
