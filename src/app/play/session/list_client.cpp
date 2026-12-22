// The questions to the anime lists with the token (list_client.h).
#include "app/play/session/list_client.h"

#include <format>

#include "app/play/system/json_scan.h"
#include "app/play/system/web_query.h"
#include "core/wall_clock.h"
#include "media/tag_text.h"

namespace kirari::app::play {
namespace {

namespace fs = std::filesystem;

constexpr int kAskSeconds = 15;
constexpr std::int64_t kRenewBeforeS = std::int64_t{24} * 3600;
constexpr std::string_view kAniListApi = "https://graphql.anilist.co";
constexpr std::string_view kMalToken = "https://myanimelist.net/v1/oauth2/token";
constexpr std::string_view kMalApi = "https://api.myanimelist.net/v2";
constexpr std::string_view kSignedOut = "account to reconnect";
constexpr std::string_view kRefusedForGood = "entry refused by the service";

constexpr int kHttpOk = 200;
constexpr int kHttpBadRequest = 400;
constexpr int kHttpUnauthorized = 401;
constexpr int kHttpForbidden = 403;
constexpr int kHttpTimeout = 408;
constexpr int kHttpTooMany = 429;

std::expected<std::string, Refusal> ask(const PrivateQuery& query, const fs::path& private_dir,
                                        const std::stop_token& stop, std::string_view what,
                                        TokenUse use = TokenUse::Api) {
  auto answer = query_https_private(query, private_dir, kAskSeconds, stop);
  if (!answer) return std::unexpected(answer.error());
  if (refused_token(answer->status, answer->body, use))
    return refuse(RefusalCode::ReceiptInvalid, std::format("{}: {}", what, kSignedOut));
  if (refused_for_good(answer->status))
    return refuse(RefusalCode::DecodeFailed,
                  std::format("{}: HTTP {}, {}", what, answer->status, kRefusedForGood));
  if (answer->status != kHttpOk)
    return refuse(RefusalCode::DecodeFailed, std::format("{}: HTTP {}", what, answer->status));
  return std::move(answer->body);
}

std::expected<std::string, Refusal> ask_anilist(const ListAccount& account, std::string body,
                                                const fs::path& private_dir, const std::stop_token& stop) {
  return ask({.url = kAniListApi,
              .bearer = account.token,
              .body = std::move(body),
              .content_type = "application/json"},
             private_dir, stop, "AniList");
}

std::expected<ListAccount, Refusal> mal_account(std::string body, const fs::path& private_dir,
                                                const std::stop_token& stop, std::int64_t now_s,
                                                TokenUse use) {
  auto answer =
      ask({.url = kMalToken, .body = std::move(body), .content_type = "application/x-www-form-urlencoded"},
          private_dir, stop, "MyAnimeList", use);
  if (!answer) return std::unexpected(answer.error());
  const auto grant = token_grant(*answer);
  if (!grant) return refuse(RefusalCode::DecodeFailed, "MyAnimeList: reply without a token");
  return ListAccount{.token = grant->token,
                     .refresh = grant->refresh,
                     .expires_s = grant->expires_in_s > 0 ? now_s + grant->expires_in_s : 0};
}

}  // namespace

bool refused_token(int status, std::string_view body, TokenUse use) {
  // AniList answers 400 "Invalid token" to a revoked token, MyAnimeList 401 "invalid_token".
  if (status == kHttpUnauthorized || body.contains("Invalid token") || body.contains("invalid_token"))
    return true;
  // A refresh token revoked or expired: OAuth 2 answers 400 "invalid_grant" (RFC 6749, 5.2). Only a new
  // connection gives another one; retrying would ask again with the same dead token at every episode.
  return use == TokenUse::Renewal && (status == kHttpBadRequest || body.contains("invalid_grant"));
}

bool signed_out(const Refusal& refusal) {
  return refusal.code == RefusalCode::ReceiptInvalid && refusal.detail.ends_with(kSignedOut);
}

bool refused_for_good(int status) {
  return status >= 400 && status < 500 && status != kHttpUnauthorized && status != kHttpForbidden &&
         status != kHttpTimeout && status != kHttpTooMany;
}

bool refused_for_good(const Refusal& refusal) {
  return refusal.code == RefusalCode::DecodeFailed && refusal.detail.ends_with(kRefusedForGood);
}

// --- Connections ---

std::expected<ListAccount, Refusal> connect_anilist(std::string_view pasted, const fs::path& private_dir,
                                                    const std::stop_token& stop) {
  const auto token = anilist_pasted_token(pasted);
  if (!token) return refuse(RefusalCode::FieldOutOfRange, "AniList: this is not a token");
  ListAccount account{.token = *token};
  auto answer = ask_anilist(account, anilist_viewer_request(), private_dir, stop);
  if (!answer) return std::unexpected(answer.error());
  auto name = json_text(*answer, "name");
  if (!name) return refuse(RefusalCode::DecodeFailed, "AniList: reply without an account name");
  account.user = media::clean_tag_text(*name);
  return account;
}

std::expected<ListAccount, Refusal> connect_mal(std::string_view code, const MalLogin& login,
                                                const fs::path& private_dir, const std::stop_token& stop) {
  auto account =
      mal_account(mal_token_body(code, login), private_dir, stop, core::unix_now_s(), TokenUse::Api);
  if (!account) return account;
  const std::string me = std::format("{}/users/@me", kMalApi);
  auto answer = ask({.url = me, .bearer = account->token}, private_dir, stop, "MyAnimeList");
  if (!answer) return std::unexpected(answer.error());
  auto name = json_text(*answer, "name");
  if (!name) return refuse(RefusalCode::DecodeFailed, "MyAnimeList: reply without an account name");
  account->user = media::clean_tag_text(*name);
  return account;
}

std::expected<ListAccount, Refusal> fresh_mal(const ListAccount& account, std::int64_t now_s,
                                              const fs::path& private_dir, const std::stop_token& stop) {
  if (account.expires_s == 0 || account.expires_s - now_s > kRenewBeforeS || account.refresh.empty())
    return account;
  auto renewed = mal_account(mal_refresh_body(account.refresh), private_dir, stop, now_s, TokenUse::Renewal);
  if (!renewed) return renewed;
  renewed->user = account.user;
  if (renewed->refresh.empty()) renewed->refresh = account.refresh;
  return renewed;
}

// --- Sending a watched episode ---

std::expected<std::optional<ListUpdate>, Refusal> send_watched(ListService service,
                                                               const ListAccount& account, int series_id,
                                                               int episode, int episodes,
                                                               const fs::path& private_dir,
                                                               const std::stop_token& stop) {
  if (service == ListService::AniList) {
    auto current = ask_anilist(account, anilist_progress_request(series_id), private_dir, stop);
    if (!current) return std::unexpected(current.error());
    const auto update = list_update(episode, anilist_entry(*current), episodes);
    if (!update) return std::nullopt;
    auto saved = ask_anilist(account, anilist_save_request(series_id, *update), private_dir, stop);
    if (!saved) return std::unexpected(saved.error());
    return update;
  }
  const std::string entry = std::format("{}/anime/{}", kMalApi, series_id);
  const std::string read = std::format("{}?fields={}", entry, kMalEntryFields);
  auto current = ask({.url = read, .bearer = account.token}, private_dir, stop, "MyAnimeList");
  if (!current) return std::unexpected(current.error());
  const auto update = list_update(episode, mal_entry(*current), episodes);
  if (!update) return std::nullopt;
  const std::string write = std::format("{}/my_list_status", entry);
  auto saved = ask({.url = write,
                    .method = "PATCH",
                    .bearer = account.token,
                    .body = mal_status_body(*update),
                    .content_type = "application/x-www-form-urlencoded"},
                   private_dir, stop, "MyAnimeList");
  if (!saved) return std::unexpected(saved.error());
  return update;
}

}  // namespace kirari::app::play
