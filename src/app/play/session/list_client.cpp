// Les questions aux listes d'anime avec le jeton (list_client.h).
#include "app/play/session/list_client.h"

#include <chrono>
#include <format>

#include "app/play/system/json_scan.h"
#include "app/play/system/web_query.h"

namespace kirari::app::play {
namespace {

namespace fs = std::filesystem;

constexpr int kAskSeconds = 15;
constexpr std::int64_t kRenewBeforeS = std::int64_t{24} * 3600;
constexpr std::string_view kAniListApi = "https://graphql.anilist.co";
constexpr std::string_view kMalToken = "https://myanimelist.net/v1/oauth2/token";
constexpr std::string_view kMalApi = "https://api.myanimelist.net/v2";
constexpr std::string_view kSignedOut = "compte à reconnecter";

constexpr int kHttpOk = 200;
constexpr int kHttpUnauthorized = 401;

// AniList répond 400 « Invalid token » à un jeton révoqué, MyAnimeList 401 « invalid_token ».
bool refused_token(const PrivateAnswer& answer) {
  return answer.status == kHttpUnauthorized || answer.body.find("Invalid token") != std::string::npos ||
         answer.body.find("invalid_token") != std::string::npos;
}

std::expected<std::string, Refusal> ask(const PrivateQuery& query, const fs::path& private_dir,
                                        const std::stop_token& stop, std::string_view what) {
  auto answer = query_https_private(query, private_dir, kAskSeconds, stop);
  if (!answer) return std::unexpected(answer.error());
  if (refused_token(*answer))
    return refuse(RefusalCode::ReceiptInvalid, std::format("{} : {}", what, kSignedOut));
  if (answer->status != kHttpOk)
    return refuse(RefusalCode::DecodeFailed, std::format("{} : HTTP {}", what, answer->status));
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
                                                const std::stop_token& stop, std::int64_t now_s) {
  auto answer =
      ask({.url = kMalToken, .body = std::move(body), .content_type = "application/x-www-form-urlencoded"},
          private_dir, stop, "MyAnimeList");
  if (!answer) return std::unexpected(answer.error());
  const auto grant = token_grant(*answer);
  if (!grant) return refuse(RefusalCode::DecodeFailed, "MyAnimeList : réponse sans jeton");
  return ListAccount{.token = grant->token,
                     .refresh = grant->refresh,
                     .expires_s = grant->expires_in_s > 0 ? now_s + grant->expires_in_s : 0};
}

std::int64_t unix_now_s() {
  return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch())
      .count();
}

}  // namespace

bool signed_out(const Refusal& refusal) {
  return refusal.code == RefusalCode::ReceiptInvalid && refusal.detail.ends_with(kSignedOut);
}

// --- Connexions ---

std::expected<ListAccount, Refusal> connect_anilist(std::string_view pasted, const fs::path& private_dir,
                                                    const std::stop_token& stop) {
  const auto token = anilist_pasted_token(pasted);
  if (!token) return refuse(RefusalCode::FieldOutOfRange, "AniList : ce n'est pas un jeton");
  ListAccount account{.token = *token};
  auto answer = ask_anilist(account, anilist_viewer_request(), private_dir, stop);
  if (!answer) return std::unexpected(answer.error());
  auto name = json_text(*answer, "name");
  if (!name) return refuse(RefusalCode::DecodeFailed, "AniList : réponse sans nom de compte");
  account.user = std::move(*name);
  return account;
}

std::expected<ListAccount, Refusal> connect_mal(std::string_view code, const MalLogin& login,
                                                const fs::path& private_dir, const std::stop_token& stop) {
  auto account = mal_account(mal_token_body(code, login), private_dir, stop, unix_now_s());
  if (!account) return account;
  const std::string me = std::format("{}/users/@me", kMalApi);
  auto answer = ask({.url = me, .bearer = account->token}, private_dir, stop, "MyAnimeList");
  if (!answer) return std::unexpected(answer.error());
  auto name = json_text(*answer, "name");
  if (!name) return refuse(RefusalCode::DecodeFailed, "MyAnimeList : réponse sans nom de compte");
  account->user = std::move(*name);
  return account;
}

std::expected<ListAccount, Refusal> fresh_mal(const ListAccount& account, std::int64_t now_s,
                                              const fs::path& private_dir, const std::stop_token& stop) {
  if (account.expires_s == 0 || account.expires_s - now_s > kRenewBeforeS || account.refresh.empty())
    return account;
  auto renewed = mal_account(mal_refresh_body(account.refresh), private_dir, stop, now_s);
  if (!renewed) return renewed;
  renewed->user = account.user;
  if (renewed->refresh.empty()) renewed->refresh = account.refresh;
  return renewed;
}

// --- Envoi d'un épisode vu ---

std::expected<std::optional<ListUpdate>, Refusal> send_watched(ListService service,
                                                               const ListAccount& account, int series_id,
                                                               int episode, int episodes,
                                                               const fs::path& private_dir,
                                                               const std::stop_token& stop) {
  if (service == ListService::AniList) {
    auto current = ask_anilist(account, anilist_progress_request(series_id), private_dir, stop);
    if (!current) return std::unexpected(current.error());
    const auto update = list_update(episode, anilist_progress(*current), episodes);
    if (!update) return std::nullopt;
    auto saved = ask_anilist(account, anilist_save_request(series_id, *update), private_dir, stop);
    if (!saved) return std::unexpected(saved.error());
    return update;
  }
  const std::string entry = std::format("{}/anime/{}", kMalApi, series_id);
  const std::string read = std::format("{}?fields=my_list_status", entry);
  auto current = ask({.url = read, .bearer = account.token}, private_dir, stop, "MyAnimeList");
  if (!current) return std::unexpected(current.error());
  const auto update = list_update(episode, mal_progress(*current), episodes);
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
