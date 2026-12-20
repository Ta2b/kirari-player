// Kirari's connection to the AniList and MyAnimeList lists (tracking), without network: the OAuth 2 addresses
// and messages, and reading the answers. The clients are Kirari's, public by nature (a desktop application
// keeps no secret):
//
// - AniList, implicit grant: the authorization page redirects to https://anilist.co/api/v2/oauth/pin, which
//   shows the token to copy into the menu; it lasts a year. https://docs.anilist.co/guide/auth/implicit
//
// - MyAnimeList, authorization code with PKCE (plain method, the only one it accepts): the page redirects to
//   http://localhost:47821/kirari, which Kirari listens on (loopback_http.h); if the port is taken, the
//   address of the error page is pasted into the menu. The token lasts from an hour to a month depending on
//   the account, it renews without a browser. https://myanimelist.net/apiconfig/references/authorization
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace kirari::app::play {

inline constexpr std::string_view kAniListClientId = "58939";
inline constexpr std::string_view kMalClientId = "918425e054cc509cf05773aa65d5c74e";
inline constexpr std::uint16_t kMalRedirectPort = 47821;
inline constexpr std::string_view kMalRedirectPath = "/kirari";
inline constexpr std::string_view kMalRedirect = "http://localhost:47821/kirari";

// --- AniList ---

std::string anilist_login_url();
// The token pasted by the user: the token alone, or the whole address that carries it (access_token=…).
std::optional<std::string> anilist_pasted_token(std::string_view pasted);
std::string anilist_viewer_request();  // the account's name: checks the token at the same time

// --- MyAnimeList ---

// A connection in progress: the PKCE verifier (64 unreserved characters, at random) and the state that
// recognises the return of this very connection.
struct MalLogin {
  std::string verifier;
  std::string state;
};
MalLogin new_mal_login();
std::string mal_login_url(const MalLogin& login);
// The code of a return from the authorization page: the "code=…&state=…" query, or the whole pasted address.
// Nothing if the state is not this connection's, or if the user refused.
std::optional<std::string> mal_returned_code(std::string_view query_or_url, const MalLogin& login);
// The return carries this connection's state, whether it brings a code or the user's refusal: any other
// request on the return address is another page's, and the wait goes on.
bool mal_return_is_ours(std::string_view query_or_url, const MalLogin& login);
// The POST bodies to https://myanimelist.net/v1/oauth2/token (application/x-www-form-urlencoded).
std::string mal_token_body(std::string_view code, const MalLogin& login);
std::string mal_refresh_body(std::string_view refresh);

// --- Both ---

// What a token endpoint returns; nothing without a plausible access_token.
struct TokenGrant {
  std::string token;
  std::string refresh;
  std::int64_t expires_in_s = 0;  // 0: unknown
};
std::optional<TokenGrant> token_grant(std::string_view answer);

// "a b&c" → "a%20b%26c": RFC 3986's unreserved characters stay as they are.
std::string url_encoded(std::string_view text);

}  // namespace kirari::app::play
