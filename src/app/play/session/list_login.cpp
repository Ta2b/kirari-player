// The connection to the anime lists (list_login.h).
#include "app/play/session/list_login.h"

#include <charconv>
#include <format>
#include <random>

#include "app/play/session/list_accounts.h"
#include "app/play/system/json_scan.h"
#include "core/text.h"

namespace kirari::app::play {
namespace {

constexpr std::string_view kUnreserved = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~";
constexpr std::size_t kVerifierChars = 64;  // between RFC 7636's 43 and 128
constexpr std::size_t kStateChars = 16;

std::string random_unreserved(std::size_t count) {
  std::random_device seed;
  std::uniform_int_distribution<std::size_t> pick(0, kUnreserved.size() - 1);
  std::string out;
  out.reserve(count);
  for (std::size_t i = 0; i < count; ++i) out.push_back(kUnreserved[pick(seed)]);
  return out;
}

// The value of name in "a=1&name=2" (after "?" or "#" if there is one), decoded from %XX.
std::optional<std::string> parameter(std::string_view text, std::string_view name) {
  if (const auto mark = text.find_first_of("?#"); mark != std::string_view::npos)
    text.remove_prefix(mark + 1);
  while (!text.empty()) {
    const std::size_t amp = text.find_first_of("&#");
    const std::string_view pair = text.substr(0, amp);
    text = amp == std::string_view::npos ? std::string_view() : text.substr(amp + 1);
    const std::size_t eq = pair.find('=');
    if (eq == std::string_view::npos || pair.substr(0, eq) != name) continue;
    std::string value;
    const std::string_view raw = pair.substr(eq + 1);
    for (std::size_t i = 0; i < raw.size(); ++i) {
      if (raw[i] == '%') {
        unsigned byte = 0;
        const char* digits = raw.data() + i + 1;
        if (i + 2 >= raw.size() || std::from_chars(digits, digits + 2, byte, 16).ptr != digits + 2)
          return std::nullopt;
        value.push_back(static_cast<char>(byte));
        i += 2;
      } else {
        value.push_back(raw[i] == '+' ? ' ' : raw[i]);
      }
    }
    return value;
  }
  return std::nullopt;
}

}  // namespace

std::string url_encoded(std::string_view text) {
  std::string out;
  for (const char c : text) {
    if (kUnreserved.find(c) != std::string_view::npos)
      out.push_back(c);
    else
      out += std::format("%{:02X}", static_cast<unsigned char>(c));
  }
  return out;
}

// --- AniList ---

std::string anilist_login_url() {
  return std::format("https://anilist.co/api/v2/oauth/authorize?client_id={}&response_type=token",
                     kAniListClientId);
}

std::optional<std::string> anilist_pasted_token(std::string_view pasted) {
  pasted = core::trim(pasted);
  std::string token(pasted);
  if (pasted.find("access_token=") != std::string_view::npos) {
    auto found = parameter(pasted, "access_token");
    if (!found) return std::nullopt;
    token = std::move(*found);
  }
  if (!plausible_token(token)) return std::nullopt;
  return token;
}

std::string anilist_viewer_request() {
  return R"({"query":"query{Viewer{name}}"})";
}

// --- MyAnimeList ---

MalLogin new_mal_login() {
  return {.verifier = random_unreserved(kVerifierChars), .state = random_unreserved(kStateChars)};
}

std::string mal_login_url(const MalLogin& login) {
  return std::format(
      "https://myanimelist.net/v1/oauth2/authorize?response_type=code&client_id={}&code_challenge={}"
      "&code_challenge_method=plain&state={}&redirect_uri={}",
      kMalClientId, login.verifier, login.state, url_encoded(kMalRedirect));
}

std::optional<std::string> mal_returned_code(std::string_view query_or_url, const MalLogin& login) {
  query_or_url = core::trim(query_or_url);
  const auto state = parameter(query_or_url, "state");
  auto code = parameter(query_or_url, "code");
  if (!state || *state != login.state || !code || code->empty()) return std::nullopt;
  if (!plausible_token(*code)) return std::nullopt;
  return code;
}

bool mal_return_is_ours(std::string_view query_or_url, const MalLogin& login) {
  const auto state = parameter(core::trim(query_or_url), "state");
  return state && *state == login.state;
}

std::string mal_token_body(std::string_view code, const MalLogin& login) {
  return std::format("client_id={}&grant_type=authorization_code&code={}&code_verifier={}&redirect_uri={}",
                     kMalClientId, url_encoded(code), login.verifier, url_encoded(kMalRedirect));
}

std::string mal_refresh_body(std::string_view refresh) {
  return std::format("client_id={}&grant_type=refresh_token&refresh_token={}", kMalClientId,
                     url_encoded(refresh));
}

// --- Both ---

std::optional<TokenGrant> token_grant(std::string_view answer) {
  auto token = json_text(answer, "access_token");
  if (!token || !plausible_token(*token)) return std::nullopt;
  TokenGrant grant{.token = std::move(*token)};
  if (auto refresh = json_text(answer, "refresh_token"); refresh && plausible_token(*refresh))
    grant.refresh = std::move(*refresh);
  if (const auto expires = json_number(answer, "expires_in"); expires && *expires > 0 && *expires < 1e9)
    grant.expires_in_s = static_cast<std::int64_t>(*expires);
  return grant;
}

}  // namespace kirari::app::play
