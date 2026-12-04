// La connexion de Kirari aux listes d'AniList et de MyAnimeList (lot 9, suivi), sans réseau : les adresses et
// les messages d'OAuth 2, et la lecture des réponses. Les clients sont ceux de Kirari, publics par nature
// (une application de bureau ne garde pas de secret) :
// - AniList, octroi implicite : la page d'autorisation renvoie sur https://anilist.co/api/v2/oauth/pin, qui
//   montre le jeton à copier dans le menu ; il vaut un an.
//   https://docs.anilist.co/guide/auth/implicit
// - MyAnimeList, code d'autorisation avec PKCE (méthode plain, la seule qu'il accepte) : la page renvoie sur
//   http://localhost:47821/kirari, que Kirari écoute (loopback_http.h) ; si le port est pris, l'adresse de la
//   page d'erreur se colle dans le menu. Le jeton vaut une heure à un mois selon les comptes, il se
//   renouvelle sans navigateur.
//   https://myanimelist.net/apiconfig/references/authorization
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
// Le jeton collé par l'utilisateur : le jeton seul, ou l'adresse entière qui le porte (access_token=…).
std::optional<std::string> anilist_pasted_token(std::string_view pasted);
std::string anilist_viewer_request();  // le nom du compte : vérifie le jeton en même temps

// --- MyAnimeList ---

// Une connexion en cours : le vérificateur PKCE (64 caractères non réservés, au hasard) et l'état qui
// reconnaît le retour de cette connexion-ci.
struct MalLogin {
  std::string verifier;
  std::string state;
};
MalLogin new_mal_login();
std::string mal_login_url(const MalLogin& login);
// Le code d'un retour de la page d'autorisation : la requête « code=…&state=… », ou l'adresse entière
// collée. Rien si l'état n'est pas celui de cette connexion, ou si l'utilisateur a refusé.
std::optional<std::string> mal_returned_code(std::string_view query_or_url, const MalLogin& login);
// Les corps des POST à https://myanimelist.net/v1/oauth2/token (application/x-www-form-urlencoded).
std::string mal_token_body(std::string_view code, const MalLogin& login);
std::string mal_refresh_body(std::string_view refresh);

// --- Les deux ---

// Ce que rend un point d'accès de jeton ; rien sans access_token plausible.
struct TokenGrant {
  std::string token;
  std::string refresh;
  std::int64_t expires_in_s = 0;  // 0 : inconnue
};
std::optional<TokenGrant> token_grant(std::string_view answer);

// « a b&c » → « a%20b%26c » : les caractères non réservés de la RFC 3986 restent tels quels.
std::string url_encoded(std::string_view text);

}  // namespace kirari::app::play
