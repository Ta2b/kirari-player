// La connexion aux listes d'anime : messages d'OAuth (list_login.h), comptes gardés (list_accounts.h), le
// secret hors de la ligne de commande de curl (web_query.h) et le retour sur 127.0.0.1 (loopback_http.h).
#include "app/play/session/list_login.h"

#include <chrono>
#include <filesystem>
#include <format>
#include <future>
#include <string>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/session/list_accounts.h"
#include "app/play/session/list_tracker.h"
#include "app/play/session/series_folders.h"
#include "app/play/system/loopback_http.h"
#include "app/play/system/web_query.h"

#ifndef _WIN32
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#endif

using namespace kirari::app::play;

namespace {

std::filesystem::path scratch_dir(std::string_view name) {
  const auto dir =
      kirari::test::scratch_root() /
      std::format("kirari-{}-{}", name, std::chrono::steady_clock::now().time_since_epoch().count());
  std::filesystem::create_directories(dir);
  return dir;
}

}  // namespace

TEST_CASE("Listes : le jeton d'AniList collé seul ou dans son adresse", "[app][list_login]") {
  CHECK(anilist_login_url() ==
        "https://anilist.co/api/v2/oauth/authorize?client_id=58939&response_type=token");
  CHECK(anilist_pasted_token("  eyJ0eXAi.abc-DEF_1  \n") == "eyJ0eXAi.abc-DEF_1");
  CHECK(anilist_pasted_token("https://anilist.co/api/v2/oauth/pin#access_token=eyJ.a.b&token_type=Bearer"
                             "&expires_in=31536000") == "eyJ.a.b");
  CHECK_FALSE(anilist_pasted_token(""));
  CHECK_FALSE(anilist_pasted_token("deux mots"));
  CHECK_FALSE(anilist_pasted_token("a\"b"));
}

TEST_CASE("Listes : PKCE de MyAnimeList, l'état reconnu au retour", "[app][list_login]") {
  const MalLogin login = new_mal_login();
  CHECK(login.verifier.size() == 64);
  CHECK(login.state.size() == 16);
  CHECK(new_mal_login().verifier != login.verifier);
  const std::string url = mal_login_url(login);
  CHECK(
      url.starts_with("https://myanimelist.net/v1/oauth2/authorize?response_type=code&client_id="
                      "918425e054cc509cf05773aa65d5c74e&code_challenge="));
  CHECK(url.find("code_challenge_method=plain") != std::string::npos);
  CHECK(url.ends_with("redirect_uri=http%3A%2F%2Flocalhost%3A47821%2Fkirari"));

  const std::string back = std::format("code=def502&state={}", login.state);
  CHECK(mal_returned_code(back, login) == "def502");
  CHECK(mal_returned_code(std::format("http://localhost:47821/kirari?{}", back), login) == "def502");
  CHECK_FALSE(mal_returned_code("code=def502&state=autre", login));  // une autre connexion
  CHECK_FALSE(mal_returned_code(std::format("error=access_denied&state={}", login.state), login));  // refusé

  CHECK(mal_token_body("c0de", login) ==
        std::format("client_id=918425e054cc509cf05773aa65d5c74e&grant_type=authorization_code&code=c0de"
                    "&code_verifier={}&redirect_uri=http%3A%2F%2Flocalhost%3A47821%2Fkirari",
                    login.verifier));
  CHECK(mal_refresh_body("r/1=") ==
        "client_id=918425e054cc509cf05773aa65d5c74e&grant_type=refresh_token&refresh_token=r%2F1%3D");
}

TEST_CASE("Listes : la réponse d'un point d'accès de jeton", "[app][list_login]") {
  const auto grant = token_grant(R"({"token_type":"Bearer","expires_in":2415600,"access_token":"a.b.c",)"
                                 R"("refresh_token":"def"})");
  REQUIRE(grant);
  CHECK(grant->token == "a.b.c");
  CHECK(grant->refresh == "def");
  CHECK(grant->expires_in_s == 2415600);
  CHECK_FALSE(token_grant(R"({"error":"invalid_grant"})"));
  CHECK_FALSE(token_grant(R"({"access_token":"a b"})"));
}

TEST_CASE("Listes : les comptes relus tels qu'écrits, lisibles du seul utilisateur", "[app][list_login]") {
  const auto dir = scratch_dir("accounts");
  const auto file = dir / "list-accounts.tsv";
  CHECK(read_list_accounts(file) == ListAccounts{});
  ListAccounts accounts;
  accounts.anilist = ListAccount{.token = "eyJ.a.b", .user = "Tatoub\tx"};
  accounts.mal = ListAccount{.token = "m1", .refresh = "r1", .expires_s = 1'800'000'000, .user = "t"};
  REQUIRE(save_list_accounts(file, accounts));
  ListAccounts read = read_list_accounts(file);
  CHECK(read.anilist->user == "Tatoub x");  // une tabulation ne casse pas la ligne
  read.anilist->user = "Tatoub\tx";
  CHECK(read == accounts);
#ifndef _WIN32
  using std::filesystem::perms;
  CHECK((std::filesystem::status(file).permissions() & (perms::group_all | perms::others_all)) ==
        perms::none);
#endif
  accounts.anilist->token = "a\nb";
  CHECK_FALSE(save_list_accounts(file, accounts));
  std::filesystem::remove_all(dir);
}

// Une connexion, une déconnexion et un jeton renouvelé passent par update_list_accounts : chacun change le
// fichier tel qu'il est, pas une copie lue avant (le jeton de MyAnimeList se renouvelle pendant un envoi).
TEST_CASE("Listes : un changement porte sur les comptes du fichier, jamais sur un fichier illisible",
          "[app][list_login]") {
  const auto dir = scratch_dir("accounts-update");
  const auto file = dir / "list-accounts.tsv";
  ListAccounts accounts;
  accounts.anilist = ListAccount{.token = "a1", .user = "t"};
  accounts.mal = ListAccount{.token = "m1", .refresh = "r1", .user = "t"};
  REQUIRE(save_list_accounts(file, accounts));
  const ListAccounts stale = read_list_accounts(file);
  // Pendant ce temps, AniList est déconnecté.
  REQUIRE(update_list_accounts(file, [](ListAccounts& now) { now.anilist.reset(); }));
  // Le renouvellement de MyAnimeList ne ramène pas le compte AniList de sa copie.
  auto renewed = update_list_accounts(file, [&](ListAccounts& now) {
    if (now.mal && stale.mal && now.mal->refresh == stale.mal->refresh)
      now.mal = ListAccount{.token = "m2", .refresh = "r2", .user = "t"};
  });
  REQUIRE(renewed);
  CHECK_FALSE(renewed->anilist);
  CHECK(renewed->mal->token == "m2");
  CHECK(read_list_accounts(file) == *renewed);
  // Un dossier à la place du fichier : refusé à la relecture, rien n'est écrit.
  const auto folder = dir / "dossier.tsv";
  std::filesystem::create_directories(folder);
  const auto refused = update_list_accounts(folder, [](ListAccounts& now) { now.anilist.reset(); });
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == kirari::RefusalCode::FileUnreadable);
  std::filesystem::remove_all(dir);
}

TEST_CASE("Listes : le secret part dans la configuration de curl, échappé", "[app][list_login]") {
  const auto config = curl_private_config({.url = "https://api.myanimelist.net/v2/anime/1/my_list_status",
                                           .method = "PATCH",
                                           .bearer = "tok",
                                           .body = R"(a="b\)",
                                           .content_type = "application/json"});
  REQUIRE(config);
  CHECK(*config ==
        "header = \"Authorization: Bearer tok\"\nheader = \"Content-Type: application/json\"\n"
        "data-raw = \"a=\\\"b\\\\\"\nrequest = \"PATCH\"\n");
  CHECK_FALSE(curl_private_config({.url = "https://x", .bearer = "a\nurl = \"https://ailleurs\""}));
}

TEST_CASE("Listes : le retour de la page d'autorisation sur 127.0.0.1", "[app][list_login]") {
  CHECK(loopback_query("GET /kirari?code=a&state=b HTTP/1.1", "/kirari") == "code=a&state=b");
  CHECK(loopback_query("GET /kirari HTTP/1.1", "/kirari") == "");
  CHECK_FALSE(loopback_query("GET /favicon.ico HTTP/1.1", "/kirari"));
  CHECK_FALSE(loopback_query("POST /kirari?code=a HTTP/1.1", "/kirari"));
#ifndef _WIN32
  constexpr std::uint16_t kPort = 47899;
  std::stop_source stop;
  auto waited = std::async(std::launch::async, [&] {
    return await_loopback_return(kPort, "/kirari", "<p>ok</p>", stop.get_token(), std::chrono::seconds(10));
  });
  const auto send = [&](std::string_view request) {
    for (int attempt = 0; attempt < 50; ++attempt) {
      const int s = ::socket(AF_INET, SOCK_STREAM, 0);
      sockaddr_in address{};
      address.sin_family = AF_INET;
      address.sin_port = htons(kPort);
      address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
      if (::connect(s, reinterpret_cast<const sockaddr*>(&address), sizeof address) == 0) {
        (void)::send(s, request.data(), request.size(), 0);
        char reply[256] = {};
        const auto got = ::recv(s, reply, sizeof reply - 1, 0);
        ::close(s);
        return std::string(reply, got > 0 ? static_cast<std::size_t>(got) : 0);
      }
      ::close(s);
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return std::string();
  };
  CHECK(send("GET /favicon.ico HTTP/1.1\r\nHost: localhost\r\n\r\n").starts_with("HTTP/1.1 404"));
  CHECK(send("GET /kirari?code=c&state=s HTTP/1.1\r\nHost: localhost\r\n\r\n").starts_with("HTTP/1.1 200"));
  const auto query = waited.get();
  REQUIRE(query);
  CHECK(*query == "code=c&state=s");

  std::stop_source cancel;
  auto stopped = std::async(std::launch::async, [&] {
    return await_loopback_return(kPort, "/kirari", "", cancel.get_token(), std::chrono::seconds(10));
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  cancel.request_stop();
  CHECK_FALSE(stopped.get());
#endif
}

TEST_CASE("Listes : sans compte connecté, aucune question ; la réponse de la carte est retenue",
          "[app][list_login]") {
  const auto dir = scratch_dir("tracker");
  const auto folder = dir / "Frieren";
  std::filesystem::create_directories(folder);
  {
    ListTracker tracker(dir);
    tracker.follow({.file = folder / "[SubsPlease] Sousou no Frieren - 01.mkv",
                    .name = EpisodeName{.title = "Sousou no Frieren", .episode = 1},
                    .position_us = 1'000'000,
                    .duration_us = 1'400'000'000,
                    .anilist = true});
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    CHECK_FALSE(tracker.question());  // rien ne part sur le réseau sans compte
    CHECK_FALSE(tracker.folder_series());
    tracker.answer(
        folder, AniListSeries{.title = "Sousou no Frieren", .mal_id = 52991, .id = 154587, .episodes = 28});
  }
  const auto kept = folder_series(dir / "series.tsv", folder);
  REQUIRE(kept);
  CHECK(*kept ==
        FolderSeries{.anilist_id = 154587, .mal_id = 52991, .episodes = 28, .title = "Sousou no Frieren"});
  std::filesystem::remove_all(dir);
}
