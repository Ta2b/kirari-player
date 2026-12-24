// Logging in to anime lists: OAuth messages (list_login.h), kept accounts (list_accounts.h), the secret kept
// off curl's command line (web_query.h) and the return on 127.0.0.1 (loopback_http.h).
#include "app/play/session/list_login.h"

#include <cerrno>
#include <chrono>
#include <filesystem>
#include <format>
#include <future>
#include <stop_token>
#include <string>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "../../support/eventually.h"
#include "../../support/scratch_dir.h"
#include "app/play/session/list_accounts.h"
#include "app/play/session/list_client.h"
#include "app/play/session/list_login_job.h"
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

#ifndef _WIN32
// A request to 127.0.0.1:port, once the listener is there; the answer's first bytes.
std::string send_request(std::uint16_t port, std::string_view request) {
  for (int attempt = 0; attempt < 50; ++attempt) {
    const int s = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(port);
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
}
#endif

}  // namespace

TEST_CASE("Lists: the AniList token pasted alone or in its address", "[app][list_login]") {
  CHECK(anilist_login_url() ==
        "https://anilist.co/api/v2/oauth/authorize?client_id=58939&response_type=token");
  CHECK(anilist_pasted_token("  eyJ0eXAi.abc-DEF_1  \n") == "eyJ0eXAi.abc-DEF_1");
  CHECK(anilist_pasted_token("https://anilist.co/api/v2/oauth/pin#access_token=eyJ.a.b&token_type=Bearer"
                             "&expires_in=31536000") == "eyJ.a.b");
  CHECK_FALSE(anilist_pasted_token(""));
  CHECK_FALSE(anilist_pasted_token("two words"));
  CHECK_FALSE(anilist_pasted_token("a\"b"));
}

TEST_CASE("Lists: MyAnimeList PKCE, the state recognized on return", "[app][list_login]") {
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
  CHECK_FALSE(mal_returned_code("code=def502&state=other", login));  // another login
  CHECK_FALSE(mal_returned_code(std::format("error=access_denied&state={}", login.state), login));  // refused

  CHECK(mal_token_body("c0de", login) ==
        std::format("client_id=918425e054cc509cf05773aa65d5c74e&grant_type=authorization_code&code=c0de"
                    "&code_verifier={}&redirect_uri=http%3A%2F%2Flocalhost%3A47821%2Fkirari",
                    login.verifier));
  CHECK(mal_refresh_body("r/1=") ==
        "client_id=918425e054cc509cf05773aa65d5c74e&grant_type=refresh_token&refresh_token=r%2F1%3D");
}

TEST_CASE("Lists: a token endpoint's answer", "[app][list_login]") {
  const auto grant = token_grant(R"({"token_type":"Bearer","expires_in":2415600,"access_token":"a.b.c",)"
                                 R"("refresh_token":"def"})");
  REQUIRE(grant);
  CHECK(grant->token == "a.b.c");
  CHECK(grant->refresh == "def");
  CHECK(grant->expires_in_s == 2415600);
  CHECK_FALSE(token_grant(R"({"error":"invalid_grant"})"));
  CHECK_FALSE(token_grant(R"({"access_token":"a b"})"));
}

TEST_CASE("Lists: accounts read back as written, readable by the user only", "[app][list_login]") {
  const auto dir = scratch_dir("accounts");
  const auto file = dir / "list-accounts.tsv";
  CHECK(read_list_accounts(file) == ListAccounts{});
  ListAccounts accounts;
  accounts.anilist = ListAccount{.token = "eyJ.a.b", .user = "viewer\tx"};
  accounts.mal = ListAccount{.token = "m1", .refresh = "r1", .expires_s = 1'800'000'000, .user = "t"};
  REQUIRE(save_list_accounts(file, accounts));
  ListAccounts read = read_list_accounts(file);
  CHECK(read.anilist->user == "viewer x");  // a tab does not break the line
  read.anilist->user = "viewer\tx";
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

// A login, a logout and a renewed token go through update_list_accounts: each changes the file as it is, not
// a copy read earlier (MyAnimeList's token is renewed during an upload).
TEST_CASE("Lists: a change applies to the file's accounts, never to an unreadable file",
          "[app][list_login]") {
  const auto dir = scratch_dir("accounts-update");
  const auto file = dir / "list-accounts.tsv";
  ListAccounts accounts;
  accounts.anilist = ListAccount{.token = "a1", .user = "t"};
  accounts.mal = ListAccount{.token = "m1", .refresh = "r1", .user = "t"};
  REQUIRE(save_list_accounts(file, accounts));
  const ListAccounts stale = read_list_accounts(file);
  // Meanwhile, AniList is logged out.
  REQUIRE(update_list_accounts(file, [](ListAccounts& now) { now.anilist.reset(); }));
  // MyAnimeList's renewal does not bring the AniList account back from its copy.
  auto renewed = update_list_accounts(file, [&](ListAccounts& now) {
    if (now.mal && stale.mal && now.mal->refresh == stale.mal->refresh)
      now.mal = ListAccount{.token = "m2", .refresh = "r2", .user = "t"};
  });
  REQUIRE(renewed);
  CHECK_FALSE(renewed->anilist);
  CHECK(renewed->mal->token == "m2");
  CHECK(read_list_accounts(file) == *renewed);
  // A folder in place of the file: refused on reading back, nothing is written.
  const auto folder = dir / "folder.tsv";
  std::filesystem::create_directories(folder);
  const auto refused = update_list_accounts(folder, [](ListAccounts& now) { now.anilist.reset(); });
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == kirari::RefusalCode::FileUnreadable);
  std::filesystem::remove_all(dir);
}

TEST_CASE("Lists: the secret goes into curl's configuration, escaped", "[app][list_login]") {
  const auto config = curl_private_config({.url = "https://api.myanimelist.net/v2/anime/1/my_list_status",
                                           .method = "PATCH",
                                           .bearer = "tok",
                                           .body = R"(a="b\)",
                                           .content_type = "application/json"});
  REQUIRE(config);
  CHECK(*config ==
        "header = \"Authorization: Bearer tok\"\nheader = \"Content-Type: application/json\"\n"
        "data-raw = \"a=\\\"b\\\\\"\nrequest = \"PATCH\"\n");
  CHECK_FALSE(curl_private_config({.url = "https://x", .bearer = "a\nurl = \"https://elsewhere\""}));
}

TEST_CASE("Lists: the authorization page's return on 127.0.0.1", "[app][list_login]") {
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
  const auto send = [&](std::string_view request) { return send_request(kPort, request); };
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

TEST_CASE("Lists: without a connected account, no question; the card's answer is kept", "[app][list_login]") {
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
    CHECK_FALSE(tracker.question());  // nothing goes on the network without an account
    CHECK_FALSE(tracker.folder_series());
    tracker.answer(
        folder, AniListSeries{.title = "Sousou no Frieren", .mal_id = 52991, .id = 154587, .episodes = 28});
  }
  const auto kept = folder_series(dir / "series.tsv", folder, {.title = "Sousou no Frieren", .episode = 1});
  REQUIRE(kept);
  CHECK(*kept ==
        FolderSeries{.anilist_id = 154587, .mal_id = 52991, .episodes = 28, .title = "Sousou no Frieren"});
  std::filesystem::remove_all(dir);
}

// The menu calls it from the window's thread, while a video plays.
TEST_CASE("Lists: a disconnection does not wait for the disk", "[app][list_login]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-list-disconnect";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path file = dir / "list-accounts.tsv";
  REQUIRE(save_list_accounts(file, {.anilist = ListAccount{.token = "a", .user = "t"},
                                    .mal = ListAccount{.token = "m", .user = "t"}}));
  ListLoginJob job(dir);
  REQUIRE(job.accounts().anilist);
  // A write that lasts: the file is held.
  std::promise<void> started;
  std::promise<void> release;
  std::jthread slow([&] {
    (void)update_list_accounts(file, [&](ListAccounts&) {
      started.set_value();
      release.get_future().wait();
    });
  });
  started.get_future().wait();
  std::future<void> asked = std::async(std::launch::async, [&] {
    job.disconnect(ListService::AniList);
    job.disconnect(ListService::MyAnimeList);
  });
  CHECK(asked.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
  release.set_value();
  asked.wait();
  CHECK(kirari::test::eventually([&] { return job.state().serial == 2; }, std::chrono::seconds(20)));
  CHECK_FALSE(job.accounts().anilist);
  CHECK_FALSE(job.accounts().mal);
  CHECK_FALSE(read_list_accounts(file).anilist);
  CHECK_FALSE(read_list_accounts(file).mal);
  std::filesystem::remove_all(dir);
}

TEST_CASE("Lists: a revoked refresh token asks to reconnect", "[app][list_login]") {
  // OAuth 2 answers 400 invalid_grant to a dead refresh token (RFC 6749, 5.2).
  CHECK(
      refused_token(400, R"({"error":"invalid_grant","message":"Invalid refresh token"})", TokenUse::Grant));
  CHECK(refused_token(401, "", TokenUse::Grant));
  CHECK_FALSE(refused_token(500, "", TokenUse::Grant));
  CHECK_FALSE(refused_token(200, R"({"access_token":"a"})", TokenUse::Grant));
  // A question to the list: 401 or "invalid token" only, a 400 is another error.
  CHECK(refused_token(401, "", TokenUse::Api));
  CHECK(refused_token(400, R"({"errors":[{"message":"Invalid token"}]})", TokenUse::Api));
  CHECK_FALSE(refused_token(400, R"({"error":"bad_request"})", TokenUse::Api));
}

TEST_CASE("Lists: a return code refused by MyAnimeList asks to connect again", "[app][list_login]") {
  // The code of the authorization page expired while the browser stayed open.
  int status = 400;
  std::string body = R"({"error":"invalid_grant","message":"The authorization code has expired."})";
  const WebQueries web{
      .open = {},
      .with_token = [&](const PrivateQuery&, const std::filesystem::path&, int,
                        const std::stop_token&) -> std::expected<PrivateAnswer, kirari::Refusal> {
        return PrivateAnswer{.status = status, .body = body};
      }};
  const std::filesystem::path dir;
  const std::stop_token stop;
  const auto refused = connect_mal("abc", new_mal_login(), {web, dir, stop});
  REQUIRE_FALSE(refused);
  CHECK(signed_out(refused.error()));
  // A service in trouble is not a refusal.
  status = 503;
  body.clear();
  const auto silent = connect_mal("abc", new_mal_login(), {web, dir, stop});
  REQUIRE_FALSE(silent);
  CHECK_FALSE(signed_out(silent.error()));
}

TEST_CASE("Lists: the return carries this connection's state", "[app][list_login]") {
  const MalLogin login = new_mal_login();
  CHECK(mal_return_is_ours(std::format("code=abc&state={}", login.state), login));
  CHECK(mal_return_is_ours(std::format("error=access_denied&state={}", login.state), login));
  CHECK_FALSE(mal_return_is_ours("code=abc&state=other", login));
  CHECK_FALSE(mal_return_is_ours("code=abc", login));
}

#ifndef _WIN32
TEST_CASE("Lists: another page's request on the return address does not end the wait", "[app][list_login]") {
  constexpr std::uint16_t kPort = 47898;
  std::stop_source stop;
  auto waited = std::async(std::launch::async, [&] {
    return await_loopback_return(kPort, "/kirari", "<p>ok</p>", stop.get_token(), std::chrono::seconds(10),
                                 [](std::string_view query) { return query.contains("state=good"); });
  });
  CHECK(send_request(kPort, "GET /kirari?state=x&code=y HTTP/1.1\r\n\r\n").starts_with("HTTP/1.1 400"));
  CHECK(send_request(kPort, "GET /kirari?state=good&code=z HTTP/1.1\r\n\r\n").starts_with("HTTP/1.1 200"));
  const auto query = waited.get();
  REQUIRE(query);
  CHECK(*query == "state=good&code=z");
}

TEST_CASE("Lists: the return page arrives whole and the connection closes cleanly (F26-05)",
          "[app][list_login]") {
  constexpr std::uint16_t kPort = 47897;
  std::stop_source stop;
  const std::string page(600, 'k');
  auto waited = std::async(std::launch::async, [&] {
    return await_loopback_return(kPort, "/kirari", page, stop.get_token(), std::chrono::seconds(10));
  });
  // A browser's return: a long code and its headers, past the first 1024 bytes read.
  std::string request =
      std::format("GET /kirari?code={}&state=s HTTP/1.1\r\nHost: 127.0.0.1\r\n", std::string(900, 'c'));
  for (int i = 0; request.size() < 2048; ++i)
    request += std::format("X-Header-{}: {}\r\n", i, std::string(60, 'h'));
  request += "\r\n";
  std::string reply;
  int last_error = 0;
  for (int attempt = 0; attempt < 50 && reply.empty(); ++attempt) {
    const int s = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(kPort);
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(s, reinterpret_cast<const sockaddr*>(&address), sizeof address) != 0) {
      ::close(s);
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      continue;
    }
    REQUIRE(::send(s, request.data(), request.size(), 0) == static_cast<ssize_t>(request.size()));
    // The reply is read only after a pause: a reset sent meanwhile would discard it.
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    char buffer[512];
    for (;;) {
      const auto got = ::recv(s, buffer, sizeof buffer, 0);
      if (got < 0) last_error = errno;
      if (got <= 0) break;
      reply.append(buffer, static_cast<std::size_t>(got));
    }
    ::close(s);
  }
  CHECK(last_error == 0);
  CHECK(reply.starts_with("HTTP/1.1 200"));
  CHECK(reply.ends_with(page));
  REQUIRE(waited.get());
}

TEST_CASE("Lists: the wait run out says so, it is not a cancellation", "[app][list_login]") {
  std::stop_source stop;
  const auto back =
      await_loopback_return(47896, "/kirari", "", stop.get_token(), std::chrono::milliseconds(50));
  REQUIRE_FALSE(back);
  CHECK(loopback_timed_out(back.error()));
  CHECK(back.error().code != kirari::RefusalCode::Cancelled);
}

TEST_CASE("Lists: port taken, the pasted address stands in for the return", "[app][list_login]") {
  // Another program holds the return port: the connection waits for the address of the error page.
  const int taken = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_port = htons(kMalRedirectPort);
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  // A bind refused means the port is already someone else's: the same case.
  if (::bind(taken, reinterpret_cast<const sockaddr*>(&address), sizeof address) == 0) ::listen(taken, 1);
  const auto dir = scratch_dir("login-port");
  {
    ListLoginJob job(dir);
    CHECK_FALSE(job.start_mal().empty());
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    ListLoginState state = job.state();
    CHECK(state.busy == ListService::MyAnimeList);
    CHECK(state.waiting_browser);
    CHECK_FALSE(state.failed);
    // An address of another connection: refused without going to the network.
    job.paste_mal("http://localhost:47821/kirari?code=abc&state=not-this-one");
    for (int i = 0; i < 100 && job.state().busy; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    state = job.state();
    CHECK_FALSE(state.busy);
    CHECK(state.failed == ListService::MyAnimeList);
    CHECK(state.error == "this address has no answer from MyAnimeList");
  }
  ::close(taken);
  std::filesystem::remove_all(dir);
}
#endif
