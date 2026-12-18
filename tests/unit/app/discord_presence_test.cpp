// The Discord activity (discord_presence.h) and the local channel (discord_ipc.h), against a fake Discord.
#include "app/play/session/discord_presence.h"

#include <filesystem>
#include <string>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/system/discord_ipc.h"

#ifndef _WIN32
#include <sys/socket.h>
#include <unistd.h>

#include "app/play/system/unix_socket.h"
#endif

using namespace kirari::app::play;

TEST_CASE("Discord : la saison n'est écrite que si le titre ne la dit pas", "[app][discord]") {
  CHECK(title_says_season("Mushoku Tensei II: Isekai Ittara Honki Dasu", 2));
  CHECK(title_says_season("Spy x Family Season 2", 2));
  CHECK(title_says_season("Kaguya-sama wa Kokurasetai: Ultra Romantic 3rd", 3));
  CHECK(title_says_season("Oshi no Ko 2", 2));
  CHECK_FALSE(title_says_season("Sousou no Frieren", 2));
  CHECK_FALSE(title_says_season("86", 2));
}

TEST_CASE("Discord : le titre d'AniList, sinon celui du nom, sinon le fichier", "[app][discord]") {
  const std::filesystem::path file = "[SubsPlease] Chainsaw Man - 03 (1080p).mkv";
  const EpisodeName name{"Chainsaw Man", 0, 3};
  CHECK(discord_lines(file, name, std::nullopt, false) == DiscordLines{"Chainsaw Man", "Episode 3"});
  CHECK(discord_lines(file, name, AniListSeries{.title = "Chainsaw Man", .mal_id = 44511}, true) ==
        DiscordLines{"Chainsaw Man", "Episode 3 · Paused"});
  const EpisodeName second{"Mushoku Tensei", 2, 5};
  CHECK(discord_lines(file, second, std::nullopt, false) ==
        DiscordLines{"Mushoku Tensei", "Season 2 · Episode 5"});
  CHECK(discord_lines(file, second, AniListSeries{.title = "Mushoku Tensei II: Isekai Ittara Honki Dasu"},
                      false) == DiscordLines{"Mushoku Tensei II: Isekai Ittara Honki Dasu", "Episode 5"});
  CHECK(discord_lines("Vacances 2024.mp4", std::nullopt, std::nullopt, false) ==
        DiscordLines{"Vacances 2024", ""});
}

TEST_CASE("Discord : la commande SET_ACTIVITY, montrée ou effacée", "[app][discord]") {
  const DiscordShown shown{.lines = {"Sousou no \"Frieren\"", "Episode 5"}, .start_ms = 1000, .end_ms = 5000};
  const std::string sent = discord_activity_command(shown, 42, "7");
  CHECK(sent.find(R"("cmd":"SET_ACTIVITY")") != std::string::npos);
  CHECK(sent.find(R"("pid":42)") != std::string::npos);
  CHECK(sent.find(R"("type":3)") != std::string::npos);
  CHECK(sent.find(R"("details":"Sousou no \"Frieren\"")") != std::string::npos);
  CHECK(sent.find(R"("timestamps":{"start":1000,"end":5000})") != std::string::npos);
  CHECK(sent.find(R"("large_image":"kirari")") != std::string::npos);
  CHECK(discord_activity_command(std::nullopt, 42, "8").find(R"("activity":null)") != std::string::npos);
}

TEST_CASE("Discord : un message, son en-tête petit-boutiste", "[app][discord]") {
  const std::string frame = discord_frame(DiscordOp::Frame, "{}");
  REQUIRE(frame.size() == 10);
  CHECK(frame.substr(0, 8) == std::string("\x01\x00\x00\x00\x02\x00\x00\x00", 8));
  const DiscordHeader header = discord_header(frame);
  CHECK(header.op == 1);
  CHECK(header.length == 2);
}

#ifndef _WIN32
namespace {

// A whole message read by the fake Discord.
std::string read_frame(int fd) {
  std::string head(8, '\0');
  if (!local_socket::read_exact(fd, head, std::chrono::milliseconds(2000))) return {};
  std::string body(discord_header(head).length, '\0');
  if (!local_socket::read_exact(fd, body, std::chrono::milliseconds(2000))) return {};
  return body;
}

}  // namespace

TEST_CASE("Discord : présentation et commande contre un faux Discord local", "[app][discord]") {
  const std::filesystem::path dir =
      kirari::test::scratch_root() / std::format("kirari-discord-{}", ::getpid());
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "discord-ipc-0";
  std::filesystem::remove(path);
  DiscordIpc ipc;
  const std::array<std::filesystem::path, 1> places{path};
  CHECK_FALSE(ipc.open("123", places));  // nobody listens

  local_socket::Fd server = local_socket::unix_socket();
  const auto address = local_socket::socket_address(path);
  REQUIRE(address);
  REQUIRE(::bind(server.get(), local_socket::as_sockaddr(*address), sizeof(sockaddr_un)) == 0);
  REQUIRE(::listen(server.get(), 1) == 0);
  std::string hello;
  std::string asked;
  std::jthread fake([&] {
    const local_socket::Fd client(::accept(server.get(), nullptr, nullptr));
    hello = read_frame(client.get());
    local_socket::write_all(client.get(),
                            discord_frame(DiscordOp::Frame, R"({"cmd":"DISPATCH","evt":"READY"})"));
    asked = read_frame(client.get());
    local_socket::write_all(client.get(), discord_frame(DiscordOp::Ping, "p"));  // a PING on the way
    local_socket::write_all(client.get(), discord_frame(DiscordOp::Frame, R"({"cmd":"SET_ACTIVITY"})"));
    read_frame(client.get());  // the PONG
  });
  REQUIRE(ipc.open("123", places));
  const auto answer = ipc.command(R"({"cmd":"SET_ACTIVITY"})");
  REQUIRE(answer);
  CHECK(*answer == R"({"cmd":"SET_ACTIVITY"})");
  fake.join();
  CHECK(hello == R"({"v":1,"client_id":"123"})");
  CHECK(asked == R"({"cmd":"SET_ACTIVITY"})");
  std::filesystem::remove_all(dir);
}
#endif
