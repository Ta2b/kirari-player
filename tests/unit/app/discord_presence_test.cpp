// The Discord activity (discord_presence.h) and the local channel (discord_ipc.h), against a fake Discord.
#include "app/play/session/discord_presence.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/system/discord_ipc.h"

#ifndef _WIN32
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>

#include "app/play/system/unix_socket.h"
#endif

using namespace kirari::app::play;

TEST_CASE("Discord: the season is written only if the title does not say it", "[app][discord]") {
  CHECK(title_says_season("Mushoku Tensei II: Isekai Ittara Honki Dasu", 2));
  CHECK(title_says_season("Spy x Family Season 2", 2));
  CHECK(title_says_season("Kaguya-sama wa Kokurasetai: Ultra Romantic 3rd", 3));
  CHECK(title_says_season("Oshi no Ko 2", 2));
  CHECK_FALSE(title_says_season("Sousou no Frieren", 2));
  CHECK_FALSE(title_says_season("86", 2));
  // Whole words: "cour" or "part" inside another word says nothing.
  CHECK_FALSE(title_says_season("Encouragement Club", 2));
  CHECK_FALSE(title_says_season("Counterpart Academy", 2));
  CHECK(title_says_season("Dr. Stone: Science Future Part 2", 2));
  CHECK(title_says_season("Bocchi 2nd Cour", 2));
}

TEST_CASE("Discord: a field is cut to 128 bytes, never inside a character", "[app][discord]") {
  CHECK(discord_field("Frieren") == "Frieren");
  const std::string long_ascii(200, 'a');
  CHECK(discord_field(long_ascii).size() == kDiscordFieldBytes);
  std::string japanese;
  for (int i = 0; i < 60; ++i) japanese += "\u846C";  // 3 bytes each
  const std::string cut = discord_field(japanese);
  CHECK(cut.size() == 126);
  CHECK(cut == japanese.substr(0, 126));
  const DiscordShown shown{.lines = {japanese, "Episode 1"}};
  const std::string sent = discord_activity_command(shown, 1, "1");
  CHECK(std::ranges::all_of(sent, [](char c) { return static_cast<unsigned char>(c) < 0x80; }));
}

// Discord refuses a whole activity for a field of a single character.
TEST_CASE("Discord: a title of one character is completed", "[app][discord]") {
  CHECK(discord_field("K") == "K\u200B");
  CHECK(discord_field(" K ") == "K\u200B");
  CHECK(discord_field("\u846C") == "\u846C\u200B");
  CHECK(discord_field("86") == "86");
  CHECK(discord_field("").empty());
  CHECK(discord_field("  ").empty());
}

TEST_CASE("Discord: the AniList title, otherwise the name's, otherwise the file", "[app][discord]") {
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
  CHECK(discord_lines("Holidays 2024.mp4", std::nullopt, std::nullopt, false) ==
        DiscordLines{"Holidays 2024", ""});
}

TEST_CASE("Discord: the SET_ACTIVITY command, shown or cleared", "[app][discord]") {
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

TEST_CASE("Discord: a message, its little-endian header", "[app][discord]") {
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

TEST_CASE("Discord: handshake and command against a fake local Discord", "[app][discord]") {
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

#ifndef _WIN32
namespace {

// The CPU time of the whole process, user and system.
std::chrono::milliseconds process_cpu() {
  rusage usage{};
  ::getrusage(RUSAGE_SELF, &usage);
  const auto ms = [](const timeval& t) {
    return std::chrono::milliseconds(static_cast<std::int64_t>(t.tv_sec) * 1000 + t.tv_usec / 1000);
  };
  return ms(usage.ru_utime) + ms(usage.ru_stime);
}

}  // namespace

TEST_CASE("Discord: without Discord running the presence thread sleeps", "[app][discord]") {
  const std::filesystem::path dir =
      kirari::test::scratch_root() / std::format("kirari-discord-idle-{}", ::getpid());
  std::filesystem::create_directories(dir);
  {
    DiscordPresence presence(std::vector<std::filesystem::path>{dir / "discord-ipc-0"});  // nobody there
    presence.show(DiscordShown{.lines = {"Sousou no Frieren", "Episode 5"}});
    std::this_thread::sleep_for(std::chrono::milliseconds(100));  // the first attempt
    const auto before = process_cpu();
    std::this_thread::sleep_for(std::chrono::seconds(1));
    presence.show(DiscordShown{.lines = {"Sousou no Frieren", "Episode 6"}});  // a change, still no Discord
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    CHECK(process_cpu() - before < std::chrono::milliseconds(200));
  }
  std::filesystem::remove_all(dir);
}

TEST_CASE("Discord: a peer that trickles its answer does not hold the thread", "[app][discord]") {
  const std::filesystem::path dir =
      kirari::test::scratch_root() / std::format("kirari-discord-slow-{}", ::getpid());
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "discord-ipc-0";
  std::filesystem::remove(path);
  local_socket::Fd server = local_socket::unix_socket();
  const auto address = local_socket::socket_address(path);
  REQUIRE(address);
  REQUIRE(::bind(server.get(), local_socket::as_sockaddr(*address), sizeof(sockaddr_un)) == 0);
  REQUIRE(::listen(server.get(), 1) == 0);
  std::atomic<bool> done{false};
  std::jthread fake([&] {
    const local_socket::Fd client(::accept(server.get(), nullptr, nullptr));
    read_frame(client.get());
    // A 1 MB body announced, then one byte every 300 ms: each byte comes within the 2 s of one read.
    const std::string frame = discord_frame(DiscordOp::Frame, std::string(1U << 20U, 'x'));
    local_socket::write_all(client.get(), std::string_view(frame).substr(0, 8));
    for (std::size_t i = 8; i < 40 && !done; ++i) {
      local_socket::write_all(client.get(), std::string_view(frame).substr(i, 1));
      std::this_thread::sleep_for(std::chrono::milliseconds(300));
    }
  });
  DiscordIpc ipc;
  const std::array<std::filesystem::path, 1> places{path};
  const auto start = std::chrono::steady_clock::now();
  CHECK_FALSE(ipc.open("123", places));
  CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(3));
  done = true;
  fake.join();
  std::filesystem::remove_all(dir);
}
#endif
