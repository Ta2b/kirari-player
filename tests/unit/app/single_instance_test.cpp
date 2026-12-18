#include "app/play/player/single_instance.h"

#include <array>
#include <chrono>
#include <filesystem>
#include <format>
#include <future>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_init.h>
#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"

#ifndef _WIN32
#include <cstring>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#endif

using namespace kirari::app::play;

TEST_CASE("Instance unique : un second lancement passe sa vidéo au premier, qui la reçoit comme glissée",
          "[app][instance]") {
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-instance-test";
  std::filesystem::create_directories(dir);
  const std::string key = instance_key(dir);
  auto first = claim_instance(dir, key, {});
  REQUIRE(first.listener != nullptr);
  CHECK_FALSE(first.forwarded);
  const auto second = claim_instance(dir, key, {"/vidéos/épisode 1.mkv"});
  CHECK(second.forwarded);
  std::optional<std::string> received;
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!received && std::chrono::steady_clock::now() < until) {
    SDL_Event event;
    if (SDL_WaitEventTimeout(&event, 50) && event.type == SDL_EVENT_DROP_FILE &&
        std::string_view(event.drop.source) == kForwardedDrop)
      received = event.drop.data;
  }
  CHECK(received == "/vidéos/épisode 1.mkv");
  first.listener.reset();
  SDL_Quit();
  const std::array<std::string_view, 1> plain{"film.mkv"};
  const std::array<std::string_view, 2> scripted{"film.mkv", "--keys=1:p"};
  CHECK(shares_instance(plain));
  CHECK_FALSE(shares_instance(scripted));
}

TEST_CASE(
    "Instance unique : le jeton d'activation suit les fichiers, lisible par un lecteur plus ancien (C34-15)",
    "[app][instance]") {
  const std::string message = instance_message({"/a.mkv", "/b.mkv"}, "jeton-42");
  CHECK(instance_message_files(message) == std::vector<std::string>{"/a.mkv", "/b.mkv"});
  CHECK(instance_message_token(message) == "jeton-42");
  CHECK(message.ends_with("\n\n"));  // an older player takes it as complete
  // Without a file (the icon launched again), the token goes through too.
  const std::string alone = instance_message({}, "jeton-7");
  CHECK(instance_message_files(alone).empty());
  CHECK(instance_message_token(alone) == "jeton-7");
  // Without a token, the previous message, to the byte.
  CHECK(instance_message({"/a.mkv"}) == "/a.mkv\n\n");
  CHECK(instance_message_token("/a.mkv\n\n").empty());
  CHECK(instance_message_token("/a.mkv\n\nactivation=coupé").empty());
  // Received by push_forwarded_files, the token is taken once by the window.
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  CHECK(push_forwarded_files({"/a.mkv"}, "jeton-9"));
  CHECK(take_forwarded_activation() == "jeton-9");
  CHECK(take_forwarded_activation().empty());
  SDL_Quit();
}

TEST_CASE("Instance unique : un message de plus de 64 fichiers garde tous ses chemins jusqu'à leur lecture",
          "[app][instance]") {
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
  std::vector<std::string> files;
  for (int i = 0; i < 100; ++i) files.push_back(std::format("/saison/episode-{:03}.mkv", i));
  REQUIRE(push_forwarded_files(files, {}));
  SDL_Event event{};
  int read = 0;
  while (SDL_PollEvent(&event)) {
    if (event.type != SDL_EVENT_DROP_FILE) continue;
    CHECK(std::string_view(event.drop.data) == files[static_cast<std::size_t>(read)]);
    ++read;
  }
  CHECK(read == 100);
  SDL_Quit();
}

TEST_CASE(
    "Instance unique : deux messages de 40 fichiers reçus avant la lecture de la file gardent leurs chemins",
    "[app][instance]") {
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
  std::vector<std::string> files;
  // Names long enough to leave std::string's small buffer: a freed text would show.
  for (int i = 0; i < 80; ++i)
    files.push_back(
        std::format("/saison{}/episode-{:03}-avec-un-nom-assez-long-pour-le-tas.mkv", 1 + i / 40, i));
  REQUIRE(push_forwarded_files(std::vector(files.begin(), files.begin() + 40), {}));
  REQUIRE(push_forwarded_files(std::vector(files.begin() + 40, files.end()), {}));
  SDL_Event event{};
  int read = 0;
  while (SDL_PollEvent(&event)) {
    if (event.type != SDL_EVENT_DROP_FILE) continue;
    CHECK(std::string_view(event.drop.data) == files[static_cast<std::size_t>(read)]);
    ++read;
  }
  CHECK(read == 80);
  SDL_Quit();
}

TEST_CASE("Instance unique : deux lancements simultanés, un seul prend la place (A19-13)",
          "[app][instance]") {
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-instance-race";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::string key = instance_key(dir);
  auto a = std::async(std::launch::async, [&] { return claim_instance(dir, key, {"a.mkv"}); });
  auto b = std::async(std::launch::async, [&] { return claim_instance(dir, key, {"b.mkv"}); });
  InstanceClaim first = a.get();
  InstanceClaim second = b.get();
  const int listeners = (first.listener != nullptr ? 1 : 0) + (second.listener != nullptr ? 1 : 0);
  CHECK(listeners == 1);
  CHECK(first.forwarded != second.forwarded);
  first.listener.reset();
  second.listener.reset();
  SDL_Quit();
  std::filesystem::remove_all(dir);
}

#ifndef _WIN32
TEST_CASE("Instance unique : un socket resté d'un lecteur arrêté net est repris (A19-13)",
          "[app][instance]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-instance-stale";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  {
    // A socket bound then abandoned without being removed, like a killed player's.
    const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    REQUIRE(fd >= 0);
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    const std::string text = (dir / "instance.sock").string();
    REQUIRE(text.size() < sizeof(address.sun_path));
    std::memcpy(static_cast<char*>(address.sun_path), text.c_str(), text.size() + 1);
    REQUIRE(::bind(fd, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0);
    ::close(fd);
  }
  const std::string key = instance_key(dir);
  auto claim = claim_instance(dir, key, {"film.mkv"});
  CHECK(claim.listener != nullptr);
  CHECK_FALSE(claim.forwarded);
  claim.listener.reset();
  std::filesystem::remove_all(dir);
}
#endif

TEST_CASE("C31-03 : un lecteur relancé ne passe pas sa vidéo à l'ancien qui tient encore le canal",
          "[app][instance]") {
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-instance-takeover";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::string key = instance_key(dir);
  auto old = claim_instance(dir, key, {});
  REQUIRE(old.listener != nullptr);
  // The old player, frozen on the GPU, exits a little after restarting this one.
  auto leaving = std::async(std::launch::async, [&old] {
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    old.listener.reset();
  });
  const auto start = std::chrono::steady_clock::now();
  auto relaunched = claim_instance(dir, key, {"/vidéos/épisode 1.mkv"}, /*take_over=*/true);
  leaving.get();
  CHECK_FALSE(relaunched.forwarded);  // before: the video went to the old one, which died with it
  CHECK(relaunched.listener != nullptr);
  CHECK(std::chrono::steady_clock::now() - start < kTakeOverWait);
  relaunched.listener.reset();
  SDL_Quit();
}
