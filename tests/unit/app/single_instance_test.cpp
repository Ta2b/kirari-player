#include "app/play/player/single_instance.h"

#include <array>
#include <chrono>
#include <filesystem>
#include <format>
#include <future>
#include <optional>
#include <stop_token>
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

TEST_CASE("Single instance: a second launch passes its video to the first, which receives it as dropped",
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

// Two versions of the player meet on this name: a new one hands its files to an older one still open.
TEST_CASE("Single instance: the name of the socket does not change with the version", "[app][instance]") {
  CHECK(instance_key("/home/me/.config/kirari") == "kirari-b3e792b7271a6da8");
}

TEST_CASE("Single instance: the activation token follows the files, readable by an older player (C34-15)",
          "[app][instance]") {
  const std::string message = instance_message({"/a.mkv", "/b.mkv"}, "token-42");
  CHECK(instance_message_files(message) == std::vector<std::string>{"/a.mkv", "/b.mkv"});
  CHECK(instance_message_token(message) == "token-42");
  CHECK(message.ends_with("\n\n"));  // an older player takes it as complete
  // Without a file (the icon launched again), the token goes through too.
  const std::string alone = instance_message({}, "token-7");
  CHECK(instance_message_files(alone).empty());
  CHECK(instance_message_token(alone) == "token-7");
  // Without a token, the previous message, to the byte.
  CHECK(instance_message({"/a.mkv"}) == "/a.mkv\n\n");
  CHECK(instance_message_token("/a.mkv\n\n").empty());
  CHECK(instance_message_token("/a.mkv\n\nactivation=cut").empty());
  // Received by push_forwarded_files, the token is taken once by the window.
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  CHECK(push_forwarded_files({"/a.mkv"}, "token-9"));
  CHECK(take_forwarded_activation() == "token-9");
  CHECK(take_forwarded_activation().empty());
  SDL_Quit();
}

TEST_CASE("Single instance: a message of more than 64 files keeps all its paths until they are read",
          "[app][instance]") {
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
  std::vector<std::string> files;
  for (int i = 0; i < 100; ++i) files.push_back(std::format("/season/episode-{:03}.mkv", i));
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

TEST_CASE("Single instance: two messages of 40 files received before the queue is read keep their paths",
          "[app][instance]") {
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
  std::vector<std::string> files;
  // Names long enough to leave std::string's small buffer: a freed text would show.
  for (int i = 0; i < 80; ++i)
    files.push_back(
        std::format("/season{}/episode-{:03}-with-a-name-long-enough-for-the-heap.mkv", 1 + i / 40, i));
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

TEST_CASE("Single instance: two simultaneous launches, only one takes the place (A19-13)",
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

TEST_CASE("F19-02: eight simultaneous launches while the holder starts all forward to it",
          "[app][instance]") {
  // Explorer starts one launch per selected file; the first player's SDL is not ready yet. Under Windows,
  // three attempts on the single pipe instance let the losers open their own window.
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-instance-season";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::string key = instance_key(dir);
  InstanceClaim holder = claim_instance(dir, key, {});
  REQUIRE(holder.listener != nullptr);
  constexpr int kLaunches = 8;
  std::vector<std::future<InstanceClaim>> launches;
  for (int i = 0; i < kLaunches; ++i)
    launches.push_back(std::async(std::launch::async, [&dir, &key, i] {
      return claim_instance(dir, key, {std::format("e{}.mkv", i)});
    }));
  std::this_thread::sleep_for(std::chrono::seconds(2));
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  int forwarded = 0;
  for (auto& launch : launches) {
    InstanceClaim claim = launch.get();
    if (claim.forwarded) ++forwarded;
    CHECK(claim.listener == nullptr);
  }
  CHECK(forwarded == kLaunches);
  holder.listener.reset();
  SDL_Quit();
  std::filesystem::remove_all(dir);
}

#ifndef _WIN32
TEST_CASE("Single instance: a client that sends a byte now and then does not hold the closing (E56-03)",
          "[app][instance]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-instance-drip";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  auto claim = claim_instance(dir, instance_key(dir), {});
  REQUIRE(claim.listener != nullptr);
  const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  REQUIRE(fd >= 0);
  sockaddr_un address{};
  address.sun_family = AF_UNIX;
  const std::string text = (dir / "instance.sock").string();
  REQUIRE(text.size() < sizeof(address.sun_path));
  std::memcpy(static_cast<char*>(address.sun_path), text.c_str(), text.size() + 1);
  REQUIRE(::connect(fd, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0);
  // A byte every 500 ms for 6 s, never the end of a message: each wait used to start over for 2 s.
  std::jthread drip([fd](const std::stop_token& stop) {
    for (int i = 0; i < 12 && !stop.stop_requested(); ++i) {
      ::send(fd, "x", 1, MSG_NOSIGNAL);
      std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(700));
  const auto start = std::chrono::steady_clock::now();
  claim.listener.reset();
  CHECK(std::chrono::steady_clock::now() - start < std::chrono::milliseconds(1500));
  drip.request_stop();
  drip.join();
  ::close(fd);
  std::filesystem::remove_all(dir);
}

TEST_CASE("Single instance: a socket left by a player stopped dead is taken over (A19-13)",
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

TEST_CASE("C31-03: a relaunched player does not pass its video to the old one that still holds the channel",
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

TEST_CASE("Single instance: a launch that waits for an installation keeps the videos it receives",
          "[app][instance]") {
  REQUIRE(SDL_WasInit(SDL_INIT_EVENTS) == 0);  // nothing is loaded before the installation is over
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-instance-installing";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::string key = instance_key(dir);
  auto waiting = claim_instance(dir, key, {"/x/a.mkv"});
  REQUIRE(waiting.listener != nullptr);
  std::vector<std::string> expected{"/films/b.mkv"};
  CHECK(claim_instance(dir, key, {"/films/b.mkv"}).forwarded);
  keep_files_for_relaunch();
  SECTION("The next ones too, one after the other, however long the installation lasts") {
    CHECK(claim_instance(dir, key, {"/series/c.mkv"}).forwarded);
    CHECK(claim_instance(dir, key, {"/films/d.mkv"}).forwarded);
    expected.insert(expected.end(), {"/series/c.mkv", "/films/d.mkv"});
  }
  SECTION("Received as the wait ends") {}
  waiting.listener.reset();
  CHECK(take_left_files() == expected);
  CHECK(take_left_files().empty());
  std::filesystem::remove_all(dir);
}

TEST_CASE("Single instance: a video received just before the wait for an installation is kept at once",
          "[app][instance]") {
  REQUIRE(SDL_WasInit(SDL_INIT_EVENTS) == 0);
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-instance-install-starts";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::string key = instance_key(dir);
  // A folder no other test opens: the process keeps the last gesture, whose videos would lead this one.
  auto waiting = claim_instance(dir, key, {"/install/ep1.mkv"});
  REQUIRE(waiting.listener != nullptr);
  auto next = std::async(std::launch::async, [&] { return claim_instance(dir, key, {"/install/ep2.mkv"}); });
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  keep_files_for_relaunch();
  // Later than a second after the first, it would play in its place (opened_together.h).
  CHECK(next.wait_for(std::chrono::milliseconds(700)) == std::future_status::ready);
  CHECK(next.get().forwarded);
  waiting.listener.reset();
  CHECK(take_left_files() == std::vector<std::string>{"/install/ep2.mkv"});
  std::filesystem::remove_all(dir);
}

TEST_CASE("Single instance: a relaunched player gives way to the one the user opened in between",
          "[app][instance]") {
  // The channel went free between the old player and this one, and a double click took it: started alone
  // after ten seconds, the relaunched player was a second window on the same settings.
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-instance-gives-way";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::string key = instance_key(dir);
  auto opened = claim_instance(dir, key, {});
  REQUIRE(opened.listener != nullptr);
  const auto start = std::chrono::steady_clock::now();
  const auto relaunched = claim_instance(dir, key, {"/x/a.mkv"}, /*take_over=*/true);
  CHECK(relaunched.forwarded);
  CHECK(relaunched.listener == nullptr);
  CHECK(std::chrono::steady_clock::now() - start < kTakeOverWait);
  // The window comes to the front; its video is not replaced.
  CHECK(take_left_files().empty());
  opened.listener.reset();
  SDL_Quit();
  std::filesystem::remove_all(dir);
}

TEST_CASE("Single instance: a player that leaves to start again keeps the files it receives",
          "[app][instance]") {
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-instance-restarts";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::string key = instance_key(dir);
  auto leaving = claim_instance(dir, key, {});
  REQUIRE(leaving.listener != nullptr);
  REQUIRE(push_forwarded_files({"/x/ep2.mkv"}));  // in the queue of a loop that has just ended
  keep_files_for_relaunch();
  mark_instance_closing();
  // Before: "closing", and the launch became a second player beside the one that came back.
  const auto next = claim_instance(dir, key, {"/x/ep1.mkv"});
  CHECK(next.forwarded);
  // A season opened with one gesture: the last file left is the one that comes back, its first episode.
  CHECK(claim_instance(dir, key, {"/x/ep3.mkv"}).forwarded);
  CHECK(claim_instance(dir, key, {"/x/ep1.ass"}).forwarded);
  // The channel is still held when a frozen closing takes them: nobody would take a later one.
  CHECK(take_left_files() == std::vector<std::string>{"/x/ep2.mkv", "/x/ep1.mkv", "/x/ep1.ass"});
  auto later = std::async(std::launch::async, [&] { return claim_instance(dir, key, {"/x/c.mkv"}); });
  CHECK(later.wait_for(std::chrono::milliseconds(300)) == std::future_status::timeout);
  leaving.listener.reset();
  CHECK_FALSE(later.get().forwarded);
  CHECK(take_left_files().empty());
  SDL_Quit();
  std::filesystem::remove_all(dir);
}

// The player leaves its loop (closing, relaunch) but holds the channel through its teardown: a file sent then
// went into a queue nobody reads, answered "ok" (E19-01, E51-01, E52-05). Now the launch waits for the
// channel and opens its own window.
TEST_CASE("Single instance: a launch after the player left its loop is not acknowledged (E19-01)",
          "[app][instance]") {
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-instance-closing";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::string key = instance_key(dir);
  auto closing = claim_instance(dir, key, {});
  REQUIRE(closing.listener != nullptr);
  mark_instance_closing();
  // The teardown ends a little later, and the channel goes with it.
  auto leaving = std::async(std::launch::async, [&closing] {
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    closing.listener.reset();
  });
  const auto start = std::chrono::steady_clock::now();
  auto next = claim_instance(dir, key, {"/x/b.mkv"});
  leaving.get();
  CHECK_FALSE(next.forwarded);
  CHECK(next.listener != nullptr);  // the next launch holds the channel
  CHECK(std::chrono::steady_clock::now() - start < kTakeOverWait);
  SDL_Event event{};
  bool dropped = false;
  while (SDL_PollEvent(&event))
    dropped = dropped || (event.type == SDL_EVENT_DROP_FILE && event.drop.data != nullptr &&
                          std::string_view(event.drop.data) == "/x/b.mkv");
  CHECK_FALSE(dropped);
  // The new holder takes files as usual.
  const auto third = claim_instance(dir, key, {"/x/c.mkv"});
  CHECK(third.forwarded);
  next.listener.reset();
  SDL_Quit();
  std::filesystem::remove_all(dir);
}

// The holder's destruction joins its listening thread: a launch that connects meanwhile is cut without an
// answer.
TEST_CASE("Single instance: a launch during the listener's destruction claims the channel",
          "[app][instance]") {
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-instance-destroyed";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::string key = instance_key(dir);
  for (int attempt = 0; attempt < 6; ++attempt) {
    auto closing = claim_instance(dir, key, {});
    REQUIRE(closing.listener != nullptr);
    mark_instance_closing();
    auto leaving = std::async(std::launch::async, [&closing] { closing.listener.reset(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(10 * attempt));
    auto next = claim_instance(dir, key, {"/x/b.mkv"});
    leaving.get();
    CHECK_FALSE(next.forwarded);
    CHECK(next.listener != nullptr);
    CHECK(next.alone.empty());
  }
  SDL_Quit();
  std::filesystem::remove_all(dir);
}

#ifndef _WIN32
// Several launches during an update: the one that took the channel first restarts on the new files, and cuts
// the others as the old player did.
TEST_CASE("Single instance: a launch cut by two players in turn still claims the channel",
          "[app][instance]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-instance-cut-twice";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::string text = (dir / "instance.sock").string();
  const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  REQUIRE(fd >= 0);
  sockaddr_un address{};
  address.sun_family = AF_UNIX;
  REQUIRE(text.size() < sizeof(address.sun_path));
  std::memcpy(static_cast<char*>(address.sun_path), text.c_str(), text.size() + 1);
  REQUIRE(::bind(fd, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0);
  REQUIRE(::listen(fd, 4) == 0);
  auto leaving = std::async(std::launch::async, [fd, &text] {
    for (int player = 0; player < 2; ++player) ::close(::accept(fd, nullptr, nullptr));
    ::unlink(text.c_str());
    ::close(fd);
  });
  auto next = claim_instance(dir, instance_key(dir), {"/x/b.mkv"});
  CHECK_FALSE(next.forwarded);
  CHECK(next.listener != nullptr);
  CHECK(next.alone.empty());
  if (next.listener == nullptr) {  // the second player still waits for a connection
    const int unblock = ::socket(AF_UNIX, SOCK_STREAM, 0);
    ::connect(unblock, reinterpret_cast<const sockaddr*>(&address), sizeof(address));
    ::close(unblock);
  }
  leaving.get();
  next.listener.reset();
  std::filesystem::remove_all(dir);
}

// The claim comes before the log file: the caller writes the reason there.
TEST_CASE("Single instance: a launch that cannot take the channel says why", "[app][instance]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / std::string(120, 'k');
  const auto claim = claim_instance(dir, instance_key(dir), {});
  CHECK_FALSE(claim.forwarded);
  CHECK(claim.listener == nullptr);
  CHECK(claim.alone.contains("socket path too long"));
}

// A message cut (size limit, sender gone mid-way) loses the paths after the cut: it is not acknowledged, the
// sender opens its own window (E19-04).
TEST_CASE("Single instance: a cut message is not acknowledged (E19-04)", "[app][instance]") {
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-instance-cut";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  auto holder = claim_instance(dir, instance_key(dir), {});
  REQUIRE(holder.listener != nullptr);
  const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  REQUIRE(fd >= 0);
  sockaddr_un address{};
  address.sun_family = AF_UNIX;
  const std::string text = (dir / "instance.sock").string();
  REQUIRE(text.size() < sizeof(address.sun_path));
  std::memcpy(static_cast<char*>(address.sun_path), text.c_str(), text.size() + 1);
  REQUIRE(::connect(fd, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0);
  const std::string cut = "/x/a.mkv\n/x/b.m";  // without the empty line that ends a message
  REQUIRE(::send(fd, cut.data(), cut.size(), 0) == static_cast<ssize_t>(cut.size()));
  ::shutdown(fd, SHUT_WR);
  std::array<char, 16> reply{};
  const ssize_t got = ::recv(fd, reply.data(), reply.size(), 0);  // the server closes without a word
  CHECK(got <= 0);
  ::close(fd);
  holder.listener.reset();
  SDL_Quit();
  std::filesystem::remove_all(dir);
}
#endif

TEST_CASE("Single instance: the options of everyday use share the instance (D19-01)", "[app][instance]") {
  const std::array<std::string_view, 2> fullscreen{"--fullscreen", "a.mkv"};
  const std::array<std::string_view, 4> shortcut{"--window=1280x720", "--mute", "--start", "90"};
  const std::array<std::string_view, 3> relaunched{"--relaunched=settings", "--no-resume", "a.mkv"};
  CHECK(shares_instance(fullscreen));
  CHECK(shares_instance(shortcut));
  CHECK(shares_instance(relaunched));
  // Scripted runs, trials and tools keep their own process.
  const std::array<std::string_view, 2> snapshot{"--snapshot=x.ppm", "a.mkv"};
  const std::array<std::string_view, 2> trial{"--fullscreen", "--vk-no-matrix"};
  const std::array<std::string_view, 2> wizard{"--first-run", "a.mkv"};
  CHECK_FALSE(shares_instance(snapshot));
  CHECK_FALSE(shares_instance(trial));
  CHECK_FALSE(shares_instance(wizard));
  // After "--", only files.
  const std::array<std::string_view, 2> files{"--", "--keys.mkv"};
  CHECK(shares_instance(files));
}

TEST_CASE("F19-01: --log-debug and the other diagnostic options stay the user's player", "[app][instance]") {
  // Support asks for "kirari --log-debug": the session reproduced goes to kirari.log, with its crash mark.
  const std::array<std::string_view, 2> log_debug{"--log-debug", "a.mkv"};
  const std::array<std::string_view, 3> diagnostics{"--sdr", "--no-kernel-check", "--software-gpu"};
  const std::array<std::string_view, 2> debug{"--debug", "--fullscreen"};
  CHECK(shares_instance(log_debug));
  CHECK(shares_instance(diagnostics));
  CHECK(shares_instance(debug));
  // The measurement the README asks testers for: a crash of it must reach the next report.
  const std::array<std::string_view, 4> measured{"--debug", "--vk-autotune", "--stats=stats.csv", "a.mkv"};
  CHECK(shares_instance(measured));
  // A scripted run with them stays scripted.
  const std::array<std::string_view, 3> scripted{"--log-debug", "--seconds=3", "a.mkv"};
  CHECK_FALSE(shares_instance(scripted));
}

TEST_CASE("A removed option, without effect, leaves the launch the user's player", "[app][instance]") {
  const std::array<std::string_view, 2> shortcut{"--precise-wait", "a.mkv"};
  const std::array<std::string_view, 2> with_value{"--rife-calm-model=calm.onnx", "a.mkv"};
  const std::array<std::string_view, 3> value_apart{"--anime-highlights", "120", "a.mkv"};
  CHECK(shares_instance(shortcut));
  CHECK(shares_instance(with_value));
  CHECK(shares_instance(value_apart));
  // Next to a scripted option, the run stays scripted; a name that only starts like one is not removed.
  const std::array<std::string_view, 2> scripted{"--precise-wait", "--seconds=3"};
  const std::array<std::string_view, 1> close{"--rife-calm-models=calm.onnx"};
  CHECK_FALSE(shares_instance(scripted));
  CHECK_FALSE(shares_instance(close));
}
