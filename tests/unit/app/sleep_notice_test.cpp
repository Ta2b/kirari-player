// The announced sleep goes to the main thread, which pauses before it arrives.
#include "app/play/player/sleep_notice.h"

#include <atomic>
#include <chrono>
#include <future>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#if defined(__linux__)
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include "app/play/player/pumped_task.h"
#endif

namespace kirari::app::play {
namespace {

using namespace std::chrono_literals;

void count(void* context) {
  ++*static_cast<std::atomic<int>*>(context);
}

}  // namespace

TEST_CASE("B31-01: the announced sleep wakes the loop and waits for its pause", "[sleep]") {
  std::atomic<int> wakes{0};
  SleepGate gate(&count, &wakes);
  CHECK_FALSE(gate.take());
  // The system thread announces the sleep and waits.
  auto announced = std::async(std::launch::async, [&] { return gate.announce(2000ms); });
  while (wakes.load() == 0) std::this_thread::sleep_for(1ms);
  // The loop, woken, takes the announcement once, pauses, then returns.
  CHECK(gate.take());
  CHECK_FALSE(gate.take());
  CHECK(announced.wait_for(20ms) == std::future_status::timeout);  // not before the pause
  gate.ready();
  CHECK(announced.get());
}

TEST_CASE("B31-01: a loop that does not answer does not hold back the sleep", "[sleep]") {
  SleepGate gate(nullptr, nullptr);
  const auto start = std::chrono::steady_clock::now();
  CHECK_FALSE(gate.announce(30ms));
  CHECK(std::chrono::steady_clock::now() - start < 1s);
  CHECK_FALSE(gate.take());  // the expired announcement no longer applies on waking
}

TEST_CASE("C2-10: a second sleep waits for its own pause, not the first one's", "[sleep]") {
  std::atomic<int> wakes{0};
  SleepGate gate(&count, &wakes);
  auto first = std::async(std::launch::async, [&] { return gate.announce(2000ms); });
  while (wakes.load() == 0) std::this_thread::sleep_for(1ms);
  CHECK(gate.take());
  gate.ready();
  CHECK(first.get());
  // The first sleep's pause does not apply to the second: without a new pause, the announcement expires.
  CHECK_FALSE(gate.announce(30ms));
}

TEST_CASE("C29-06: a wake-up reported by the system is taken once and wakes the loop", "[sleep]") {
  std::atomic<int> wakes{0};
  SleepGate gate(&count, &wakes);
  CHECK_FALSE(gate.take_resumed());
  gate.resumed();  // sleep cancelled: lid reopened, a program prevented it
  CHECK(wakes.load() == 1);
  CHECK(gate.take_resumed());
  CHECK_FALSE(gate.take_resumed());
}

TEST_CASE("Sleep: once playback has ended, an announcement neither waits nor wakes the loop", "[sleep]") {
  std::atomic<int> wakes{0};
  SleepGate gate(&count, &wakes);
  auto announced = std::async(std::launch::async, [&] { return gate.announce(20s); });
  while (wakes.load() == 0) std::this_thread::sleep_for(1ms);
  gate.close();
  CHECK(announced.wait_for(5s) == std::future_status::ready);
  gate.resumed();
  gate.announce(20s);
  CHECK(wakes.load() == 1);
}

#if defined(__linux__)

// A D-Bus daemon that accepts the connection and never answers: sd-bus waits for it up to 90 s.
TEST_CASE("Sleep: a system bus that does not answer holds neither the start nor the end of playback",
          "[sleep]") {
  void* systemd = dlopen("libsystemd.so.0", RTLD_NOW | RTLD_LOCAL);
  if (systemd == nullptr) SKIP("no libsystemd: the player listens to nothing");
  const std::string path =
      (std::filesystem::temp_directory_path() / ("kirari-bus-" + std::to_string(getpid()))).string();
  std::filesystem::remove(path);
  sockaddr_un address{};
  address.sun_family = AF_UNIX;
  REQUIRE(path.size() < sizeof(address.sun_path));
  std::memcpy(address.sun_path, path.c_str(), path.size() + 1);
  const int silent = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  REQUIRE(silent >= 0);
  REQUIRE(bind(silent, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0);
  REQUIRE(listen(silent, 4) == 0);
  REQUIRE(setenv("DBUS_SYSTEM_BUS_ADDRESS", ("unix:path=" + path).c_str(), 1) == 0);
  // Without the bound, the test would last as long as sd-bus waits: the daemon goes away before.
  std::atomic<bool> gone{false};
  std::jthread rescue([&](const std::stop_token& stop) {
    for (int i = 0; i < 1000 && !stop.stop_requested(); ++i) std::this_thread::sleep_for(10ms);
    gone = true;
    shutdown(silent, SHUT_RDWR);
    close(silent);
  });

  const auto begun = std::chrono::steady_clock::now();
  std::chrono::steady_clock::duration opened{};
  {
    const SleepNotice notice(nullptr, nullptr);
    opened = std::chrono::steady_clock::now() - begun;
    pollfd asked{.fd = silent, .events = POLLIN, .revents = 0};
    CHECK(poll(&asked, 1, 5000) == 1);  // the thread really is talking to this bus
  }
  CHECK(opened < 2s);
  CHECK(std::chrono::steady_clock::now() - begun < 8s);
  CHECK_FALSE(gone.load());
  rescue.request_stop();
  rescue.join();
  CHECK(settle_abandoned_threads(10s));  // the daemon gone, the thread left behind ends
  unsetenv("DBUS_SYSTEM_BUS_ADDRESS");
  std::filesystem::remove(path);
  dlclose(systemd);
}

#endif

}  // namespace kirari::app::play
