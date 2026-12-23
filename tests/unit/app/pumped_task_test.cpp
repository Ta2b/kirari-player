#include "app/play/player/pumped_task.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <future>
#include <memory>
#include <thread>
#include <vector>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_hints.h>
#include <SDL3/SDL_init.h>
#include <catch2/catch_test_macros.hpp>

#include "../../support/machine_lag.h"
#include "../../support/scratch_dir.h"
#include "app/play/player/player_engines.h"
#include "app/play/player/single_instance.h"

using namespace kirari;
using namespace kirari::app::play;

TEST_CASE("run_pumped_for: a read that no longer answers returns at the end of the timeout (P2.15)",
          "[app][pumped]") {
  const auto start = std::chrono::steady_clock::now();
  const auto slow = run_pumped_for<int>("lent", std::chrono::milliseconds(200), false, [] {
    std::this_thread::sleep_for(std::chrono::seconds(2));  // a silent network share
    return 1;
  });
  REQUIRE_FALSE(slow);
  CHECK(slow.error().code == RefusalCode::IoFailed);
  CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(1));
  const auto quick = run_pumped_for<int>("quick", std::chrono::seconds(5), false, [] { return 7; });
  REQUIRE(quick);
  CHECK(*quick == 7);
}

TEST_CASE("run_pumped_for: abandoned probes are kept, bounded, then awaited (A30-05)", "[app][pumped]") {
  REQUIRE(settle_abandoned_threads(std::chrono::seconds(5)));  // the previous case's one has finished
  std::atomic<bool> release = false;
  const auto blocked = [&release] {
    while (!release.load()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    return 1;
  };
  for (std::size_t i = 0; i < kMaxAbandonedThreads; ++i)
    CHECK_FALSE(run_pumped_for<int>("mute", std::chrono::milliseconds(20), false, blocked));
  CHECK(abandoned_running() == kMaxAbandonedThreads);
  // One more: refused at once, without an extra thread or descriptor.
  const auto start = std::chrono::steady_clock::now();
  const auto refused = run_pumped_for<int>("mute", std::chrono::seconds(5), false, blocked);
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::IoFailed);
  CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(1));
  CHECK_FALSE(settle_abandoned_threads(std::chrono::milliseconds(50)));  // exit does not wait for them
  release = true;
  CHECK(settle_abandoned_threads(std::chrono::seconds(5)));  // returned: joined
  CHECK(abandoned_running() == 0);
}

// A file opened on a share that fell silent: closing it waits for the share too.
TEST_CASE("An abandoned probe whose result is slow to close does not hold the window's thread",
          "[app][pumped]") {
  REQUIRE(settle_abandoned_threads(std::chrono::seconds(5)));
  using File = std::shared_ptr<const int>;
  const auto late = run_pumped_for<File>("share", std::chrono::milliseconds(20), false, [] {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    return File(new int(1), [](const int* file) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1500));
      delete file;
    });
  });
  REQUIRE_FALSE(late);
  const kirari::test::MachineLag lag;
  auto longest = std::chrono::steady_clock::duration::zero();
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  for (bool running = true; running && std::chrono::steady_clock::now() < until;) {
    const auto asked = std::chrono::steady_clock::now();
    running = abandoned_running() != 0;
    longest = std::max(longest, std::chrono::steady_clock::now() - asked);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  CHECK(abandoned_running() == 0);
  CHECK(longest < std::chrono::milliseconds(500) + lag.total());
}

TEST_CASE("C30-02, C33-05: a blocked background thread does not make a file probe be refused",
          "[app][pumped]") {
  REQUIRE(settle_abandoned_threads(std::chrono::seconds(5)));
  std::atomic<bool> release = false;
  // Early subtitles and pre-analysis stuck on a silent NAS: abandoned as background threads.
  for (int i = 0; i < 3; ++i) {
    std::jthread stuck([&release] {
      while (!release.load()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    });
    abandon_thread(std::move(stuck), [&release] { return release.load(); });
  }
  CHECK(abandoned_running(Abandoned::Background) == 3);
  CHECK(abandoned_running(Abandoned::Probe) == 0);
  // The next local video is probed (before: "3 essais précédents ne répondent toujours pas").
  const auto probe = run_pumped_for<int>("probe", std::chrono::seconds(5), false, [] { return 4; });
  REQUIRE(probe);
  CHECK(*probe == 4);
  release = true;
  CHECK(settle_abandoned_threads(std::chrono::seconds(5)));
}

TEST_CASE("C18-01: a probe started early is awaited later, its timeout counted from the start",
          "[app][pumped]") {
  auto task = PumpedTask<int>::start("probe", true, [] {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    return 9;
  });
  REQUIRE(task);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));  // the screen's opening
  const auto start = std::chrono::steady_clock::now();
  const auto got = task->wait(std::chrono::seconds(5), false, false);
  REQUIRE(got);
  CHECK(*got == 9);
  CHECK(std::chrono::steady_clock::now() - start < std::chrono::milliseconds(500));
  // Awaited past its timeout, it had ended before: its result, not a refusal.
  auto late = PumpedTask<int>::start("probe", true, [] { return 7; });
  REQUIRE(late);
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  const auto kept = late->wait(std::chrono::milliseconds(200), false, false);
  REQUIRE(kept);
  CHECK(*kept == 7);
  // Never awaited: left to its fate like a probe, its result destroyed on its own thread.
  {
    auto dropped = PumpedTask<std::vector<int>>::start("probe", true, [] {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      return std::vector<int>(1024, 1);
    });
    REQUIRE(dropped);
  }
  CHECK(settle_abandoned_threads(std::chrono::seconds(5)));
}

TEST_CASE("C30-01: the window closed during a job without a timeout waits for its end", "[app][pumped]") {
  std::atomic<bool> done = false;
  std::jthread work([&done] {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    done = true;
  });
  const auto start = std::chrono::steady_clock::now();
  finish_after_close("engine-load", [&done] { return done.load(); });
  CHECK(done.load());  // the work finished before the objects it reads die
  CHECK(std::chrono::steady_clock::now() - start >= std::chrono::milliseconds(150));
}

// A video opened from the file manager while the hidden player waits for its backend: acknowledged, it went
// into a queue nobody reads any more.
TEST_CASE("The window closed during a job without a timeout takes no more videos", "[app][pumped]") {
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-pumped-closing";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  auto player = claim_instance(dir, instance_key(dir), {});
  REQUIRE(player.listener != nullptr);
  auto opened = std::async(std::launch::async, [&dir] {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));  // after the close button
    return claim_instance(dir, instance_key(dir), {"/x/b.mkv"});
  });
  const auto from = std::chrono::steady_clock::now();
  finish_after_close("engine-load",
                     [&from] { return std::chrono::steady_clock::now() - from > std::chrono::seconds(1); });
  player.listener.reset();  // the process leaves
  CHECK_FALSE(opened.get().forwarded);
  SDL_Quit();
  std::filesystem::remove_all(dir);
}

// The lock of the derived models, held by another player, froze the window for as long as it was held.
TEST_CASE("Cutting a model leaves the window's thread, and a closed window stops the opening",
          "[app][pumped]") {
  SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "dummy");  // no screen needed
  REQUIRE(SDL_Init(SDL_INIT_VIDEO));
  std::thread::id worker;
  const auto cut = derive_pumped([&worker]() -> std::expected<std::filesystem::path, Refusal> {
    worker = std::this_thread::get_id();
    return "x.rifefused";
  });
  REQUIRE(cut);
  CHECK(*cut == "x.rifefused");
  CHECK(worker != std::this_thread::get_id());

  SDL_Event quit{};
  quit.type = SDL_EVENT_QUIT;
  REQUIRE(SDL_PushEvent(&quit));
  const auto closed = derive_pumped([]() -> std::expected<std::filesystem::path, Refusal> {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));  // the lock released later
    return "x.rifefused";
  });
  REQUIRE_FALSE(closed);
  CHECK(closed.error().code == RefusalCode::Cancelled);
  CHECK(closed.error().key == kWindowClosedKey);
  SDL_Quit();
  SDL_ResetHint(SDL_HINT_VIDEO_DRIVER);
}

TEST_CASE("D20-02: an immediate job is not charged a polling slice", "[app][pumped]") {
  // Ten jobs that return at once: a 16 ms sleeping poll cost at least 160 ms; woken by the body, a few
  // thread starts. A loaded machine starts them later: what it loses goes on top of the bound.
  const kirari::test::MachineLag lag;
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < 10; ++i) {
    const auto quick = run_pumped_for<int>("quick", std::chrono::seconds(5), false, [i] { return i; });
    REQUIRE(quick);
    CHECK(*quick == i);
  }
  CHECK(std::chrono::steady_clock::now() - start < std::chrono::milliseconds(80) + lag.total());
}

TEST_CASE("PumpedTask: a loop that keeps turning asks for the answer without waiting for it",
          "[app][pumped]") {
  REQUIRE(settle_abandoned_threads(std::chrono::seconds(5)));
  std::atomic<bool> release = false;
  const auto blocked = [&release] {
    while (!release.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return 5;
  };
  auto task = PumpedTask<int>::start("share", true, blocked);
  REQUIRE(task);
  CHECK_FALSE(task->poll(std::chrono::seconds(5)));  // still at work
  release = true;
  std::optional<std::expected<int, Refusal>> got;
  while (!(got = task->poll(std::chrono::seconds(5))))
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  CHECK(*got == 5);
  // Past the limit: a refusal that names the silence, and the thread left to its fate like a probe.
  release = false;
  auto silent = PumpedTask<int>::start("share", true, blocked);
  REQUIRE(silent);
  const auto refused = silent->poll(std::chrono::milliseconds(0));
  REQUIRE(refused);
  REQUIRE_FALSE(*refused);
  CHECK(refused->error().key == kNoAnswerKey);
  CHECK(abandoned_running(Abandoned::Probe) == 1);
  release = true;
  CHECK(settle_abandoned_threads(std::chrono::seconds(5)));
}
