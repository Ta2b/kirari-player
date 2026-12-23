#include "core/thread.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <future>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/thread_role.h"

#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__)
#include <pthread.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

using kirari::Refusal;
using kirari::RefusalCode;
using kirari::start_thread;
using kirari::ThreadReport;
using namespace std::chrono_literals;

namespace {

// The refusals received by the reporter, from the launched thread.
class Reports {
 public:
  ThreadReport report() {
    return ThreadReport([this](const Refusal& refusal) {
      const std::scoped_lock lock(mutex_);
      received_.push_back(refusal);
    });
  }
  std::vector<Refusal> received() const {
    const std::scoped_lock lock(mutex_);
    return received_;
  }

 private:
  mutable std::mutex mutex_;
  std::vector<Refusal> received_;
};

// A body that throws while being moved: startup fails before any call.
struct ThrowsOnMove {
  ThrowsOnMove() = default;
  ThrowsOnMove(ThrowsOnMove&& /*other*/) {  // NOLINT(performance-noexcept-move-constructor)
    throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again),
                            "thread refused");
  }
  ThrowsOnMove(const ThrowsOnMove&) = delete;
  ThrowsOnMove& operator=(const ThrowsOnMove&) = delete;
  ThrowsOnMove& operator=(ThrowsOnMove&&) = delete;
  ~ThrowsOnMove() = default;
  void operator()(const std::stop_token& /*stop*/, const ThreadReport& /*report*/) const {}
};

}  // namespace

TEST_CASE("start_thread: the body runs until the stop request", "[thread]") {
  Reports reports;
  std::atomic<bool> stopped = false;
  std::promise<void> started;
  {
    auto thread = start_thread("trial", reports.report(),
                               [&](const std::stop_token& stop, const ThreadReport& /*report*/) {
                                 started.set_value();
                                 while (!stop.stop_requested()) std::this_thread::sleep_for(1ms);
                                 stopped = true;
                               });
    REQUIRE(thread);
    CHECK(started.get_future().wait_for(2s) == std::future_status::ready);
  }  // the std::jthread asks to stop and waits
  CHECK(stopped);
  CHECK(reports.received().empty());
}

// Under MSVC the terminate handler belongs to the thread that sets it: a module thread set nothing and went
// straight to abort, without the cause in kirari.log (F34-04).
TEST_CASE("start_thread: each module thread takes the process's terminate handler", "[thread]") {
  const std::terminate_handler handler = [] { std::abort(); };
  const std::terminate_handler before = std::get_terminate();
  kirari::thread_terminate().store(handler);
  Reports reports;
  std::promise<std::terminate_handler> seen;
  {
    auto thread = start_thread("terminate", reports.report(),
                               [&](const std::stop_token& /*stop*/, const ThreadReport& /*report*/) {
                                 seen.set_value(std::get_terminate());
                               });
    REQUIRE(thread);
  }
  CHECK(seen.get_future().get() == handler);
  kirari::thread_terminate().store(nullptr);
  std::set_terminate(before);
}

#if defined(__linux__)
// sigaltstack only applied to the main thread; a stack overflow on a module thread left nothing in the log.
TEST_CASE("start_thread: each module thread has its alternate stack", "[thread]") {
  kirari::install_system_thread_names();  // the player does it at startup
  Reports reports;
  std::promise<bool> armed;
  {
    auto thread = start_thread("trial", reports.report(), [&](const std::stop_token&, const ThreadReport&) {
      stack_t stack{};
#if defined(__SANITIZE_ADDRESS__)
      // Under ASan, its own alternate stack stands in for ours (thread_role.cpp), at its size.
      armed.set_value(sigaltstack(nullptr, &stack) == 0 && (stack.ss_flags & SS_DISABLE) == 0);
#else
      armed.set_value(sigaltstack(nullptr, &stack) == 0 && (stack.ss_flags & SS_DISABLE) == 0 &&
                      stack.ss_size >= kirari::kCrashStackReserve);
#endif
    });
    REQUIRE(thread);
    auto result = armed.get_future();
    REQUIRE(result.wait_for(2s) == std::future_status::ready);
    CHECK(result.get());
  }
}
#endif

TEST_CASE("start_thread: an exception from the body becomes a ThreadFailed refusal", "[thread]") {
  Reports reports;
  SECTION("std::exception: its text goes into the detail") {
    auto thread = start_thread("source", reports.report(), [](const std::stop_token&, const ThreadReport&) {
      throw std::runtime_error("simulated failure");
    });
    REQUIRE(thread);
    thread->join();
    const std::vector<Refusal> received = reports.received();
    REQUIRE(received.size() == 1);
    CHECK(received[0].code == RefusalCode::ThreadFailed);
    CHECK(received[0].detail == "thread source: simulated failure");
  }
  SECTION("an exception that does not derive from std::exception") {
    auto thread =
        start_thread("subs", reports.report(), [](const std::stop_token&, const ThreadReport&) { throw 42; });
    REQUIRE(thread);
    thread->join();
    const std::vector<Refusal> received = reports.received();
    REQUIRE(received.size() == 1);
    CHECK(received[0].code == RefusalCode::ThreadFailed);
    CHECK(received[0].detail == "thread subs: unknown exception");
  }
}

TEST_CASE("start_thread: the body reports its own refusals through the same reporter", "[thread]") {
  Reports reports;
  auto thread =
      start_thread("audio", reports.report(), [](const std::stop_token&, const ThreadReport& report) {
        report(Refusal{RefusalCode::AudioDecodeFailed, "packet 3"});
      });
  REQUIRE(thread);
  thread->join();
  const std::vector<Refusal> received = reports.received();
  REQUIRE(received.size() == 1);
  CHECK(received[0].code == RefusalCode::AudioDecodeFailed);
}

TEST_CASE("start_thread: a reporter that throws does not let the exception out", "[thread]") {
  std::atomic<int> calls = 0;
  const ThreadReport throwing([&](const Refusal&) {
    ++calls;
    throw std::runtime_error("reporter down");
  });
  auto thread = start_thread("trial", throwing, [](const std::stop_token&, const ThreadReport&) {
    throw std::logic_error("body down");
  });
  REQUIRE(thread);
  thread->join();  // no std::terminate
  CHECK(calls == 1);
}

TEST_CASE("start_thread: start refusal, without calling the body", "[thread]") {
  bool called = false;
  SECTION("reporter missing") {
    auto thread = start_thread("trial", ThreadReport{},
                               [&](const std::stop_token&, const ThreadReport&) { called = true; });
    REQUIRE_FALSE(thread);
    CHECK(thread.error().code == RefusalCode::FieldMissing);
  }
  SECTION("std::system_error at start becomes ThreadUnavailable") {
    Reports reports;
    auto thread = start_thread("preparer", reports.report(), ThrowsOnMove{});
    REQUIRE_FALSE(thread);
    CHECK(thread.error().code == RefusalCode::ThreadUnavailable);
    CHECK(thread.error().detail.starts_with("thread preparer: thread refused"));
    CHECK(reports.received().empty());
  }
  CHECK_FALSE(called);
}

TEST_CASE("refusal_from_exception: the requested code and the exception's text", "[thread]") {
  Refusal refusal{RefusalCode::FieldMissing, {}};
  try {
    throw std::out_of_range("hint 9");
  } catch (...) {
    refusal = kirari::refusal_from_exception(RefusalCode::DecodeFailed, "thread source");
  }
  CHECK(refusal.code == RefusalCode::DecodeFailed);
  CHECK(refusal.detail == "thread source: hint 9");
}

#if defined(__linux__)
TEST_CASE("start_thread: the system sees the thread name, cut at 15 bytes (A20-11)", "[thread][core]") {
  kirari::install_system_thread_names();
  const auto seen = [](std::string_view name) {
    std::promise<std::string> named;
    auto future = named.get_future();
    auto thread = kirari::start_thread(name, kirari::ThreadReport([](const kirari::Refusal&) {}),
                                       [&named](const std::stop_token&, const kirari::ThreadReport&) {
                                         std::array<char, 16> got{};
                                         pthread_getname_np(pthread_self(), got.data(), got.size());
                                         named.set_value(got.data());
                                       });
    REQUIRE(thread);
    return future.get();
  };
  CHECK(seen("source") == "source");
  CHECK(seen("pre-analysis-of-shots") == "pre-analysis-of");
  kirari::thread_start().store(nullptr);
}

TEST_CASE("Priority: the hook raises playback and audio, not the background", "[thread][core]") {
  static std::atomic<int> raised{0};
  const bool accepted = kirari::set_thread_priority_raiser([]() noexcept {
    ++raised;
    return true;
  });
  CHECK(accepted);  // the calling thread is raised at once
  const int base = raised.load();
  std::thread([] {
    kirari::set_thread_role(kirari::ThreadRole::Playback);
    kirari::set_thread_role(kirari::ThreadRole::Audio);
    kirari::set_thread_role(kirari::ThreadRole::Background);
  }).join();
  CHECK(raised.load() == base + 2);
  CHECK(kirari::set_thread_priority_raiser(nullptr) == false);
}
#endif

#if defined(__linux__)
namespace {
int own_nice() {
  return getpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)));
}
}  // namespace

// A negative nice value needs permissions that CI jobs do not have: the base is therefore set lower (nice 15,
// which a thread can always take, or halfway to the lowest when the suite itself runs under nice), and the
// test thread, left at its nice, plays the raised thread. Before the fix, a thread created by it kept its
// nice: the raise passed to all.
TEST_CASE("Linux: the main thread's raise does not pass to the threads created afterwards (C34-01)",
          "[thread][core]") {
  kirari::install_system_thread_names();
  constexpr int kLowest = 19;
  const int raised = own_nice();
  if (raised == kLowest) SKIP("run at nice 19: no lower level is left for the base");
  const int base = std::max(15, (raised + kLowest + 1) / 2);
  std::thread([base] {
    REQUIRE(setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), base) == 0);
    // The hook reads the base before raising; this one raises nothing.
    CHECK(kirari::set_thread_priority_raiser([]() noexcept { return true; }));
  }).join();
  REQUIRE(raised < base);
  std::promise<int> seen;
  auto future = seen.get_future();
  auto thread =
      start_thread("trial", ThreadReport([](const Refusal&) {}),
                   [&seen](const std::stop_token&, const ThreadReport&) { seen.set_value(own_nice()); });
  REQUIRE(thread);
  CHECK(future.get() == base);
  thread->join();
  CHECK(kirari::start_task<int>("trial", [] { return own_nice(); })->get() == base);
  // A background thread, lower than the base, stays so: only the raise is given back.
  std::thread([] {
    REQUIRE(setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), kLowest) == 0);
    std::promise<int> below;
    auto got = below.get_future();
    auto inner =
        start_thread("background", ThreadReport([](const Refusal&) {}),
                     [&below](const std::stop_token&, const ThreadReport&) { below.set_value(own_nice()); });
    REQUIRE(inner);
    CHECK(got.get() == kLowest);
  }).join();
  CHECK(kirari::set_thread_priority_raiser(nullptr) == false);
  kirari::thread_start().store(nullptr);
  CHECK(own_nice() == raised);  // the test thread did not move
}
#endif

TEST_CASE("start_task: the body's exception becomes ThreadFailed", "[thread]") {
  auto task = kirari::start_task<int>("trial", []() -> int { throw std::runtime_error("thrown"); });
  REQUIRE(task != nullptr);
  const auto result = task->get();
  REQUIRE_FALSE(result.has_value());
  CHECK(result.error().code == kirari::RefusalCode::ThreadFailed);
  CHECK(kirari::start_task<int>("trial", [] { return 3; })->get() == 3);
}

#ifdef _WIN32
// Each video opened starts three or four threads with a playback role.
TEST_CASE("Thread role: a playback thread that ends leaves no handle behind", "[thread]") {
  const auto handles = [] {
    DWORD count = 0;
    REQUIRE(GetProcessHandleCount(GetCurrentProcess(), &count) != 0);
    return static_cast<int>(count);
  };
  const auto play = [](kirari::ThreadRole role) {
    std::jthread([role] {
      kirari::set_thread_role(role);
      kirari::set_thread_role(role);  // asked twice, taken once
    }).join();
  };
  play(kirari::ThreadRole::Playback);  // what the first one opens for good
  const int before = handles();
  for (int i = 0; i < 40; ++i) play(i % 2 == 0 ? kirari::ThreadRole::Playback : kirari::ThreadRole::Audio);
  CHECK(handles() < before + 20);
}
#endif

#ifdef __linux__
namespace {
std::atomic<int> g_role_refusals{0};
}  // namespace

TEST_CASE("Thread role: a refusal from the system is reported once per role (B20-06)", "[thread]") {
  kirari::set_role_refusal_reporter(
      [](kirari::ThreadRole /*role*/, const char* /*what*/) noexcept { g_role_refusals.fetch_add(1); });
  CHECK_FALSE(kirari::set_thread_priority_raiser([]() noexcept { return false; }));  // rtkit absent
  CHECK_FALSE(kirari::set_thread_role(kirari::ThreadRole::Playback));
  CHECK_FALSE(kirari::set_thread_role(kirari::ThreadRole::Playback));
  CHECK(g_role_refusals.load() == 1);
  kirari::set_thread_priority_raiser(nullptr);
  CHECK(kirari::set_thread_role(kirari::ThreadRole::Playback));  // without a hook: nothing asked, nothing
                                                                 // refused
  kirari::set_role_refusal_reporter(nullptr);
}
#endif
