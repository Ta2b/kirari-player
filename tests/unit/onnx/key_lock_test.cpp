// Key lock and cache messages (key_lock.h, cache_io.h): the playback resume uses them; the lock is tried
// between threads and between processes.
#include "onnx/key_lock.h"

#include <chrono>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "core/process.h"
#include "onnx/cache_io.h"
#include "support.h"

using namespace kirari::onnx;
using kirari::RefusalCode;
using namespace std::chrono_literals;

TEST_CASE("KeyLock: exclusive between two openings, released at destruction", "[onnx][cache]") {
  const test::TempDir dir;
  const auto file = dir / "cle.key-lock";
  {
    auto first = KeyLock::acquire(file);
    REQUIRE(first);
    CHECK(test::refusal(KeyLock::acquire(file, {}, LockWait::TryOnly)) == RefusalCode::CacheBusy);
    std::stop_source stop;
    stop.request_stop();
    CHECK(test::refusal(KeyLock::acquire(file, stop.get_token())) == RefusalCode::Cancelled);
  }
  CHECK(KeyLock::acquire(file, {}, LockWait::TryOnly));
  CHECK(test::fs::exists(file));  // never deleted
}

TEST_CASE("KeyLock: the wait stops at the maximal delay (P2.31)", "[onnx][cache]") {
  const test::TempDir dir;
  const auto file = dir / "cle.key-lock";
  auto first = KeyLock::acquire(file);
  REQUIRE(first);
  CHECK(test::refusal(KeyLock::acquire(file, {}, LockWait::Block, 60ms)) == RefusalCode::CacheBusy);
}

TEST_CASE("KeyLock: a wait of a few seconds is written in seconds", "[onnx][cache]") {
  const test::TempDir dir;
  const auto file = dir / "cle.key-lock";
  auto first = KeyLock::acquire(file);
  REQUIRE(first);
  const auto second = KeyLock::acquire(file, {}, LockWait::Block, 1s);
  REQUIRE_FALSE(second);
  CHECK(second.error().detail.contains("more than 1 s by"));
}

#ifndef _WIN32
// The purge removes an orphan lock while it holds it. A launch that was waiting on the old file gets it
// afterwards; it must see that it is no longer the path's lock and take the new one, otherwise a third launch
// takes the new file and two builds believe they are alone.
TEST_CASE("KeyLock: a lock removed during the wait is reopened (C34-08)", "[onnx][cache]") {
  const test::TempDir dir;
  const auto file = dir / "aji-v3-x.engine.key-lock";
  auto purge = KeyLock::acquire(file);
  REQUIRE(purge);
  std::atomic<bool> waiting_got{false};
  std::optional<KeyLock> waiter;
  std::thread second([&] {
    auto got = KeyLock::acquire(file, {}, LockWait::Block, 5s);
    if (got) waiter.emplace(std::move(*got));
    waiting_got = true;
  });
  std::this_thread::sleep_for(100ms);  // the second one waits, open on the old file
  test::fs::remove(file);              // what remove_orphan_lock does, lock held
  purge = std::unexpected(kirari::Refusal{});
  second.join();
  REQUIRE(waiting_got);
  REQUIRE(waiter);
  CHECK(test::fs::exists(file));  // the path bears the second one's lock
  // A third launch finds the lock held: before, it created a new one and took it.
  CHECK(test::refusal(KeyLock::acquire(file, {}, LockWait::TryOnly)) == RefusalCode::CacheBusy);
}
#endif

TEST_CASE("KeyLock: held by another process", "[onnx][cache]") {
  const test::TempDir dir;
  const auto file = dir / "cle.key-lock";
  std::stop_source checked;
  std::atomic<bool> busy_seen = false;
  const auto exit = kirari::core::run_process(
      {.program = test::helper_path(), .args = {"hold-lock", file.string(), "300"}, .timeout = 10s},
      [&](std::string_view line) {
        if (line != "lock taken") return;
        busy_seen = test::refusal(KeyLock::acquire(file, {}, LockWait::TryOnly)) == RefusalCode::CacheBusy;
      },
      checked.get_token());
  REQUIRE(exit);
  CHECK(exit->code == 0);
  CHECK(busy_seen);
  CHECK(KeyLock::acquire(file, {}, LockWait::TryOnly));  // released when the process dies
}

TEST_CASE("io_message: advice by error", "[onnx][cache]") {
  const auto full = io_message("writing", "/cache/x", std::make_error_code(std::errc::no_space_on_device));
  CHECK(full.find("Free some space") != std::string::npos);
  const auto denied = io_message("writing", "/cache/x", std::make_error_code(std::errc::permission_denied));
  CHECK(denied.find("write permissions") != std::string::npos);
  CHECK(io_message("writing", "/cache/x", {}).starts_with("writing: /cache/x: "));
}
