// Verrou de clé et messages du cache (key_lock.h, cache_io.h) : la reprise de lecture s'en sert ; le verrou
// est essayé entre threads et entre processus.
#include "onnx/key_lock.h"

#include <chrono>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "onnx/cache_io.h"
#include "onnx/process.h"
#include "support.h"

using namespace kirari::onnx;
using kirari::RefusalCode;
using namespace std::chrono_literals;

TEST_CASE("KeyLock : exclusif entre deux ouvertures, rendu à la destruction", "[onnx][cache]") {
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
  CHECK(test::fs::exists(file));  // jamais supprimé
}

TEST_CASE("KeyLock : l'attente s'arrête au délai maximum (P2.31)", "[onnx][cache]") {
  const test::TempDir dir;
  const auto file = dir / "cle.key-lock";
  auto first = KeyLock::acquire(file);
  REQUIRE(first);
  CHECK(test::refusal(KeyLock::acquire(file, {}, LockWait::Block, 60ms)) == RefusalCode::CacheBusy);
}

#ifndef _WIN32
// C34-08 : la purge retire un verrou orphelin pendant qu'elle le tient. Un lancement qui attendait sur
// l'ancien fichier l'obtient ensuite ; il doit voir que ce n'est plus le verrou du chemin et prendre le
// nouveau, sinon un troisième lancement prend le nouveau fichier et deux constructions se croient seules.
TEST_CASE("KeyLock : un verrou retiré pendant l'attente est rouvert (C34-08)", "[onnx][cache]") {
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
  std::this_thread::sleep_for(100ms);  // le second attend, ouvert sur l'ancien fichier
  test::fs::remove(file);              // ce que fait remove_orphan_lock, verrou tenu
  purge = std::unexpected(kirari::Refusal{});
  second.join();
  REQUIRE(waiting_got);
  REQUIRE(waiter);
  CHECK(test::fs::exists(file));  // le chemin porte le verrou du second
  // Un troisième lancement trouve le verrou tenu : avant, il en créait un nouveau et le prenait.
  CHECK(test::refusal(KeyLock::acquire(file, {}, LockWait::TryOnly)) == RefusalCode::CacheBusy);
}
#endif

TEST_CASE("KeyLock : tenu par un autre processus", "[onnx][cache]") {
  const test::TempDir dir;
  const auto file = dir / "cle.key-lock";
  std::stop_source checked;
  std::atomic<bool> busy_seen = false;
  const auto exit = run_process(
      {.program = test::helper_path(), .args = {"hold-lock", file.string(), "300"}, .timeout = 10s},
      [&](std::string_view line) {
        if (line != "verrou pris") return;
        busy_seen = test::refusal(KeyLock::acquire(file, {}, LockWait::TryOnly)) == RefusalCode::CacheBusy;
      },
      checked.get_token());
  REQUIRE(exit);
  CHECK(exit->code == 0);
  CHECK(busy_seen);
  CHECK(KeyLock::acquire(file, {}, LockWait::TryOnly));  // rendu à la mort du processus
}

TEST_CASE("io_message : conseil selon l'erreur", "[onnx][cache]") {
  const auto full = io_message("écriture", "/cache/x", std::make_error_code(std::errc::no_space_on_device));
  CHECK(full.find("Libérez de la place") != std::string::npos);
  const auto denied = io_message("écriture", "/cache/x", std::make_error_code(std::errc::permission_denied));
  CHECK(denied.find("droits d'écriture") != std::string::npos);
  CHECK(io_message("écriture", "/cache/x", {}).starts_with("écriture : /cache/x : "));
}
