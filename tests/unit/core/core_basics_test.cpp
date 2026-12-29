// The building blocks of the base that only the GPU tests exercised: DynamicLibrary, text.h, the permissions
// kept by the atomic write and the slot returned by an inbox whose message throws.
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <stdexcept>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "core/dynamic_library.h"
#include "core/file_sync.h"
#include "core/inbox.h"
#include "core/text.h"
#include "core/wall_clock.h"

namespace fs = std::filesystem;

TEST_CASE("DynamicLibrary: relative path refused, missing file refused, missing symbol named", "[core]") {
  const auto relative = kirari::DynamicLibrary::open("libabsente.so");
  REQUIRE_FALSE(relative);
  CHECK(relative.error().code == kirari::RefusalCode::LibraryUnavailable);
  CHECK(relative.error().detail.find("relative path") != std::string::npos);

  const auto absent =
      kirari::DynamicLibrary::open(kirari::test::scratch_root() / "kirari-absente" / "libx.so");
  REQUIRE_FALSE(absent);
  CHECK(absent.error().code == kirari::RefusalCode::LibraryUnavailable);
#ifndef _WIN32
#ifdef __APPLE__
  constexpr const char* kLibc = "libSystem.B.dylib";  // dlopen finds it in /usr/lib
#else
  constexpr const char* kLibc = "libc.so.6";
#endif
  auto libc = kirari::DynamicLibrary::open_system(kLibc);
  REQUIRE(libc);
  CHECK(libc->symbol<int(const char*)>("puts"));
  const auto missing = libc->symbol<void()>("kirari_symbole_absent");
  REQUIRE_FALSE(missing);
  CHECK(missing.error().detail.find("kirari_symbole_absent") != std::string::npos);
  CHECK(missing.error().detail.find(kLibc) != std::string::npos);
  // Moving keeps the library open.
  kirari::DynamicLibrary moved = std::move(*libc);
  CHECK(moved.symbol<int(const char*)>("puts"));
#endif
}

TEST_CASE("text.h: trim and iequal", "[core]") {
  STATIC_REQUIRE(kirari::core::trim("  a b \t\n") == "a b");
  STATIC_REQUIRE(kirari::core::trim(" \t ").empty());
  STATIC_REQUIRE(kirari::core::iequal("Vulkan", "vULKAN"));
  STATIC_REQUIRE_FALSE(kirari::core::iequal("Vulkan", "Vulkan2"));
  CHECK(kirari::core::ascii_lower("ÉtÉ ABC") == "ÉtÉ abc");
}

#ifndef _WIN32
TEST_CASE("Atomic write: the old file's permissions stay (C20-08)", "[core]") {
  const fs::path dir = kirari::test::scratch_root() / "kirari-write-perms";
  fs::remove_all(dir);
  const fs::path file = dir / "play.toml";
  REQUIRE(kirari::core::write_text_atomically(file, "a = 1\n"));
  fs::permissions(file, fs::perms::owner_read | fs::perms::owner_write);
  REQUIRE(kirari::core::write_text_atomically(file, "a = 2\n"));
  CHECK(fs::status(file).permissions() == (fs::perms::owner_read | fs::perms::owner_write));
  fs::remove_all(dir);
}
#endif

namespace {

struct Fragile {
  bool fail = false;
  Fragile() = default;
  Fragile(const Fragile& other) : fail(other.fail) {
    if (other.fail) throw std::runtime_error("copie refusée");
  }
  Fragile& operator=(const Fragile&) = default;
};

}  // namespace

TEST_CASE("Inbox: a message that throws does not keep its place (C20-07)", "[core]") {
  kirari::Inbox<Fragile> inbox({1});
  Fragile bad;
  bad.fail = true;
  CHECK_THROWS(inbox.try_push(bad));
  CHECK(inbox.pending<Fragile>() == 0);
  const Fragile good;
  CHECK(inbox.try_push(good));
}

TEST_CASE("the day of a file is the user's, not UTC's", "[core]") {
  // The process's time zone, given back at the end.
  const auto live_in = [](const std::string& zone) {
#ifdef _WIN32
    _putenv_s("TZ", zone.c_str());
    _tzset();
#else
    if (zone.empty())
      unsetenv("TZ");
    else
      setenv("TZ", zone.c_str(), 1);
    tzset();
#endif
  };
  const char* set = std::getenv("TZ");
  const std::string before = set != nullptr ? set : "";
  constexpr std::int64_t kHalfPastEleven = 1'798'068'600;  // 2026-12-23 23:30 UTC
  live_in("UTC0");
  CHECK(kirari::core::local_day(kHalfPastEleven) == "2026-12-23");
  live_in("CET-1");  // half past midnight in France
  CHECK(kirari::core::local_day(kHalfPastEleven) == "2026-12-24");
  live_in(before);
}
