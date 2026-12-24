// The atomic write (write_atomic): whole content, temporary file removed on a refusal, and on Windows a
// destination held open by another process for the time of a scan, symbolic links and abandoned temporary
// files.
#include "core/file_sync.h"

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#endif
#ifdef __linux__
#include <sys/inotify.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

std::string read_all(const fs::path& file) {
  std::ifstream in(file, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

int entries(const fs::path& dir) {
  int count = 0;
  for (const auto& entry : fs::directory_iterator(dir)) {
    (void)entry;
    ++count;
  }
  return count;
}

}  // namespace

TEST_CASE("Atomic write: the new content replaces the old, without a temporary left", "[core]") {
  const fs::path dir = kirari::test::scratch_root() / "kirari-write-atomic";
  fs::remove_all(dir);
  const fs::path file = dir / "sub" / "play.toml";
  REQUIRE(kirari::core::write_text_atomically(file, "a = 1\n"));
  REQUIRE(kirari::core::write_text_atomically(file, "a = 2\n"));
  CHECK(read_all(file) == "a = 2\n");
  CHECK(entries(file.parent_path()) == 1);
  fs::remove_all(dir);
}

TEST_CASE("Atomic write: a refusal is returned and the temporary removed", "[core]") {
  const fs::path dir = kirari::test::scratch_root() / "kirari-write-refused";
  fs::remove_all(dir);
  // The destination is a non-empty directory: the rename is refused, on every system.
  fs::create_directories(dir / "play.toml" / "inside");
  const auto written = kirari::core::write_text_atomically(dir / "play.toml", "x");
  REQUIRE_FALSE(written);
  CHECK(written.error().code == kirari::RefusalCode::FileUnwritable);
  CHECK(entries(dir) == 1);
  fs::remove_all(dir);
}

#ifdef __linux__
TEST_CASE("Atomic write: a file that cannot be flushed is not an error (B20-01)", "[core]") {
  // fsync on a special file returns EINVAL, as on some FUSE file systems.
  CHECK_FALSE(kirari::core::sync_file("/dev/null"));
  CHECK(kirari::core::sync_file("/path/missing") == std::errc::no_such_file_or_directory);
}
#endif

#ifdef _WIN32
TEST_CASE("Atomic write: a destination held without delete sharing is replaced after it closes (A20-01)",
          "[core]") {
  const fs::path dir = kirari::test::scratch_root() / "kirari-write-held";
  fs::remove_all(dir);
  fs::create_directories(dir);
  const fs::path file = dir / "update.toml";
  REQUIRE(kirari::core::write_text_atomically(file, "before"));
  // Like an antivirus: shared read-only access, neither write nor delete.
  HANDLE held = CreateFileW(file.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
  REQUIRE(held != INVALID_HANDLE_VALUE);
  std::thread release([held] {
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    CloseHandle(held);
  });
  const auto written = kirari::core::write_text_atomically(file, "after");
  release.join();
  REQUIRE(written);
  CHECK(read_all(file) == "after");
  fs::remove_all(dir);
}
#endif

TEST_CASE("Atomic write: a symbolic link stays a link, the named file changes (A20-08)", "[core]") {
  const fs::path dir = kirari::test::scratch_root() / "kirari-write-symlink";
  fs::remove_all(dir);
  fs::create_directories(dir / "dotfiles");
  const fs::path real = dir / "dotfiles" / "play.toml";
  REQUIRE(kirari::core::write_text_atomically(real, "a = 1\n"));
  std::error_code linked;
  fs::create_symlink(fs::path("dotfiles") / "play.toml", dir / "play.toml", linked);
  if (linked) SKIP("symbolic links refused here: " << linked.message());
  REQUIRE(kirari::core::write_text_atomically(dir / "play.toml", "a = 2\n"));
  CHECK(fs::is_symlink(dir / "play.toml"));
  CHECK(read_all(real) == "a = 2\n");
  CHECK(entries(dir) == 2);
  fs::remove_all(dir);
}

TEST_CASE("Atomic write: temporaries abandoned for more than an hour are removed (A20-08)", "[core]") {
  const fs::path dir = kirari::test::scratch_root() / "kirari-write-orphans";
  fs::remove_all(dir);
  fs::create_directories(dir);
  const fs::path old_temp = dir / ".play.toml.3f2a91c04e7-8c1d44f0a9b27e35.tmp";
  const fs::path fresh_temp = dir / ".play.toml.3f2a91c04e8-8c1d44f0a9b27e35.tmp";
  const fs::path other = dir / ".other.toml.5-6.tmp";
  for (const fs::path& file : {old_temp, fresh_temp, other}) std::ofstream(file) << "x";
  const auto two_hours_ago = fs::file_time_type::clock::now() - std::chrono::hours(2);
  fs::last_write_time(old_temp, two_hours_ago);
  fs::last_write_time(other, two_hours_ago);
  REQUIRE(kirari::core::write_text_atomically(dir / "play.toml", "a = 1\n"));
  CHECK_FALSE(fs::exists(old_temp));
  CHECK(fs::exists(fresh_temp));  // another writer may be writing it right now
  CHECK(fs::exists(other));       // the temporary files of another file are not its own
  fs::remove_all(dir);
}

TEST_CASE("Atomic write: the temporary of a file written only once is removed too", "[core]") {
  const kirari::test::ScratchDir dir("write-orphans-once");
  const auto two_hours_ago = fs::file_time_type::clock::now() - std::chrono::hours(2);
  const auto abandoned = [&](const std::string& name) {
    std::ofstream(dir / name) << "x";
    fs::last_write_time(dir / name, two_hours_ago);
    return dir / name;
  };
  const fs::path screenshot = abandoned(".Episode 03 [0-12-05].png.3f2a91c04e7-8c1d44f0a9b27e35.tmp");
  const fs::path long_name = abandoned(".00c1d2e3f4a5b697.3f2a91c04e7-8c1d44f0a9b27e35.tmp");
  // Other programs' files.
  const std::vector<fs::path> others{abandoned(".report.docx.tmp"),
                                     abandoned("notes.3f2a91c04e7-8c1d44f0a9b27e35.tmp"),
                                     abandoned(".3f2a91c04e7-8c1d44f0a9b27e35.tmp"),
                                     abandoned(".sync.12-34.tmp"),
                                     abandoned(".cache.3F2A91C04E7-8C1D44F0.tmp"),
                                     abandoned(".photo.3f2a91c04e7-8c1d44f0a9b27e35.png")};
  REQUIRE(kirari::core::write_text_atomically(dir / "Episode 04 [0-01-00].png", "x"));
  CHECK_FALSE(fs::exists(screenshot));
  CHECK_FALSE(fs::exists(long_name));
  for (const fs::path& file : others) {
    CAPTURE(file);
    CHECK(fs::exists(file));
  }
  // The folder is read once: a second write does not come back to it.
  const fs::path later = abandoned(".Episode 05.png.3f2a91c04e7-8c1d44f0a9b27e35.tmp");
  REQUIRE(kirari::core::write_text_atomically(dir / "Episode 06.png", "x"));
  CHECK(fs::exists(later));
}

TEST_CASE("Atomic write: a 240-byte file name (D34-01)", "[core]") {
  const fs::path dir = kirari::test::scratch_root() / "kirari-write-long-name";
  fs::remove_all(dir);
  fs::create_directories(dir);
  const fs::path file = dir / (std::string(236, 'a') + ".png");
  REQUIRE(kirari::core::write_text_atomically(file, "x"));
  CHECK(read_all(file) == "x");
  CHECK(entries(dir) == 1);  // no temporary file left
  // Rewritten, still alone.
  REQUIRE(kirari::core::write_text_atomically(file, "y"));
  CHECK(read_all(file) == "y");
  CHECK(entries(dir) == 1);
  fs::remove_all(dir);
}

#ifdef __linux__
TEST_CASE("Atomic write: the temporary stays within the longest path of Windows", "[core]") {
  // The name the temporary file takes, seen as it is created: a folder already written to is not swept, only
  // the write itself touches it.
  const kirari::test::ScratchDir scratch("write-long-path");
  const fs::path dir = scratch / std::string(140, 'd');
  const auto temporary_of = [&](const fs::path& file) {
    const int watch = inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
    REQUIRE(watch >= 0);
    REQUIRE(inotify_add_watch(watch, file.parent_path().c_str(), IN_CREATE) >= 0);
    REQUIRE(kirari::core::write_text_atomically(file, "x"));
    alignas(inotify_event) std::array<char, 4096> buffer{};
    const ssize_t size = read(watch, buffer.data(), buffer.size());
    close(watch);
    REQUIRE(size > 0);
    return file.parent_path() / reinterpret_cast<const inotify_event*>(buffer.data())->name;
  };
  fs::create_directories(dir);
  // A path of 250 characters, and a name of 160 at most.
  const std::size_t name = 250 - dir.native().size() - 1;
  REQUIRE(name > 20);
  REQUIRE(name <= 160);
  const fs::path file = dir / (std::string(name - 4, 'a') + ".png");
  REQUIRE(file.native().size() == 250);
  CHECK(temporary_of(file).native().size() <= 259);
  CHECK(read_all(file) == "x");
  // A path with room for it keeps the name: whoever finds the leftover of a hard stop knows its file.
  CHECK(temporary_of(scratch / "play.toml").filename().string().starts_with(".play.toml."));
}
#endif

TEST_CASE("Atomic write: a refusal says why", "[core]") {
  const kirari::test::ScratchDir dir("write-refused-why");
  std::ofstream(dir / "file") << "x";
  // The parent is a file: the temporary file cannot be created.
  const auto written = kirari::core::write_text_atomically(dir / "file" / "play.toml", "x");
  REQUIRE_FALSE(written);
  CHECK(written.error().code == kirari::RefusalCode::FileUnwritable);
#ifdef __linux__
  CHECK(written.error().detail.ends_with(": Not a directory"));
#endif
}
