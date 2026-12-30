#include "app/play/system/update_install.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <stop_token>
#include <string>

#include <catch2/catch_test_macros.hpp>

#ifdef _WIN32
#include <windows.h>
#elif defined(__linux__)
#include <linux/capability.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "../../support/scratch_dir.h"
#include "app/play/system/update_record.h"
#include "app/play/system/update_swap.h"
#include "core/sha256.h"
#include "core/utf8_path.h"
#include "core/wall_clock.h"

using namespace kirari::app::play;
namespace fs = std::filesystem;

namespace {

// A file this thread cannot read while the object lives: held without sharing under Windows (an antivirus or
// an indexer), without permissions elsewhere. Root reads past permissions, so under Linux its file access
// override capabilities leave this thread's effective set for the time.
class Unreadable {
 public:
  explicit Unreadable(const fs::path& file) : file_(file) {
#ifdef _WIN32
    held_ =
        CreateFileW(file.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
#else
    fs::permissions(file, fs::perms::none);
#ifdef __linux__
    if (geteuid() == 0 && syscall(SYS_capget, &header_, saved_) == 0) {
      __user_cap_data_struct lowered[2] = {saved_[0], saved_[1]};
      lowered[0].effective &= ~((1U << CAP_DAC_OVERRIDE) | (1U << CAP_DAC_READ_SEARCH));
      lowered_ = syscall(SYS_capset, &header_, lowered) == 0;
    }
#endif
#endif
  }
  ~Unreadable() {
#ifdef _WIN32
    if (held_ != INVALID_HANDLE_VALUE) CloseHandle(held_);
#else
#ifdef __linux__
    if (lowered_) syscall(SYS_capset, &header_, saved_);
#endif
    fs::permissions(file_, fs::perms::owner_read | fs::perms::owner_write);
#endif
  }
  Unreadable(const Unreadable&) = delete;
  Unreadable& operator=(const Unreadable&) = delete;

 private:
  fs::path file_;
#ifdef _WIN32
  HANDLE held_ = INVALID_HANDLE_VALUE;
#elif defined(__linux__)
  __user_cap_header_struct header_{.version = _LINUX_CAPABILITY_VERSION_3, .pid = 0};
  __user_cap_data_struct saved_[2]{};
  bool lowered_ = false;
#endif
};

void write(const fs::path& file, const std::string& text) {
  fs::create_directories(file.parent_path());
  std::ofstream(file, std::ios::binary) << text;
}

std::string read(const fs::path& file) {
  std::ifstream in(file, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

kirari::core::UpdatePackage package_of(std::string_view name, const std::string& content) {
  return {.section = "test",
          .url = std::format("https://github.com/Ta2b/kirari-player/releases/download/v99.0.0/{}", name),
          .sha256 = kirari::core::sha256_hex(content),
          .size = static_cast<std::int64_t>(content.size())};
}

// The release server: the file's content, appended to what a .part already holds (curl -C -).
PackageFetch serving(const std::string& content, int& calls) {
  return [content, &calls](std::string_view, const fs::path& file, std::int64_t max_bytes, int, bool,
                           const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    ++calls;
    CHECK(max_bytes == static_cast<std::int64_t>(content.size()));
    const auto have = fs::exists(file) ? fs::file_size(file) : 0;
    std::ofstream(file, std::ios::binary | std::ios::app) << content.substr(have);
    return {};
  };
}

using PackageFiles = std::vector<std::pair<std::string, std::string>>;

// A package's tree as the archives hold it: its files, and their list.
void write_package(const fs::path& tree, const PackageFiles& files) {
  std::string list;
  for (const auto& [name, text] : files) {
    write(tree / name, text);
    list += name + "\n";
  }
  if (!fs::exists(tree / "kirari-files.txt")) write(tree / "kirari-files.txt", list);
}

// tar, played by the test: the archive's single folder and its files.
Unpack unpacking(const std::string& root, const PackageFiles& files) {
  return [root, files](const fs::path&, const fs::path& into,
                       const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    write_package(into / root, files);
    return {};
  };
}

// The swapped player always answers for its version.
const SelfTest kStarts = [](const fs::path&, std::string_view) -> std::expected<void, kirari::Refusal> {
  return {};
};
const SelfTest kDoesNotStart = [](const fs::path&, std::string_view) -> std::expected<void, kirari::Refusal> {
  return kirari::refuse(kirari::RefusalCode::LibraryUnavailable, "GLIBC_2.99 not found");
};

const Unpack kNoUnpack = [](const fs::path&, const fs::path&,
                            const std::stop_token&) -> std::expected<void, kirari::Refusal> {
  FAIL("nothing to unpack");
  return {};
};

#ifdef _WIN32
constexpr std::string_view kPlayer = "kirari.exe";
#else
constexpr std::string_view kPlayer = "kirari";
#endif

}  // namespace

TEST_CASE("updates: where this copy lives decides how it updates itself", "[update-install]") {
  const InstallFacts linux_archive{
      .folder = "/home/u/kirari", .marker = "linux-x64", .folder_writable = true};
  CHECK(install_place(linux_archive).kind == InstallKind::LinuxArchive);
  CHECK(install_place(linux_archive).target == fs::path("/home/u/kirari"));
  // A system package, a build tree: no marker. A folder the user cannot write: nothing.
  CHECK(install_place({.folder = "/usr/bin", .folder_writable = true}).kind == InstallKind::Elsewhere);
  CHECK(install_place({.folder = "/opt/k", .marker = "linux-x64"}).kind == InstallKind::Elsewhere);
  CHECK(install_place({.folder = "/opt/k", .marker = "windows-x64", .folder_writable = true}).kind ==
        InstallKind::Elsewhere);
  const InstallFacts image{.folder = "/tmp/.mount_x",
                           .appimage = "/home/u/Apps/kirari.AppImage",
                           .appimage_folder_writable = true};
  CHECK(install_place(image).kind == InstallKind::AppImage);
  CHECK(install_place(image).target == fs::path("/home/u/Apps/kirari.AppImage"));
  CHECK(install_place({.appimage = "/opt/kirari.AppImage"}).kind == InstallKind::Elsewhere);
  const InstallFacts zip{.folder = "C:/k", .marker = "windows-x64", .folder_writable = true, .windows = true};
  CHECK(install_place(zip).kind == InstallKind::WindowsZip);
  InstallFacts setup = zip;
  setup.uninstaller = true;
  CHECK(install_place(setup).kind == InstallKind::WindowsSetup);
  // The setup's copy is updated from the zip: no setup runs while the player may start again.
  CHECK(package_section(InstallKind::WindowsSetup) == "windows-x64");
  CHECK(package_section(InstallKind::AppImage) == "linux-appimage");
  CHECK(package_section(InstallKind::Elsewhere).empty());
}

TEST_CASE("updates: a release file only comes from the releases repository", "[update-install]") {
  const std::string_view repo = "Ta2b/kirari-player";
  CHECK(package_url_allowed(
      "https://github.com/Ta2b/kirari-player/releases/download/v0.14.0/kirari-linux-x64.tar.gz", repo));
  CHECK_FALSE(package_url_allowed("https://github.com/Other/x/releases/download/v1/kirari.tar.gz", repo));
  CHECK_FALSE(
      package_url_allowed("http://github.com/Ta2b/kirari-player/releases/download/v1/k.tar.gz", repo));
  CHECK_FALSE(
      package_url_allowed("https://github.com/Ta2b/kirari-player/releases/download/v1/../../x", repo));
  CHECK_FALSE(package_url_allowed("https://github.com/Ta2b/kirari-player/releases/download/v1/a/b", repo));
  CHECK_FALSE(package_url_allowed("https://github.com/Ta2b/kirari-player/releases/download/v1/", repo));
  CHECK_FALSE(package_url_allowed("https://github.com/Ta2b/kirari-player/releases/download/v1/k.exe", ""));
}

TEST_CASE("updates: the downloaded file must match the signed manifest", "[update-install]") {
  const kirari::test::ScratchDir dir("update-check");
  const std::string content = "the new archive";
  int calls = 0;
  const auto fetched = fetch_package(package_of("kirari-windows-x64.zip", content), "99.0.0",
                                     dir / "downloads", serving(content, calls), true, {});
  REQUIRE(fetched);
  CHECK(*fetched == dir / "downloads" / "99.0.0" / "kirari-windows-x64.zip");
  CHECK(read(*fetched) == content);
  // Complete from an earlier launch: checked again, not downloaded again.
  CHECK(fetch_package(package_of("kirari-windows-x64.zip", content), "99.0.0", dir / "downloads",
                      serving(content, calls), true, {}));
  CHECK(calls == 1);

  // Another content of the same size: refused, and nothing is kept.
  auto forged = package_of("forged.zip", content);
  int forged_calls = 0;
  const auto refused =
      fetch_package(forged, "99.0.0", dir / "downloads", serving("THE NEW ARCHIVE", forged_calls), true, {});
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == kirari::RefusalCode::HashMismatch);
  CHECK_FALSE(fs::exists(dir / "downloads" / "99.0.0" / "forged.zip.part"));
  CHECK_FALSE(fs::exists(dir / "downloads" / "99.0.0" / "forged.zip"));
  // A name, or a version, that leaves the folder is not followed.
  forged.url = "https://github.com/Ta2b/kirari-player/releases/download/v1/..";
  CHECK_FALSE(fetch_package(forged, "99.0.0", dir / "downloads", serving(content, forged_calls), true, {}));
  CHECK_FALSE(fetch_package(package_of("x.zip", content), "../99", dir / "downloads", serving(content, calls),
                            true, {}));
}

TEST_CASE("updates: a cut download goes on where it stopped, in its version's folder", "[update-install]") {
  const kirari::test::ScratchDir dir("update-resume");
  const std::string content = "0123456789abcdef";
  write(dir / "downloads" / "99.0.0" / "k.zip.part", content.substr(0, 6));
  int calls = 0;
  const auto fetched = fetch_package(package_of("k.zip", content), "99.0.0", dir / "downloads",
                                     serving(content, calls), true, {});
  REQUIRE(fetched);
  CHECK(calls == 1);
  CHECK(read(*fetched) == content);
  // The .part of another version is not resumed with these bytes.
  write(dir / "downloads" / "98.0.0" / "other.zip.part", "older bytes");
  CHECK(fetch_package(package_of("other.zip", content), "99.0.0", dir / "downloads", serving(content, calls),
                      true, {}));
  CHECK(read(dir / "downloads" / "99.0.0" / "other.zip") == content);
  // A .part larger than the file is started again.
  write(dir / "downloads" / "99.0.0" / "big.zip.part", content + "garbage");
  CHECK(fetch_package(package_of("big.zip", content), "99.0.0", dir / "downloads", serving(content, calls),
                      true, {}));
  CHECK(read(dir / "downloads" / "99.0.0" / "big.zip") == content);
}

TEST_CASE("updates: a download the server does not resume starts again from zero, once", "[update-install]") {
  const kirari::test::ScratchDir dir("update-no-range");
  const std::string content = "0123456789abcdef";
  const fs::path part = dir / "downloads" / "99.0.0" / "k.zip.part";
  // A proxy that ignores Range: curl refuses the partial file it is given (code 33) and leaves it.
  int calls = 0;
  const auto whole_only = [&](std::string_view, const fs::path& file, std::int64_t, int, bool,
                              const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    ++calls;
    if (fs::exists(file)) return std::unexpected(curl_failure(33, 200));
    std::ofstream(file, std::ios::binary) << content;
    return {};
  };
  write(part, content.substr(0, 6));
  const auto fetched =
      fetch_package(package_of("k.zip", content), "99.0.0", dir / "downloads", whole_only, true, {});
  REQUIRE(fetched);
  CHECK(read(*fetched) == content);
  CHECK(calls == 2);

  // Refused again: said, not tried forever.
  calls = 0;
  const auto never = [&](std::string_view, const fs::path&, std::int64_t, int, bool,
                         const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    ++calls;
    return std::unexpected(curl_failure(33, 200));
  };
  fs::remove(*fetched);
  write(part, content.substr(0, 6));
  const auto refused =
      fetch_package(package_of("k.zip", content), "99.0.0", dir / "downloads", never, true, {});
  REQUIRE_FALSE(refused);
  CHECK(refused.error().detail.find("33") != std::string::npos);
  CHECK(calls == 2);

  // Any other failure keeps what is there for the next attempt.
  calls = 0;
  const auto cut = [&](std::string_view, const fs::path&, std::int64_t, int, bool,
                       const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    ++calls;
    return std::unexpected(curl_failure(28, 0));
  };
  write(part, content.substr(0, 6));
  CHECK_FALSE(fetch_package(package_of("k.zip", content), "99.0.0", dir / "downloads", cut, true, {}));
  CHECK(calls == 1);
  CHECK(read(part) == content.substr(0, 6));
}

TEST_CASE("updates: the AppImage is replaced when the player closes, the old one kept", "[update-install]") {
  const kirari::test::ScratchDir dir("update-appimage");
  const fs::path image = dir / "Apps" / "kirari.AppImage";
  write(image, "old player");
  const InstallPlace place{.kind = InstallKind::AppImage, .target = image};
  const std::string content = "new player";
  write(dir / "downloads" / "99.0.0" / "kirari.AppImage", content);
  const auto prepared = prepare_package(dir / "downloads" / "99.0.0" / "kirari.AppImage",
                                        kirari::core::sha256_hex(content), "99.0.0", place, kNoUnpack, {});
  REQUIRE(prepared);
  CHECK(prepared->path == dir / "Apps" / ".kirari.AppImage.99.0.0.kirari-new");
  CHECK((fs::status(prepared->path).permissions() & fs::perms::owner_exec) != fs::perms::none);
  CHECK(read(image) == "old player");  // nothing changes before the closing

  const fs::path state = dir / "data" / "update.toml";
  REQUIRE(save_update_state(state, {.latest_version = "99.0.0",
                                    .ready_version = "99.0.0",
                                    .ready_path = kirari::core::to_utf8(prepared->path),
                                    .ready_sha256 = prepared->sha256}));
  const auto installed = install_at_close(state, place, kStarts, kNoUnpack);
  REQUIRE(installed);
  CHECK(*installed);
  CHECK(read(image) == content);
  CHECK(read(dir / "Apps" / ".kirari.AppImage.kirari-old") == "old player");
  const UpdateState after = load_update_state(state);
  CHECK(after.ready_version.empty());
  CHECK(read_copy_record(place) ==
        CopyRecord{.version = "99.0.0", .previous = std::string(installed_version())});
  CHECK(fs::exists(dir / "Apps" / ".kirari.AppImage.kirari-trial"));
  // Nothing more to install.
  CHECK_FALSE(*install_at_close(state, place, kStarts, kNoUnpack));
}

TEST_CASE("updates: an AppImage changed since its download is not installed", "[update-install]") {
  const kirari::test::ScratchDir dir("update-appimage-changed");
  const fs::path image = dir / "kirari.AppImage";
  write(image, "old player");
  write(dir / ".kirari.AppImage.99.0.0.kirari-new", "truncat");
  const fs::path state = dir / "update.toml";
  REQUIRE(save_update_state(state,
                            {.ready_version = "99.0.0",
                             .ready_path = kirari::core::to_utf8(dir / ".kirari.AppImage.99.0.0.kirari-new"),
                             .ready_sha256 = kirari::core::sha256_hex("truncated")}));
  const InstallPlace place{.kind = InstallKind::AppImage, .target = image};
  const auto installed = install_at_close(state, place, kStarts, kNoUnpack);
  REQUIRE_FALSE(installed);
  CHECK(installed.error().code == kirari::RefusalCode::HashMismatch);
  CHECK(read(image) == "old player");
  const UpdateState after = load_update_state(state);
  CHECK(after.ready_version.empty());
  CHECK(after.attempt_failures == 1);
  CHECK(after.retry_after_unix > 0);
}

TEST_CASE("updates: the archive replaces the player's files when it closes", "[update-install]") {
  const kirari::test::ScratchDir dir("update-archive");
  const fs::path folder = dir / "kirari-linux-x64";
  write(folder / std::string(kPlayer), "old player");
  write(folder / "lib" / "liba.so", "old lib");
  write(folder / "lib" / "libgone.so", "dropped by the new version");
  write(folder / "settings-of-mine.txt", "mine");
  write(folder / "kirari-files.txt",
        std::string(kPlayer) + "\nkirari-files.txt\nlib/liba.so\nlib/libgone.so\n");
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = folder};
  write(dir / "downloads" / "99.0.0" / "kirari-linux-x64.tar.gz", "an archive");
  const auto prepared = prepare_package(
      dir / "downloads" / "99.0.0" / "kirari-linux-x64.tar.gz", "", "99.0.0", place,
      unpacking("kirari-linux-x64",
                {{std::string(kPlayer), "new player"},
                 {"lib/liba.so", "new lib"},
                 {"models/onnx/span.onnx", "model"},
                 {"kirari-package.txt", "linux-x64\n"},
                 {"kirari-files.txt", std::string(kPlayer) + "\nkirari-files.txt\nkirari-package.txt\nlib/"
                                                             "liba.so\nmodels/onnx/span.onnx\n"}}),
      {});
  REQUIRE(prepared);
  CHECK(prepared->path == folder / ".kirari-update" / "99.0.0" / "kirari-linux-x64");
  CHECK_FALSE(fs::exists(dir / "downloads" / "99.0.0" / "kirari-linux-x64.tar.gz"));  // unpacked, it goes
  CHECK(read(folder / std::string(kPlayer)) == "old player");

  const fs::path state = dir / "data" / "update.toml";
  REQUIRE(save_update_state(
      state, {.ready_version = "99.0.0", .ready_path = kirari::core::to_utf8(prepared->path)}));
  fs::path tried;
  const SelfTest seen = [&](const fs::path& executable,
                            std::string_view version) -> std::expected<void, kirari::Refusal> {
    tried = executable;
    CHECK(version == "99.0.0");
    return {};
  };
  const auto installed = install_at_close(state, place, seen, kNoUnpack);
  REQUIRE(installed);
  CHECK(*installed);
  CHECK(tried == folder / std::string(kPlayer));
  CHECK(read(folder / std::string(kPlayer)) == "new player");
  CHECK(read(folder / "lib" / "liba.so") == "new lib");
  CHECK(read(folder / "models" / "onnx" / "span.onnx") == "model");
  CHECK(read(folder / "settings-of-mine.txt") == "mine");
  CHECK_FALSE(fs::exists(folder / "lib" / "libgone.so"));  // obsolete: set aside
  CHECK_FALSE(fs::exists(folder / ".kirari-update"));
  CHECK(load_update_state(state).ready_version.empty());
  CHECK(read_copy_record(place).version == "99.0.0");

  // An archive without the player is not prepared.
  write(dir / "downloads" / "99.0.1" / "k.tar.gz", "an archive");
  const auto empty = prepare_package(dir / "downloads" / "99.0.1" / "k.tar.gz", "", "99.0.1", place,
                                     unpacking("x", {{"README.txt", "?"}}), {});
  REQUIRE_FALSE(empty);
  CHECK_FALSE(fs::exists(folder / ".kirari-update" / "99.0.1"));
}

TEST_CASE("updates: a version that does not start is undone at once and set aside", "[update-install]") {
  const kirari::test::ScratchDir dir("update-selftest");
  const fs::path folder = dir / "player";
  write(folder / std::string(kPlayer), "old player");
  write(folder / "lib" / "liba.so", "old lib");
  write_package(
      folder / ".kirari-update" / "99.0.0" / "kirari",
      {{std::string(kPlayer), "new player"}, {"lib/liba.so", "new lib"}, {"lib/libnew.so", "added"}});
  const fs::path state = dir / "update.toml";
  REQUIRE(save_update_state(
      state, {.latest_version = "99.0.0",
              .ready_version = "99.0.0",
              .ready_path = kirari::core::to_utf8(folder / ".kirari-update" / "99.0.0" / "kirari")}));
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = folder};
  const auto installed = install_at_close(state, place, kDoesNotStart, kNoUnpack);
  REQUIRE_FALSE(installed);
  CHECK(read(folder / std::string(kPlayer)) == "old player");
  CHECK(read(folder / "lib" / "liba.so") == "old lib");
  CHECK_FALSE(fs::exists(folder / "lib" / "libnew.so"));
  const UpdateState after = load_update_state(state);
  CHECK(after.refused_version == "99.0.0");
  CHECK(read_copy_record(place).empty());
  CHECK(after.last_error.contains("GLIBC"));
  // Not downloaded again: the player waits for a newer version.
  const UpdateFetch no_manifest = [](std::string_view, const fs::path&, int,
                                     const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    FAIL("no manifest wanted");
    return {};
  };
  int calls = 0;
  CHECK(download_update(state, place, {}, {}, no_manifest, serving("x", calls), kNoUnpack).has_value());
  CHECK(calls == 0);
}

TEST_CASE("updates: a download left unprepared by the video is prepared at closing", "[update-install]") {
  const kirari::test::ScratchDir dir("update-late");
  const fs::path folder = dir / "player";
  write(folder / std::string(kPlayer), "old player");
  const std::string archive = "the archive";
  const fs::path file = update_downloads(dir / "data") / "99.0.0" / "k.tar.gz";
  write(file, archive);
  const fs::path state = dir / "data" / "update.toml";
  REQUIRE(save_update_state(state, {.latest_version = "99.0.0",
                                    .fetched_version = "99.0.0",
                                    .fetched_path = kirari::core::to_utf8(file),
                                    .fetched_section = "linux-x64",
                                    .fetched_sha256 = kirari::core::sha256_hex(archive)}));
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = folder};
  const auto installed =
      install_at_close(state, place, kStarts, unpacking("kirari", {{std::string(kPlayer), "new player"}}));
  REQUIRE(installed);
  CHECK(*installed);
  CHECK(read(folder / std::string(kPlayer)) == "new player");
  CHECK(load_update_state(state).fetched_version.empty());
}

TEST_CASE("updates: a download left unprepared by the video is prepared once the video ends",
          "[update-install]") {
  const kirari::test::ScratchDir dir("update-after-video");
  const fs::path folder = dir / "player";
  write(folder / std::string(kPlayer), "old player");
  const std::string archive = "the archive";
  const fs::path file = update_downloads(dir / "data") / "99.0.0" / "k.tar.gz";
  write(file, archive);
  const fs::path state = dir / "data" / "update.toml";
  REQUIRE(save_update_state(state, {.latest_version = "99.0.0",
                                    .fetched_version = "99.0.0",
                                    .fetched_path = kirari::core::to_utf8(file),
                                    .fetched_section = "linux-x64",
                                    .fetched_sha256 = kirari::core::sha256_hex(archive)}));
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = folder};
  // The updates thread's round, before any closing: the unpacking is done there.
  REQUIRE(prepare_downloaded(state, place, {}, unpacking("kirari", {{std::string(kPlayer), "new player"}})));
  const UpdateState prepared = load_update_state(state);
  CHECK(prepared.ready_version == "99.0.0");
  CHECK(prepared.fetched_version.empty());
  CHECK(read(folder / std::string(kPlayer)) == "old player");
  // A second round has nothing left to do; the closing only swaps.
  REQUIRE(prepare_downloaded(state, place, {}, kNoUnpack));
  const auto installed = install_at_close(state, place, kStarts, kNoUnpack);
  REQUIRE(installed);
  CHECK(*installed);
  CHECK(read(folder / std::string(kPlayer)) == "new player");
}

TEST_CASE("updates: a preparation that failed waits its delay (F39-01)", "[update-install]") {
  const kirari::test::ScratchDir dir("update-prepare-delay");
  const fs::path folder = dir / "player";
  write(folder / std::string(kPlayer), "old player");
  const std::string archive = "the archive";
  const fs::path file = update_downloads(dir / "data") / "99.0.0" / "k.tar.gz";
  write(file, archive);
  const fs::path state = dir / "data" / "update.toml";
  REQUIRE(save_update_state(state, {.latest_version = "99.0.0",
                                    .fetched_version = "99.0.0",
                                    .fetched_path = kirari::core::to_utf8(file),
                                    .fetched_section = "linux-x64",
                                    .fetched_sha256 = kirari::core::sha256_hex(archive)}));
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = folder};
  int unpacks = 0;
  const Unpack refusing = [&unpacks](const fs::path&, const fs::path&,
                                     const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    ++unpacks;
    return kirari::refuse(kirari::RefusalCode::IoFailed, "no space left on device");
  };
  CHECK_FALSE(prepare_downloaded(state, place, {}, refusing));
  const UpdateState failed = load_update_state(state);
  CHECK(failed.attempt_version == "99.0.0");
  CHECK(failed.attempt_failures == 1);
  // The next round, 30 seconds later, leaves it alone until the delay has passed.
  CHECK(prepare_downloaded(state, place, {}, refusing));
  CHECK(unpacks == 1);
  CHECK(load_update_state(state).attempt_failures == 1);
  // "Restart to install" still prepares it at closing: the user asked for it.
  const auto installed =
      install_at_close(state, place, kStarts, unpacking("kirari", {{std::string(kPlayer), "new player"}}));
  REQUIRE(installed);
  CHECK(*installed);
}

TEST_CASE("updates: a restart to install prepares the download before the window goes", "[update-install]") {
  const kirari::test::ScratchDir dir("update-prepare-asked");
  const fs::path folder = dir / "player";
  write(folder / std::string(kPlayer), "old player");
  const std::string archive = "the archive";
  const fs::path file = update_downloads(dir / "data") / "99.0.0" / "k.tar.gz";
  write(file, archive);
  const fs::path state = dir / "data" / "update.toml";
  const UpdateState fetched{.latest_version = "99.0.0",
                            .fetched_version = "99.0.0",
                            .fetched_path = kirari::core::to_utf8(file),
                            .fetched_section = "linux-x64",
                            .fetched_sha256 = kirari::core::sha256_hex(archive)};
  REQUIRE(save_update_state(state, fetched));
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = folder};
  // Without "Restart to install", nothing is asked: no screen, and nothing prepared.
  CHECK_FALSE(asked_unprepared(load_update_state(state), place));
  REQUIRE(prepare_asked(state, place, {}, kNoUnpack));
  CHECK(load_update_state(state).ready_version.empty());

  REQUIRE(kirari::app::play::change_update_state(state, [](UpdateState& s) { s.install_asked = true; }));
  CHECK(asked_unprepared(load_update_state(state), place));
  // The updates thread is unpacking it: its work is waited for, not done a second time.
  std::promise<void> unpacking_now;
  std::promise<void> go_on;
  const Unpack slow = [&, unpack = unpacking("kirari", {{std::string(kPlayer), "new player"}})](
                          const fs::path& from, const fs::path& into, const std::stop_token& stop) {
    unpacking_now.set_value();
    go_on.get_future().wait();
    return unpack(from, into, stop);
  };
  auto round = std::async(std::launch::async, [&] { return prepare_downloaded(state, place, {}, slow); });
  unpacking_now.get_future().wait();
  auto asked = std::async(std::launch::async, [&] { return prepare_asked(state, place, {}, kNoUnpack); });
  CHECK(asked.wait_for(std::chrono::milliseconds(200)) == std::future_status::timeout);
  // "Cancel" meanwhile does not wait for it.
  std::stop_source cancelled;
  cancelled.request_stop();
  const auto stopped = prepare_asked(state, place, cancelled.get_token(), kNoUnpack);
  REQUIRE_FALSE(stopped);
  CHECK(stopped.error().code == kirari::RefusalCode::Cancelled);
  go_on.set_value();
  REQUIRE(round.get());
  REQUIRE(asked.get());
  CHECK(load_update_state(state).ready_version == "99.0.0");
  CHECK_FALSE(asked_unprepared(load_update_state(state), place));

  // Nobody prepared it, and an earlier attempt waits its delay: the user asked, it is prepared now.
  write(file, archive);
  REQUIRE(kirari::app::play::change_update_state(state, [&](UpdateState& s) {
    s = fetched;
    s.install_asked = true;
    s.attempt_version = "99.0.0";
    s.retry_after_unix = kirari::core::unix_now_s() + 3600;
  }));
  REQUIRE(prepare_asked(state, place, {}, unpacking("kirari", {{std::string(kPlayer), "new player"}})));
  CHECK(load_update_state(state).ready_version == "99.0.0");
  // The closing only swaps.
  const auto installed = install_at_close(state, place, kStarts, kNoUnpack);
  REQUIRE(installed);
  CHECK(*installed);
}

TEST_CASE("updates: a refused version asked again during a video installs at the restart (F39-02)",
          "[update-install]") {
  const kirari::test::ScratchDir dir("update-refused-again");
  const fs::path folder = dir / "player";
  write(folder / std::string(kPlayer), "old player");
  const std::string archive = "the archive";
  const fs::path file = update_downloads(dir / "data") / "99.0.0" / "k.tar.gz";
  write(file, archive);
  const fs::path state = dir / "data" / "update.toml";
  REQUIRE(save_update_state(state, {.latest_version = "99.0.0",
                                    .fetched_version = "99.0.0",
                                    .fetched_path = kirari::core::to_utf8(file),
                                    .fetched_section = "linux-x64",
                                    .fetched_sha256 = kirari::core::sha256_hex(archive),
                                    .refused_version = "99.0.0"}));
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = folder};
  const UpdateFetch no_manifest = [](std::string_view, const fs::path&, int,
                                     const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    FAIL("no manifest wanted");
    return {};
  };
  int calls = 0;
  // "Install now" during a video: downloaded (already here), the unpacking left to the closing.
  const auto asked = download_update(state, place, {.playing = [] { return true; }, .manual = true}, {},
                                     no_manifest, serving(archive, calls), kNoUnpack);
  REQUIRE(asked);
  CHECK(asked->contains("99.0.0"));
  CHECK(calls == 0);
  CHECK(installs_at_close(load_update_state(state), place));
  // "Restart to install": the closing prepares and installs it.
  const auto installed =
      install_at_close(state, place, kStarts, unpacking("kirari", {{std::string(kPlayer), "new player"}}));
  REQUIRE(installed);
  CHECK(*installed);
  CHECK(read(folder / std::string(kPlayer)) == "new player");
}

TEST_CASE("updates: a fetched file that cannot be read this time is kept (E39-02)", "[update-install]") {
  const kirari::test::ScratchDir dir("update-unreadable-fetched");
  const fs::path folder = dir / "player";
  write(folder / std::string(kPlayer), "old player");
  const std::string archive = "the archive";
  const fs::path file = update_downloads(dir / "data") / "99.0.0" / "k.tar.gz";
  write(file, archive);
  const fs::path state = dir / "data" / "update.toml";
  REQUIRE(save_update_state(state, {.latest_version = "99.0.0",
                                    .fetched_version = "99.0.0",
                                    .fetched_path = kirari::core::to_utf8(file),
                                    .fetched_section = "linux-x64",
                                    .fetched_sha256 = kirari::core::sha256_hex(archive)}));
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = folder};
  {
    const Unreadable held(file);
    REQUIRE_FALSE(std::ifstream(file, std::ios::binary).is_open());
    CHECK_FALSE(prepare_downloaded(state, place, {}, kNoUnpack));
  }
  CHECK(fs::exists(file));
  const UpdateState kept = load_update_state(state);
  CHECK(kept.fetched_version == "99.0.0");
  CHECK(kept.fetched_path == kirari::core::to_utf8(file));
  // Readable again: the next round prepares it.
  REQUIRE(prepare_downloaded(state, place, {}, unpacking("kirari", {{std::string(kPlayer), "new player"}})));
  CHECK(load_update_state(state).ready_version == "99.0.0");
}

TEST_CASE("updates: a swap that fails is said and keeps the prepared update (F39-04)", "[update-install]") {
  const kirari::test::ScratchDir dir("update-swap-fails");
  const fs::path folder = dir / "player";
  const fs::path prepared = folder / ".kirari-update" / "99.0.0" / "kirari";
  write(folder / std::string(kPlayer), "old player");
  write(folder / "held.so", "old");
  write_package(prepared, {{std::string(kPlayer), "new player"}, {"held.so", "new"}});
  const fs::path state = dir / "update.toml";
  REQUIRE(save_update_state(state, {.latest_version = "99.0.0",
                                    .ready_version = "99.0.0",
                                    .ready_path = kirari::core::to_utf8(prepared)}));
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = folder};
  fail_renames_for_tests("held.so");
  const auto refused = install_at_close(state, place, kStarts, kNoUnpack);
  fail_renames_for_tests("");
  CHECK_FALSE(refused);
  CHECK(read(folder / std::string(kPlayer)) == "old player");
  const UpdateState after = load_update_state(state);
  CHECK(after.notice.contains("99.0.0"));
  CHECK(after.ready_version == "99.0.0");
  // The file released, the next restart installs it without a new download.
  const auto installed = install_at_close(state, place, kStarts, kNoUnpack);
  REQUIRE(installed);
  CHECK(*installed);
  CHECK(read(folder / "held.so") == "new");
}

TEST_CASE("updates: a prepared tree cut short of its list is not swapped in", "[update-install]") {
  const kirari::test::ScratchDir dir("update-list-gone");
  const fs::path folder = dir / "player";
  const fs::path prepared = folder / ".kirari-update" / "99.0.0" / "kirari";
  write(folder / std::string(kPlayer), "old player");
  write(folder / "lib" / "liba.so", "old lib");
  // What a crash in the middle of a swap leaves here: the list itself had already moved.
  write(prepared / std::string(kPlayer), "new player");
  const fs::path state = dir / "update.toml";
  REQUIRE(save_update_state(state, {.latest_version = "99.0.0",
                                    .ready_version = "99.0.0",
                                    .ready_path = kirari::core::to_utf8(prepared)}));
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = folder};
  CHECK_FALSE(install_at_close(state, place, kStarts, kNoUnpack));
  CHECK(read(folder / std::string(kPlayer)) == "old player");
  CHECK(load_update_state(state).ready_version.empty());
}

TEST_CASE("updates: after a failed swap, only a whole prepared update is kept", "[update-install]") {
  const kirari::test::ScratchDir dir("update-not-given-back");
  const fs::path folder = dir / "player";
  const fs::path prepared = folder / ".kirari-update" / "99.0.0" / "kirari";
  write(folder / std::string(kPlayer), "old player");
  // Obsolete, so it moves after the new files; its name makes both its move and theirs back fail.
  write(folder / "gone.kirari-bad", "old");
  write(folder / "kirari-files.txt", std::string(kPlayer) + "\ngone.kirari-bad\n");
  write_package(prepared, {{std::string(kPlayer), "new player"}, {"added.so", "new"}});
  const fs::path state = dir / "update.toml";
  REQUIRE(save_update_state(state, {.latest_version = "99.0.0",
                                    .ready_version = "99.0.0",
                                    .ready_path = kirari::core::to_utf8(prepared)}));
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = folder};
  fail_renames_for_tests(".kirari-bad");
  const auto refused = install_at_close(state, place, kStarts, kNoUnpack);
  fail_renames_for_tests("");
  CHECK_FALSE(refused);
  CHECK(read(folder / std::string(kPlayer)) == "old player");
  CHECK(read(folder / "gone.kirari-bad") == "old");
  CHECK_FALSE(fs::exists(folder / "added.so"));
  const UpdateState after = load_update_state(state);
  CHECK(after.notice.contains("99.0.0"));
  CHECK(after.ready_version.empty());  // to download again
}

TEST_CASE("updates: a preparation that fails at closing is said", "[update-install]") {
  const kirari::test::ScratchDir dir("update-late-fails");
  const fs::path folder = dir / "player";
  write(folder / std::string(kPlayer), "old player");
  const std::string archive = "the archive";
  const fs::path file = update_downloads(dir / "data") / "99.0.0" / "k.tar.gz";
  write(file, archive);
  const fs::path state = dir / "data" / "update.toml";
  REQUIRE(save_update_state(state, {.latest_version = "99.0.0",
                                    .fetched_version = "99.0.0",
                                    .fetched_path = kirari::core::to_utf8(file),
                                    .fetched_section = "linux-x64",
                                    .fetched_sha256 = kirari::core::sha256_hex(archive),
                                    .install_asked = true}));
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = folder};
  const auto held = lock_install(state.parent_path(), true);
  REQUIRE(held);
  const Unpack full = [](const fs::path&, const fs::path&,
                         const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    return kirari::refuse(kirari::RefusalCode::InsufficientSpace, "disk full");
  };
  CHECK_FALSE(install_if_asked(state, place, true, *held, kStarts, full));
  const UpdateState after = load_update_state(state);
  CHECK(after.notice == "Kirari 99.0.0 could not be installed");
  CHECK(after.last_error == "disk full");
  CHECK(after.fetched_version == "99.0.0");  // kept: the next restart tries again
  CHECK(after.attempt_failures == 1);
}

TEST_CASE("updates: a downloaded file that changed is said at closing", "[update-install]") {
  const kirari::test::ScratchDir dir("update-late-changed");
  const fs::path folder = dir / "player";
  write(folder / std::string(kPlayer), "old player");
  const fs::path file = update_downloads(dir / "data") / "99.0.0" / "k.tar.gz";
  write(file, "changed since");
  const fs::path state = dir / "data" / "update.toml";
  REQUIRE(save_update_state(state, {.latest_version = "99.0.0",
                                    .fetched_version = "99.0.0",
                                    .fetched_path = kirari::core::to_utf8(file),
                                    .fetched_section = "linux-x64",
                                    .fetched_sha256 = kirari::core::sha256_hex("the archive")}));
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = folder};
  CHECK_FALSE(install_at_close(state, place, kStarts, kNoUnpack));
  const UpdateState after = load_update_state(state);
  CHECK(after.notice == "Kirari 99.0.0 could not be installed");
  CHECK_FALSE(after.last_error.empty());
}

TEST_CASE("updates: a downloaded file that changed is said when the restart prepares it",
          "[update-install]") {
  const kirari::test::ScratchDir dir("update-asked-changed");
  const fs::path folder = dir / "player";
  write(folder / std::string(kPlayer), "old player");
  const fs::path file = update_downloads(dir / "data") / "99.0.0" / "k.tar.gz";
  write(file, "changed since");
  const fs::path state = dir / "data" / "update.toml";
  REQUIRE(save_update_state(state, {.latest_version = "99.0.0",
                                    .fetched_version = "99.0.0",
                                    .fetched_path = kirari::core::to_utf8(file),
                                    .fetched_section = "linux-x64",
                                    .fetched_sha256 = kirari::core::sha256_hex("the archive"),
                                    .install_asked = true}));
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = folder};
  REQUIRE(asked_unprepared(load_update_state(state), place));
  const auto prepared = prepare_asked(state, place, {}, kNoUnpack);
  REQUIRE_FALSE(prepared);
  CHECK(load_update_state(state).fetched_version.empty());  // forgotten with the file, downloaded again
  install_held_back(state, true, prepared.error(), "99.0.0");
  const UpdateState after = load_update_state(state);
  CHECK(after.notice == "Kirari 99.0.0 could not be installed");
  CHECK(after.last_error == prepared.error().detail);
  CHECK_FALSE(after.install_asked);
}

TEST_CASE("updates: a swap that cannot be recorded is said and keeps the prepared update",
          "[update-install]") {
  const kirari::test::ScratchDir dir("update-no-record");
  const fs::path folder = dir / "player";
  const fs::path prepared = folder / ".kirari-update" / "99.0.0" / "kirari";
  write(folder / std::string(kPlayer), "old player");
  write_package(prepared, {{std::string(kPlayer), "new player"}});
  const fs::path state = dir / "update.toml";
  REQUIRE(save_update_state(state, {.latest_version = "99.0.0",
                                    .ready_version = "99.0.0",
                                    .ready_path = kirari::core::to_utf8(prepared)}));
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = folder};
  // A folder in the place of the record: it can be neither read nor replaced.
  write(copy_record_path(place) / "x", "in the way");
  CHECK_FALSE(install_at_close(state, place, kStarts, kNoUnpack));
  CHECK(read(folder / std::string(kPlayer)) == "old player");
  const UpdateState after = load_update_state(state);
  CHECK(after.notice == "Kirari 99.0.0 could not be installed");
  CHECK(after.ready_version == "99.0.0");
}

TEST_CASE("updates: an installation another process holds back is said", "[update-install]") {
  const kirari::test::ScratchDir dir("update-lock-held");
  const fs::path state = dir / "update.toml";
  const kirari::Refusal busy{kirari::RefusalCode::CacheBusy, "held by another process"};
  UpdateState asked{.latest_version = "99.0.0", .ready_version = "99.0.0", .install_asked = true};
  REQUIRE(save_update_state(state, asked));
  install_held_back(state, true, busy);
  UpdateState after = load_update_state(state);
  CHECK(after.notice == "Kirari 99.0.0 could not be installed");
  CHECK(after.last_error == busy.detail);
  CHECK_FALSE(after.install_asked);
  CHECK(after.ready_version == "99.0.0");
  // Closed without restarting: the request goes, without a word.
  REQUIRE(save_update_state(state, asked));
  install_held_back(state, false, busy);
  after = load_update_state(state);
  CHECK(after.notice.empty());
  CHECK_FALSE(after.install_asked);
  // Only the end of a trial needed the lock.
  asked.install_asked = false;
  REQUIRE(save_update_state(state, asked));
  install_held_back(state, true, busy);
  CHECK(load_update_state(state).notice.empty());
}

#ifdef __linux__
TEST_CASE("updates: a copy without room for the unpacked update is told before the download",
          "[update-install]") {
  const kirari::test::ScratchDir dir("update-room");
  const kirari::core::UpdatePackage package = package_of("k.tar.gz", "the archive");
  CHECK_FALSE(lacking_install_space(package, {.kind = InstallKind::LinuxArchive, .target = dir.path()}));
  // /proc has no free byte.
  const auto full = lacking_install_space(package, {.kind = InstallKind::LinuxArchive, .target = "/proc"});
  REQUIRE(full);
  CHECK(full->code == kirari::RefusalCode::InsufficientSpace);
  CHECK(lacking_install_space(package, {.kind = InstallKind::AppImage, .target = "/proc/kirari.AppImage"}));
}
#endif

TEST_CASE("updates: a skipped version leaves nothing on the disk", "[update-install]") {
  const kirari::test::ScratchDir dir("update-skipped-files");
  fs::create_directories(dir / "data");
  const fs::path folder = dir / "player";
  const fs::path prepared = folder / ".kirari-update" / "99.0.0" / "kirari";
  write_package(prepared, {{std::string(kPlayer), "new player"}});
  const fs::path file = update_downloads(dir / "data") / "99.0.0" / "k.tar.gz";
  write(file, "the archive");
  UpdateState state{.latest_version = "99.0.0",
                    .fetched_version = "99.0.0",
                    .fetched_path = kirari::core::to_utf8(file),
                    .ready_version = "99.0.0",
                    .ready_path = kirari::core::to_utf8(prepared)};
  skip_version(state, "99.0.0");
  REQUIRE(save_update_state(dir / "data" / "update.toml", state));
  clean_install_leftovers({.kind = InstallKind::LinuxArchive, .target = folder},
                          dir / "data" / "update.toml");
  CHECK_FALSE(fs::exists(prepared));
  CHECK_FALSE(fs::exists(file.parent_path()));
}

TEST_CASE("updates: \"Install now\" takes back a version skipped or put off", "[update-install]") {
  const kirari::test::ScratchDir dir("update-unskipped");
  const fs::path state = dir / "update.toml";
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = dir / "player"};
  const UpdateFetch away = [](std::string_view, const fs::path&, int,
                              const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    return kirari::refuse(kirari::RefusalCode::DecodeFailed, "no Internet connection");
  };
  int calls = 0;
  const UpdateState set_aside{.latest_version = "99.0.0",
                              .skipped_version = "99.0.0",
                              .remind_version = "99.0.0",
                              .remind_after_unix = std::int64_t{4'000'000'000}};
  REQUIRE(save_update_state(state, set_aside));
  CHECK_FALSE(download_update(state, place, {}, {}, away, serving("x", calls), kNoUnpack));
  CHECK(load_update_state(state).skipped_version == "99.0.0");  // "Install automatically"
  CHECK_FALSE(download_update(state, place, {.manual = true}, {}, away, serving("x", calls), kNoUnpack));
  const UpdateState asked = load_update_state(state);
  CHECK(asked.skipped_version.empty());
  CHECK(asked.remind_version.empty());
}

TEST_CASE("updates: a prepared update that is missing is forgotten, the player stays", "[update-install]") {
  const kirari::test::ScratchDir dir("update-missing");
  const fs::path folder = dir / "player";
  write(folder / std::string(kPlayer), "old player");
  const fs::path state = dir / "update.toml";
  // A path outside the unpacking folder is never installed (another copy's: left to it).
  REQUIRE(
      save_update_state(state, {.ready_version = "99.0.0", .ready_path = kirari::core::to_utf8(dir.path())}));
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = folder};
  CHECK_FALSE(*install_at_close(state, place, kStarts, kNoUnpack));
  CHECK(read(folder / std::string(kPlayer)) == "old player");
  // Prepared here, then gone: forgotten.
  REQUIRE(save_update_state(
      state, {.ready_version = "99.0.0",
              .ready_path = kirari::core::to_utf8(folder / ".kirari-update" / "99.0.0" / "x")}));
  CHECK_FALSE(install_at_close(state, place, kStarts, kNoUnpack));
  CHECK(read(folder / std::string(kPlayer)) == "old player");
  const UpdateState after = load_update_state(state);
  CHECK(after.ready_version.empty());
  CHECK_FALSE(after.last_error.empty());
  // A version that is not newer than the installed one is not installed.
  REQUIRE(save_update_state(state, {.ready_version = "0.0.0", .ready_path = "x"}));
  CHECK_FALSE(*install_at_close(state, place, kStarts, kNoUnpack));
}

TEST_CASE("updates: the leftovers of the last installation go at launch", "[update-install]") {
  const kirari::test::ScratchDir dir("update-leftovers");
  // The player's data folder always exists; under Windows, the downloads go to the local one instead.
  fs::create_directories(dir / "data");
  const fs::path folder = dir / "player";
  write(folder / (std::string(kPlayer) + ".kirari-bad"), "undone");
  write(folder / "lib" / "liba.so.kirari-old", "old");
  write(folder / ".kirari-update" / "98.0.0" / "kirari" / std::string(kPlayer), "older");
  write(folder / ".kirari-update" / "99.0.0.part" / "kirari" / std::string(kPlayer), "half unpacked");
  write(folder / "lib" / "liba.so", "kept");
  write(folder / "kirari-files.txt", std::string(kPlayer) + "\nlib/liba.so\n");
  // Only the package's own files are looked at: the folder may hold anything else.
  write(folder / "notes.txt.kirari-old", "the user's");
  const fs::path downloads = update_downloads(dir / "data");
  write(downloads / "99.0.0" / "kirari-linux-x64.tar.gz.part", "half");
  write(downloads / "98.0.0" / "kirari-linux-x64.tar.gz", "older");
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = folder};
  // A newer version is still announced: its .part stays, to be resumed.
  const fs::path state = dir / "data" / "update.toml";
  REQUIRE(save_update_state(state, {.latest_version = "99.0.0"}));
  clean_install_leftovers(place, state);
  CHECK_FALSE(fs::exists(folder / (std::string(kPlayer) + ".kirari-bad")));
  CHECK_FALSE(fs::exists(folder / "lib" / "liba.so.kirari-old"));
  CHECK_FALSE(fs::exists(folder / ".kirari-update"));
  CHECK(fs::exists(folder / "lib" / "liba.so"));
  CHECK(fs::exists(folder / "notes.txt.kirari-old"));
  CHECK(fs::exists(downloads / "99.0.0" / "kirari-linux-x64.tar.gz.part"));
  CHECK_FALSE(fs::exists(downloads / "98.0.0"));
  // The update ready to install stays, and a kept swap keeps its old files.
  write(folder / ".kirari-update" / "99.0.0" / "kirari" / std::string(kPlayer), "ready");
  write(folder / "lib" / "liba.so.kirari-old", "old");
  write(folder / ".kirari-update-journal", "R lib/liba.so\n");
  REQUIRE(save_update_state(
      state, {.latest_version = "99.0.0",
              .ready_version = "99.0.0",
              .ready_path = kirari::core::to_utf8(folder / ".kirari-update" / "99.0.0" / "kirari")}));
  clean_install_leftovers(place, state);
  CHECK(fs::exists(folder / ".kirari-update" / "99.0.0" / "kirari" / std::string(kPlayer)));
  CHECK(fs::exists(folder / "lib" / "liba.so.kirari-old"));
  CHECK_FALSE(fs::exists(downloads / "99.0.0"));
}

TEST_CASE("updates: what a renamed AppImage left beside it goes at launch", "[update-install]") {
  const kirari::test::ScratchDir dir("update-appimage-renamed");
  fs::create_directories(dir / "data");
  const fs::path state = dir / "data" / "update.toml";
  REQUIRE(save_update_state(state, {}));
  // Renamed during its trial: its old image and its record keep the name it had.
  write(dir / "Kirari.AppImage", "new image");
  for (const char* left : {".Kirari-0.13.1.AppImage.kirari-old", ".Kirari-0.13.1.AppImage.kirari-trial",
                           ".Kirari-0.13.1.AppImage.0.14.0.kirari-new"})
    write(dir / left, "left");
  // Another copy, in trial, and the files of no copy.
  write(dir / "Other.AppImage", "other image");
  const std::vector<std::string> kept{".Other.AppImage.kirari-old",
                                      ".Other.AppImage.kirari-trial",
                                      ".Other.AppImage.0.14.0.kirari-new",
                                      ".hidden.AppImage",
                                      "notes.kirari-old",
                                      ".kirari-old"};
  for (const std::string& name : kept) write(dir / name, "kept");
  clean_install_leftovers({.kind = InstallKind::AppImage, .target = dir / "Kirari.AppImage"}, state);
  CHECK_FALSE(fs::exists(dir / ".Kirari-0.13.1.AppImage.kirari-old"));
  CHECK_FALSE(fs::exists(dir / ".Kirari-0.13.1.AppImage.kirari-trial"));
  CHECK_FALSE(fs::exists(dir / ".Kirari-0.13.1.AppImage.0.14.0.kirari-new"));
  CHECK(fs::exists(dir / "Kirari.AppImage"));
  for (const std::string& name : kept) {
    CAPTURE(name);
    CHECK(fs::exists(dir / name));
  }
}

TEST_CASE("updates: an update.toml that does not read loses nothing prepared", "[update-install]") {
  const kirari::test::ScratchDir dir("update-leftovers-unread");
  const fs::path folder = dir / "player";
  const fs::path prepared = folder / ".kirari-update" / "99.0.0" / "kirari";
  write_package(prepared, {{std::string(kPlayer), "new player"}});
  const fs::path file = update_downloads(dir / "data") / "99.0.0" / "k.tar.gz";
  write(file, "the archive");
  // Present, not readable, as a file an antivirus holds.
  fs::create_directories(dir / "data" / "update.toml");
  clean_install_leftovers({.kind = InstallKind::LinuxArchive, .target = folder},
                          dir / "data" / "update.toml");
  CHECK(fs::exists(prepared / std::string(kPlayer)));
  CHECK(fs::exists(file));
}

TEST_CASE("updates: without a newer version, or elsewhere, nothing is downloaded", "[update-install]") {
  const kirari::test::ScratchDir dir("update-download");
  const fs::path state = dir / "update.toml";
  const UpdateFetch no_manifest = [](std::string_view, const fs::path&, int,
                                     const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    FAIL("no manifest wanted");
    return {};
  };
  int calls = 0;
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = dir / "player"};
  CHECK(download_update(state, place, {}, {}, no_manifest, serving("x", calls), kNoUnpack).has_value());
  const fs::path prepared = dir / "player" / ".kirari-update" / "99.0.0" / "kirari";
  write(prepared / std::string(kPlayer), "new player");
  REQUIRE(save_update_state(state, {.latest_version = "99.0.0",
                                    .ready_version = "99.0.0",
                                    .ready_path = kirari::core::to_utf8(prepared)}));
  const auto ready = download_update(state, place, {}, {}, no_manifest, serving("x", calls), kNoUnpack);
  REQUIRE(ready);
  CHECK(ready->contains("99.0.0"));
  REQUIRE(save_update_state(state, {.latest_version = "99.0.0"}));
  CHECK_FALSE(download_update(state, {}, {}, {}, no_manifest, serving("x", calls), kNoUnpack));
  // After a failure, the same version waits, without asking the server.
  REQUIRE(save_update_state(state, {.latest_version = "99.0.0",
                                    .attempt_version = "99.0.0",
                                    .attempt_failures = 1,
                                    .retry_after_unix = std::int64_t{4'000'000'000}}));
  CHECK(download_update(state, place, {}, {}, no_manifest, serving("x", calls), kNoUnpack).has_value());
  CHECK(calls == 0);
  CHECK(retry_delay_seconds(1) == 3600);
  CHECK(retry_delay_seconds(2) == 4 * 3600);
  CHECK(retry_delay_seconds(9) == 24 * 3600);
}

TEST_CASE("updates: nothing goes over a version still in trial, nor another copy's update",
          "[update-install]") {
  const kirari::test::ScratchDir dir("update-over-trial");
  const fs::path folder = dir / "player";
  write(folder / std::string(kPlayer), "player in trial");
  write(folder / ".kirari-update" / "99.0.1" / "kirari" / std::string(kPlayer), "next");
  const fs::path state = dir / "update.toml";
  const std::string ready = kirari::core::to_utf8(folder / ".kirari-update" / "99.0.1" / "kirari");
  REQUIRE(save_update_state(state, {.ready_version = "99.0.1", .ready_path = ready}));
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = folder};
  REQUIRE(write_copy_record(place, {.version = "99.0.0"}));
  CHECK_FALSE(*install_at_close(state, place, kStarts, kNoUnpack));
  CHECK(read(folder / std::string(kPlayer)) == "player in trial");
  CHECK(load_update_state(state).ready_version == "99.0.1");
  CHECK_FALSE(installs_at_close(load_update_state(state), place));
  // Once the trial is over, the next version goes in.
  REQUIRE(write_copy_record(place, {}));
  CHECK(installs_at_close(load_update_state(state), place));
  // The update another copy prepared (an AppImage beside this archive) is left to it.
  REQUIRE(save_update_state(state, {.ready_version = "99.0.1", .ready_path = ready}));
  const InstallPlace image{.kind = InstallKind::AppImage, .target = dir / "kirari.AppImage"};
  CHECK_FALSE(*install_at_close(state, image, kStarts, kNoUnpack));
  CHECK(load_update_state(state).ready_version == "99.0.1");
  CHECK(load_update_state(state).attempt_failures == 0);
}

TEST_CASE("updates: \"Install automatically\" only takes a version it may take at launch",
          "[update-install]") {
  const kirari::test::ScratchDir dir("update-due");
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = dir / "player"};
  write(dir / "player" / std::string(kPlayer), "98 player");
  const std::int64_t now = 1'800'000'000;
  CHECK(install_due({.latest_version = "99.0.0"}, place, now));
  CHECK_FALSE(install_due({}, place, now));                                     // up to date
  CHECK_FALSE(install_due({.latest_version = "99.0.0"}, InstallPlace{}, now));  // a system package
  // A version that did not start here waits for the next one; a failure waits for its delay.
  CHECK_FALSE(install_due({.latest_version = "99.0.0", .refused_version = "99.0.0"}, place, now));
  const UpdateState failed{.latest_version = "99.0.0",
                           .attempt_version = "99.0.0",
                           .attempt_failures = 1,
                           .retry_after_unix = now + 60};
  CHECK_FALSE(install_due(failed, place, now));
  CHECK(install_due(failed, place, now + 61));
  // A copy in trial takes nothing over it.
  REQUIRE(write_copy_record(place, {.version = "98.0.0"}));
  CHECK_FALSE(install_due({.latest_version = "99.0.0"}, place, now));
}

TEST_CASE("updates: a known outage does not hold a launch that has the update to download",
          "[update-install]") {
  const kirari::test::ScratchDir dir("update-outage-known");
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = dir / "player"};
  write(dir / "player" / std::string(kPlayer), "98 player");
  const std::int64_t now = 1'800'000'000;
  // The last check got no answer: the download would get none either.
  const UpdateState outage{
      .last_check_unix = now - 90'000, .last_attempt_unix = now - 7'200, .latest_version = "99.0.0"};
  CHECK(launch_step(outage, UpdateMode::Auto, place, now) == LaunchStep::Nothing);
  // "Ask before installing" still offers it: the user answers for the wait.
  CHECK(launch_step(outage, UpdateMode::Ask, place, now) == LaunchStep::Offer);
  // An answer since: installed at the next launch.
  UpdateState back = outage;
  back.last_check_unix = back.last_attempt_unix;
  CHECK(launch_step(back, UpdateMode::Auto, place, now) == LaunchStep::Install);
  // Already prepared, or downloaded, here: no network needed.
  const fs::path prepared = dir / "player" / ".kirari-update" / "99.0.0" / "kirari";
  write(prepared / std::string(kPlayer), "new player");
  UpdateState ready = outage;
  ready.ready_version = "99.0.0";
  ready.ready_path = kirari::core::to_utf8(prepared);
  CHECK(launch_step(ready, UpdateMode::Auto, place, now) == LaunchStep::Install);
  const fs::path file = dir / "update-downloads" / "99.0.0" / "kirari-linux-x64.tar.gz";
  write(file, "archive");
  UpdateState fetched = outage;
  fetched.fetched_version = "99.0.0";
  fetched.fetched_path = kirari::core::to_utf8(file);
  fetched.fetched_section = "linux-x64";
  fetched.fetched_sha256 = kirari::core::sha256_hex("archive");
  CHECK(launch_step(fetched, UpdateMode::Auto, place, now) == LaunchStep::Install);
  // Prepared for an older version than the one to take: the network again.
  ready.ready_version = "98.9.0";
  CHECK(launch_step(ready, UpdateMode::Auto, place, now) == LaunchStep::Nothing);
}

TEST_CASE("updates: an automatic installation without network lets the video start", "[update-install]") {
  const kirari::test::ScratchDir dir("update-outage-found");
  const fs::path state = dir / "update.toml";
  REQUIRE(save_update_state(state, {.latest_version = "99.0.0"}));
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = dir / "player"};
  int calls = 0;
  // curl's codes: no name found, the server unreachable, too long to answer, a certificate or proxy refused.
  for (const int code : {6, 7, 28, 60}) {
    const UpdateFetch away = [code](std::string_view, const fs::path&, int,
                                    const std::stop_token&) -> std::expected<void, kirari::Refusal> {
      return std::unexpected(curl_failure(code, 0));
    };
    const auto got =
        download_update(state, place, {.manual = true}, {}, away, serving("x", calls), kNoUnpack);
    REQUIRE_FALSE(got);
    CHECK_FALSE(failure_holds_launch(got.error(), /*asked=*/false));
    // "Install now" is answered on screen.
    CHECK(failure_holds_launch(got.error(), /*asked=*/true));
  }
  CHECK(calls == 0);
  // A later launch tries again, and the page says why it did not install.
  const UpdateState after = load_update_state(state);
  CHECK(after.attempt_failures == 4);
  CHECK_FALSE(after.last_error.empty());
  // What is wrong with the update or this computer is still said on screen.
  using kirari::RefusalCode;
  for (const RefusalCode code : {RefusalCode::HashMismatch, RefusalCode::IoFailed,
                                 RefusalCode::FileUnwritable, RefusalCode::TrackUnavailable})
    CHECK(failure_holds_launch(kirari::Refusal{code, "why"}, /*asked=*/false));
}

TEST_CASE("updates: the launch screen decides in order: mode, copy, trial, skipped, put off",
          "[update-install]") {
  const kirari::test::ScratchDir dir("update-launch-step");
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = dir / "player"};
  write(dir / "player" / std::string(kPlayer), "98 player");
  const std::int64_t now = 1'800'000'000;
  const UpdateState found{.latest_version = "99.0.0"};
  CHECK(launch_step(found, UpdateMode::Ask, place, now) == LaunchStep::Offer);
  CHECK(launch_step(found, UpdateMode::Auto, place, now) == LaunchStep::Install);
  CHECK(launch_step(found, UpdateMode::Never, place, now) == LaunchStep::Nothing);
  CHECK(launch_step({}, UpdateMode::Ask, place, now) == LaunchStep::Nothing);  // up to date
  // A copy installed by the system gets no screen: playback's notice only.
  CHECK(launch_step(found, UpdateMode::Ask, InstallPlace{}, now) == LaunchStep::Nothing);
  CHECK(launch_step(found, UpdateMode::Auto, InstallPlace{}, now) == LaunchStep::Nothing);
  // Skipped: only a newer version is offered; "Install automatically" ignores the skip.
  UpdateState skipped = found;
  skipped.skipped_version = "99.0.0";
  CHECK(launch_step(skipped, UpdateMode::Ask, place, now) == LaunchStep::Nothing);
  CHECK(launch_step(skipped, UpdateMode::Auto, place, now) == LaunchStep::Install);
  skipped.latest_version = "99.0.1";
  CHECK(launch_step(skipped, UpdateMode::Ask, place, now) == LaunchStep::Offer);
  // Put off: silent until the day is over, and only for the version put off.
  UpdateState later = found;
  later.remind_version = "99.0.0";
  later.remind_after_unix = now + 60;
  CHECK(reminded_later(later, now));
  CHECK(launch_step(later, UpdateMode::Ask, place, now) == LaunchStep::Nothing);
  CHECK(launch_step(later, UpdateMode::Ask, place, now + 61) == LaunchStep::Offer);
  later.latest_version = "99.0.1";
  CHECK_FALSE(reminded_later(later, now));
  CHECK(launch_step(later, UpdateMode::Ask, place, now) == LaunchStep::Offer);
  // A version that did not start here: no offer, nor a new attempt by itself.
  const UpdateState refused{.latest_version = "99.0.0", .refused_version = "99.0.0"};
  CHECK(launch_step(refused, UpdateMode::Ask, place, now) == LaunchStep::Nothing);
  CHECK(launch_step(refused, UpdateMode::Auto, place, now) == LaunchStep::Nothing);
  // A copy in trial takes nothing, whatever the mode.
  REQUIRE(write_copy_record(place, {.version = "98.0.0"}));
  CHECK(launch_step(found, UpdateMode::Ask, place, now) == LaunchStep::Nothing);
  CHECK(launch_step(found, UpdateMode::Auto, place, now) == LaunchStep::Nothing);
}

TEST_CASE("updates: only a restart the user asked for installs at closing", "[update-install]") {
  const kirari::test::ScratchDir dir("update-if-asked");
  const fs::path image = dir / "Apps" / "kirari.AppImage";
  write(image, "old player");
  const InstallPlace place{.kind = InstallKind::AppImage, .target = image};
  const std::string content = "new player";
  write(dir / "downloads" / "99.0.0" / "kirari.AppImage", content);
  const auto prepared = prepare_package(dir / "downloads" / "99.0.0" / "kirari.AppImage",
                                        kirari::core::sha256_hex(content), "99.0.0", place, kNoUnpack, {});
  REQUIRE(prepared);
  const fs::path state = dir / "data" / "update.toml";
  const UpdateState ready{.latest_version = "99.0.0",
                          .ready_version = "99.0.0",
                          .ready_path = kirari::core::to_utf8(prepared->path),
                          .ready_sha256 = prepared->sha256};
  fs::create_directories(state.parent_path());
  const auto held = lock_install(state.parent_path(), true);
  REQUIRE(held);
  // Downloaded, but nobody asked: closing installs nothing.
  REQUIRE(save_update_state(state, ready));
  CHECK_FALSE(*install_if_asked(state, place, true, *held, kStarts, kNoUnpack));
  CHECK(read(image) == "old player");
  // Asked, but the player closes without restarting: nothing, and the request goes.
  UpdateState asked = ready;
  asked.install_asked = true;
  REQUIRE(save_update_state(state, asked));
  CHECK_FALSE(*install_if_asked(state, place, false, *held, kStarts, kNoUnpack));
  CHECK(read(image) == "old player");
  CHECK_FALSE(load_update_state(state).install_asked);
  CHECK(load_update_state(state).ready_version == "99.0.0");
  // The next restart, not asked again, installs nothing either.
  CHECK_FALSE(*install_if_asked(state, place, true, *held, kStarts, kNoUnpack));
  CHECK(read(image) == "old player");
  // Asked and restarting: installed.
  REQUIRE(save_update_state(state, asked));
  CHECK(*install_if_asked(state, place, true, *held, kStarts, kNoUnpack));
  CHECK(read(image) == content);
  CHECK_FALSE(load_update_state(state).install_asked);
}

TEST_CASE("updates: a prepared tree missing a listed file is not swapped in", "[update-install]") {
  const kirari::test::ScratchDir dir("update-incomplete");
  const fs::path folder = dir / "player";
  write(folder / std::string(kPlayer), "old player");
  const fs::path tree = folder / ".kirari-update" / "99.0.0" / "kirari";
  write(tree / std::string(kPlayer), "new player");
  write(tree / "kirari-files.txt", std::string(kPlayer) + "\nlib/liba.so\n");
  const fs::path state = dir / "update.toml";
  REQUIRE(save_update_state(state, {.ready_version = "99.0.0", .ready_path = kirari::core::to_utf8(tree)}));
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = folder};
  CHECK_FALSE(install_at_close(state, place, kStarts, kNoUnpack));
  CHECK(read(folder / std::string(kPlayer)) == "old player");
}

TEST_CASE("updates: another copy's prepared update does not hold this copy back", "[update-install]") {
  const kirari::test::ScratchDir dir("update-other-ready");
  const fs::path state = dir / "update.toml";
  // An AppImage prepared 99.0.0 beside itself, then was deleted or is no longer used.
  const std::string ready = kirari::core::to_utf8(dir / "apps" / ".kirari.AppImage.99.0.0.kirari-new");
  REQUIRE(
      save_update_state(state, {.latest_version = "99.0.0", .ready_version = "99.0.0", .ready_path = ready}));
  const InstallPlace archive{.kind = InstallKind::LinuxArchive, .target = dir / "player"};
  write(dir / "player" / std::string(kPlayer), "98 player");
  int calls = 0;
  std::string address;
  const UpdateFetch manifest = [&](std::string_view url, const fs::path&, int,
                                   const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    ++calls;
    address = url;
    return kirari::refuse(kirari::RefusalCode::IoFailed, "no network in the test");
  };
  const auto answer = download_update(state, archive, {.manual = true, .channel = UpdateChannel::Test}, {},
                                      manifest, serving("x", calls), kNoUnpack);
  CHECK(address == manifest_url(release_repo(), UpdateChannel::Test));  // the channel chosen
  CHECK(calls == 1);                                                    // this copy fetches its own
  CHECK_FALSE(answer);
  CHECK_FALSE(installs_at_close(load_update_state(state), archive));
}

TEST_CASE("updates: a prepared folder that is gone does not count as ready at closing", "[update-install]") {
  const kirari::test::ScratchDir dir("update-ready-gone");
  const fs::path state = dir / "update.toml";
  const InstallPlace place{.kind = InstallKind::WindowsSetup, .target = dir / "player"};
  write(dir / "player" / std::string(kPlayer), "98 player");
  const std::string ready = kirari::core::to_utf8(dir / "player" / std::string(kUnpackFolder) / "99.0.0");
  REQUIRE(
      save_update_state(state, {.latest_version = "99.0.0", .ready_version = "99.0.0", .ready_path = ready}));
  CHECK_FALSE(installs_at_close(load_update_state(state), place));
}
