#include "app/play/system/update_install.h"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "core/utf8_path.h"
#include "onnx/sha256.h"

using namespace kirari::app::play;
namespace fs = std::filesystem;

namespace {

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
          .sha256 = kirari::onnx::sha256_hex(content),
          .size = static_cast<std::int64_t>(content.size())};
}

// The release server: the file's content, appended to what a .part already holds (curl -C -).
PackageFetch serving(const std::string& content, int& calls) {
  return [content, &calls](std::string_view, const fs::path& file, std::int64_t max_bytes, int,
                           const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    ++calls;
    CHECK(max_bytes == static_cast<std::int64_t>(content.size()));
    const auto have = fs::exists(file) ? fs::file_size(file) : 0;
    std::ofstream(file, std::ios::binary | std::ios::app) << content.substr(have);
    return {};
  };
}

// tar, played by the test: the archive's single folder and its files.
Unpack unpacking(const std::string& root, const std::vector<std::pair<std::string, std::string>>& files) {
  return [root, files](const fs::path&, const fs::path& into,
                       const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    for (const auto& [name, text] : files) write(into / root / name, text);
    return {};
  };
}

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
  CHECK(package_section(InstallKind::WindowsSetup) == "windows-setup");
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
  const InstallPlace place{.kind = InstallKind::WindowsSetup, .target = dir / "player"};
  const std::string content = "the new setup";
  int calls = 0;
  const auto prepared = prepare_package(package_of("kirari-windows-x64-setup.exe", content), place,
                                        dir / "downloads", serving(content, calls), kNoUnpack, {});
  REQUIRE(prepared);
  CHECK(prepared->path == dir / "downloads" / "kirari-windows-x64-setup.exe");
  CHECK(prepared->sha256 == kirari::onnx::sha256_hex(content));
  CHECK(read(prepared->path) == content);
  // Ready from an earlier launch: checked again, not downloaded again.
  CHECK(prepare_package(package_of("kirari-windows-x64-setup.exe", content), place, dir / "downloads",
                        serving(content, calls), kNoUnpack, {}));
  CHECK(calls == 1);

  // Another content of the same size: refused, and nothing is kept.
  auto forged = package_of("forged-setup.exe", content);
  int forged_calls = 0;
  const auto refused = prepare_package(forged, place, dir / "downloads",
                                       serving("THE NEW SETUP", forged_calls), kNoUnpack, {});
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == kirari::RefusalCode::HashMismatch);
  CHECK_FALSE(fs::exists(dir / "downloads" / "forged-setup.exe.part"));
  CHECK_FALSE(fs::exists(dir / "downloads" / "forged-setup.exe"));
  // A name that leaves the folder is not followed.
  forged.url = "https://github.com/Ta2b/kirari-player/releases/download/v1/..";
  CHECK_FALSE(
      prepare_package(forged, place, dir / "downloads", serving(content, forged_calls), kNoUnpack, {}));
  CHECK_FALSE(prepare_package(package_of("x.exe", content), {}, dir / "downloads", serving(content, calls),
                              kNoUnpack, {}));
}

TEST_CASE("updates: a cut download goes on where it stopped", "[update-install]") {
  const kirari::test::ScratchDir dir("update-resume");
  const InstallPlace place{.kind = InstallKind::WindowsSetup, .target = dir / "player"};
  const std::string content = "0123456789abcdef";
  write(dir / "downloads" / "setup.exe.part", content.substr(0, 6));
  int calls = 0;
  const auto prepared = prepare_package(package_of("setup.exe", content), place, dir / "downloads",
                                        serving(content, calls), kNoUnpack, {});
  REQUIRE(prepared);
  CHECK(calls == 1);
  CHECK(read(prepared->path) == content);
  // A .part larger than the file is started again.
  write(dir / "downloads" / "other.exe.part", content + "garbage");
  CHECK(prepare_package(package_of("other.exe", content), place, dir / "downloads", serving(content, calls),
                        kNoUnpack, {}));
  CHECK(read(dir / "downloads" / "other.exe") == content);
}

TEST_CASE("updates: the AppImage is replaced when the player closes", "[update-install]") {
  const kirari::test::ScratchDir dir("update-appimage");
  const fs::path image = dir / "Apps" / "kirari.AppImage";
  write(image, "old player");
  const InstallPlace place{.kind = InstallKind::AppImage, .target = image};
  const std::string content = "new player";
  int calls = 0;
  const auto prepared = prepare_package(package_of("kirari-linux-x86_64.AppImage", content), place,
                                        dir / "downloads", serving(content, calls), kNoUnpack, {});
  REQUIRE(prepared);
  CHECK(prepared->path == dir / "Apps" / ".kirari.AppImage.kirari-new");
  CHECK((fs::status(prepared->path).permissions() & fs::perms::owner_exec) != fs::perms::none);
  CHECK(read(image) == "old player");  // nothing changes before the closing
  CHECK_FALSE(fs::exists(dir / "downloads" / "kirari-linux-x86_64.AppImage"));

  const fs::path state = dir / "data" / "update.toml";
  REQUIRE(save_update_state(state, {.latest_version = "99.0.0",
                                    .ready_version = "99.0.0",
                                    .ready_path = kirari::core::to_utf8(prepared->path)}));
  // A relaunch installs it too: the relaunched player is the new one.
  const auto installed = install_at_close(state, place, /*relaunching=*/true);
  REQUIRE(installed);
  CHECK(*installed);
  CHECK(read(image) == content);
  CHECK_FALSE(fs::exists(prepared->path));
  CHECK(load_update_state(state).ready_version.empty());
  // Nothing more to install.
  CHECK_FALSE(*install_at_close(state, place, false));
}

TEST_CASE("updates: the archive replaces the player's files when it closes", "[update-install]") {
  const kirari::test::ScratchDir dir("update-archive");
  const fs::path folder = dir / "kirari-linux-x64";
  write(folder / std::string(kPlayer), "old player");
  write(folder / "lib" / "liba.so", "old lib");
  write(folder / "settings-of-mine.txt", "mine");
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = folder};
  const std::string archive = "an archive";
  int calls = 0;
  const auto prepared = prepare_package(
      package_of("kirari-linux-x64.tar.gz", archive), place, dir / "downloads", serving(archive, calls),
      unpacking("kirari-linux-x64", {{std::string(kPlayer), "new player"},
                                     {"lib/liba.so", "new lib"},
                                     {"models/onnx/span.onnx", "model"},
                                     {"kirari-package.txt", "linux-x64\n"}}),
      {});
  REQUIRE(prepared);
  CHECK(prepared->path == folder / ".kirari-update" / "kirari-linux-x64");
  CHECK_FALSE(fs::exists(dir / "downloads" / "kirari-linux-x64.tar.gz"));  // unpacked, it goes
  CHECK(read(folder / std::string(kPlayer)) == "old player");

  const fs::path state = dir / "data" / "update.toml";
  REQUIRE(save_update_state(
      state, {.ready_version = "99.0.0", .ready_path = kirari::core::to_utf8(prepared->path)}));
  const auto installed = install_at_close(state, place, false);
  REQUIRE(installed);
  CHECK(*installed);
  CHECK(read(folder / std::string(kPlayer)) == "new player");
  CHECK(read(folder / "lib" / "liba.so") == "new lib");
  CHECK(read(folder / "models" / "onnx" / "span.onnx") == "model");
  CHECK(read(folder / "settings-of-mine.txt") == "mine");
  CHECK_FALSE(fs::exists(folder / ".kirari-update"));
  CHECK_FALSE(fs::exists(folder / (std::string(kPlayer) + ".kirari-old")));
  CHECK(load_update_state(state).ready_version.empty());

  // An archive without the player is not prepared.
  const auto empty = prepare_package(package_of("kirari-linux-x64.tar.gz", archive), place, dir / "downloads",
                                     serving(archive, calls), unpacking("x", {{"README.txt", "?"}}), {});
  REQUIRE_FALSE(empty);
  CHECK_FALSE(fs::exists(folder / ".kirari-update"));
}

TEST_CASE("updates: a prepared update that is missing is forgotten, the player stays", "[update-install]") {
  const kirari::test::ScratchDir dir("update-missing");
  const fs::path folder = dir / "player";
  write(folder / std::string(kPlayer), "old player");
  const fs::path state = dir / "update.toml";
  // A path outside the unpacking folder is never installed.
  REQUIRE(
      save_update_state(state, {.ready_version = "99.0.0", .ready_path = kirari::core::to_utf8(dir.path())}));
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = folder};
  CHECK_FALSE(install_at_close(state, place, false));
  CHECK(read(folder / std::string(kPlayer)) == "old player");
  const UpdateState after = load_update_state(state);
  CHECK(after.ready_version.empty());
  CHECK_FALSE(after.last_error.empty());
  // A version that is not newer than the installed one is not installed.
  REQUIRE(save_update_state(state, {.ready_version = "0.0.0", .ready_path = "x"}));
  CHECK_FALSE(*install_at_close(state, place, false));
}

TEST_CASE("updates: a replacement that cannot start moves nothing", "[update-install]") {
  const kirari::test::ScratchDir dir("update-replace");
  write(dir / "new" / "a.txt", "new a");
  write(dir / "new" / "b" / "c.txt", "new c");
  write(dir / "old" / "a.txt", "old a");
  write(dir / "old" / "b", "a file where the new version has a folder");
  CHECK_FALSE(replace_files(dir / "new", dir / "old"));
  CHECK(read(dir / "old" / "a.txt") == "old a");
  CHECK(read(dir / "new" / "a.txt") == "new a");
}

TEST_CASE("updates: the leftovers of the last installation go at launch", "[update-install]") {
  const kirari::test::ScratchDir dir("update-leftovers");
  const fs::path folder = dir / "player";
  write(folder / (std::string(kPlayer) + ".kirari-old"), "old");
  write(folder / "lib" / "liba.so.kirari-old", "old");
  write(folder / ".kirari-update" / "kirari" / std::string(kPlayer), "half unpacked");
  write(folder / "lib" / "liba.so", "kept");
  write(dir / "data" / "update-downloads" / "kirari-linux-x64.tar.gz.part", "half");
  write(dir / "data" / "update-downloads" / "kirari-windows-x64-setup.exe", "installed");
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = folder};
  // A newer version is still announced: its .part stays, to be resumed.
  clean_install_leftovers(place, dir / "data", {.latest_version = "99.0.0"});
  CHECK_FALSE(fs::exists(folder / (std::string(kPlayer) + ".kirari-old")));
  CHECK_FALSE(fs::exists(folder / "lib" / "liba.so.kirari-old"));
  CHECK_FALSE(fs::exists(folder / ".kirari-update"));
  CHECK(fs::exists(folder / "lib" / "liba.so"));
  CHECK(fs::exists(dir / "data" / "update-downloads" / "kirari-linux-x64.tar.gz.part"));
  CHECK_FALSE(fs::exists(dir / "data" / "update-downloads" / "kirari-windows-x64-setup.exe"));
  // The update ready to install stays.
  write(folder / ".kirari-update" / "kirari" / std::string(kPlayer), "ready");
  clean_install_leftovers(
      place, dir / "data",
      {.ready_version = "99.0.0", .ready_path = kirari::core::to_utf8(folder / ".kirari-update" / "kirari")});
  CHECK(fs::exists(folder / ".kirari-update" / "kirari" / std::string(kPlayer)));
  CHECK_FALSE(fs::exists(dir / "data" / "update-downloads" / "kirari-linux-x64.tar.gz.part"));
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
  CHECK(download_update(state, place, {}, no_manifest, serving("x", calls), kNoUnpack).has_value());
  REQUIRE(
      save_update_state(state, {.latest_version = "99.0.0", .ready_version = "99.0.0", .ready_path = "x"}));
  const auto ready = download_update(state, place, {}, no_manifest, serving("x", calls), kNoUnpack);
  REQUIRE(ready);
  CHECK(ready->contains("99.0.0"));
  REQUIRE(save_update_state(state, {.latest_version = "99.0.0"}));
  CHECK_FALSE(download_update(state, {}, {}, no_manifest, serving("x", calls), kNoUnpack));
  CHECK(calls == 0);
}
