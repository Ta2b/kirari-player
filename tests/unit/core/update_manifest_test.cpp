#include "core/update_manifest.h"

#include <string>

#include <catch2/catch_test_macros.hpp>

using namespace kirari::core;

namespace {

constexpr const char* kManifest = R"(version = "0.5.0"
channel = "stable"
date = "2026-10-30"
expires = "2027-02-27"
notes_url = "https://github.com/Ta2b/kirari-player/releases/tag/v0.5.0"
[linux-x64]
url = "https://github.com/Ta2b/kirari-player/releases/download/v0.5.0/kirari-linux-x64.tar.gz"
sha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
size = 123456
)";

}  // namespace

TEST_CASE("manifest: reading", "[update]") {
  const auto manifest = parse_update_manifest(kManifest);
  REQUIRE(manifest);
  CHECK(manifest->version == "0.5.0");
  CHECK(manifest->notes_url == "https://github.com/Ta2b/kirari-player/releases/tag/v0.5.0");
  CHECK(manifest->revoked_keys.empty());
}

TEST_CASE("manifest: the archive sections, the channel and the date do not prevent the notification (B26-07)",
          "[update]") {
  const auto with = [](std::string_view from, std::string_view to) {
    std::string text = kManifest;
    text.replace(text.find(from), from.size(), to);
    return text;
  };
  // An archive of another platform that is empty or in http, an unknown channel, an absurd date: ignored.
  CHECK(parse_update_manifest(with("size = 123456", "size = 0")));
  CHECK(parse_update_manifest(
      with("https://github.com/Ta2b/kirari-player/releases/download", "http://x/releases/download")));
  CHECK(
      parse_update_manifest(with("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", "xyz")));
  CHECK(parse_update_manifest(with("stable", "nightly")));
  CHECK(parse_update_manifest(with("date = \"2026-10-30\"", "date = \"yesterday\"")));
  CHECK(parse_update_manifest(std::string(kManifest) + "[macos-arm64]\nurl = 3\n"));
}

TEST_CASE("manifest: the file sections are read, a damaged one left out", "[update]") {
  const std::string text =
      std::string(kManifest) +
      "[windows-setup]\nurl = \"http://x/kirari-windows-x64-setup.exe\"\n"
      "sha256 = \"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\"\nsize = 9\n"
      "[linux-appimage]\nurl = \"https://x/kirari-linux-x86_64.AppImage\"\n"
      "sha256 = \"0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef\"\nsize = 7\n";
  const auto manifest = parse_update_manifest(text);
  REQUIRE(manifest);
  REQUIRE(manifest->packages.size() == 2);  // the setup in http is left out
  const UpdatePackage* archive = find_package(*manifest, "linux-x64");
  REQUIRE(archive != nullptr);
  CHECK(archive->url ==
        "https://github.com/Ta2b/kirari-player/releases/download/v0.5.0/kirari-linux-x64.tar.gz");
  CHECK(archive->size == 123456);
  const UpdatePackage* image = find_package(*manifest, "linux-appimage");
  REQUIRE(image != nullptr);
  CHECK(image->sha256 == "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef");
  CHECK(find_package(*manifest, "windows-setup") == nullptr);
}

TEST_CASE("manifest: the revoked keys read in lowercase", "[update]") {
  const std::string key(64, 'A');
  const auto manifest =
      parse_update_manifest(std::string(kManifest).insert(0, "revoked_keys = [\"" + key + "\"]\n"));
  REQUIRE(manifest);
  CHECK(manifest->revoked_keys == std::vector<std::string>{std::string(64, 'a')});
  CHECK_FALSE(parse_update_manifest("revoked_keys = [\"ab\"]\n" + std::string(kManifest)));
}

TEST_CASE("manifest: clean refusals", "[update]") {
  const auto with = [](std::string_view from, std::string_view to) {
    std::string text = kManifest;
    text.replace(text.find(from), from.size(), to);
    return text;
  };
  CHECK_FALSE(parse_update_manifest("version = ["));
  CHECK_FALSE(parse_update_manifest(with("0.5.0\"\nchannel", "five\"\nchannel")));
  CHECK_FALSE(
      parse_update_manifest(with("https://github.com/Ta2b/kirari-player/releases/tag", "http://x/tag")));
  CHECK_FALSE(parse_update_manifest(with("expires = \"2027-02-27\"\n", "")));
  CHECK_FALSE(parse_update_manifest(with("2027-02-27", "2027-02-30")));
}

TEST_CASE("manifest: refused after its expiry", "[update]") {
  using namespace std::chrono;
  const auto manifest = parse_update_manifest(kManifest);
  REQUIRE(manifest);
  CHECK_FALSE(manifest_expired(*manifest, sys_days{2027y / February / 27}));
  CHECK(manifest_expired(*manifest, sys_days{2027y / February / 28}));
}

TEST_CASE("versions: order, pre-releases before the final", "[update]") {
  CHECK(compare_versions("0.5.0", "0.4.9") == 1);
  CHECK(compare_versions("0.5.0", "0.5.0") == 0);
  CHECK(compare_versions("0.5.0-preview.2", "0.5.0") == -1);
  CHECK(compare_versions("0.5.0-preview.10", "0.5.0-preview.2") == 1);
  // The final number compares as a number, with or without a dot.
  CHECK(compare_versions("0.5.0-rc10", "0.5.0-rc2") == 1);
  CHECK(compare_versions("0.5.0-rc.2", "0.5.0-rc.10") == -1);
  CHECK(compare_versions("0.5.0-rc2", "0.5.0-rc2") == 0);
  CHECK(compare_versions("0.5.0-beta1", "0.5.0-rc1") == -1);
  CHECK(compare_versions("1.0.0", "0.99.99") == 1);
  CHECK_FALSE(compare_versions("0.5", "0.5.0"));
  CHECK_FALSE(compare_versions("a.b.c", "0.5.0"));
  // A pre-release over several lines or without end is not a version.
  CHECK_FALSE(compare_versions("0.5.0-preview\nVisit http://x", "0.5.0"));
  CHECK_FALSE(compare_versions("0.5.0-" + std::string(65, 'a'), "0.5.0"));
  CHECK(compare_versions("0.5.0-rc-1.2", "0.5.0"));
  CHECK_FALSE(parse_update_manifest(std::string(kManifest).replace(11, 5, "0.5.0-a b")));
}
