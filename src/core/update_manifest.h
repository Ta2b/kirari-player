// The manifest of a player update (docs/verifying-releases.md): a small TOML file published with the release,
// signed in Ed25519 (manifest.toml.sig, in hexadecimal); the player believes nothing that is not signed.
//
//   version = "0.5.0"
//   expires = "2027-02-27"     # beyond it, the manifest is refused: an old one cannot be replayed
//   notes_url = "https://github.com/…/releases/tag/v0.5.0"
//   revoked_keys = ["…"]      # public keys (64 hexadecimal digits) the player no longer trusts
//
//   [linux-appimage]           # one section per published file: what the player installs (update_install.h)
//   url = "https://github.com/…/releases/download/v0.5.0/kirari-linux-x86_64.AppImage"
//   sha256 = "…"               # 64 hexadecimal digits
//   size = 178133496
//
// The manifest also carries the channel and the date, for verify-download.sh: the player ignores them. A
// damaged file section is left out of packages, so that it deprives no other platform of its update.
#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"

namespace kirari::core {

// A file of the release, vouched for by the signature through its hash and its size.
struct UpdatePackage {
  std::string section;  // "linux-x64", "linux-appimage", "windows-x64", "windows-setup"…
  std::string url;      // https
  std::string sha256;   // lowercase hexadecimal
  std::int64_t size = 0;
  friend bool operator==(const UpdatePackage&, const UpdatePackage&) = default;
};

struct UpdateManifest {
  std::string version;              // "0.5.0" or "0.5.0-rc.1"
  std::chrono::sys_days expires{};  // UTC day after which the manifest is no longer valid
  std::string notes_url;
  std::vector<std::string> revoked_keys;  // revoked public keys, in lowercase hexadecimal
  std::vector<UpdatePackage> packages;    // the well-formed file sections, in the manifest's order
};

// The package of this section; nullptr if the manifest has none (or a damaged one).
const UpdatePackage* find_package(const UpdateManifest& manifest, std::string_view section);

// Refusal for malformed TOML, an unreadable version, a revoked key that is not 64 hexadecimal digits, a
// notes_url that is not https, a missing or unreadable expires (YYYY-MM-DD).
std::expected<UpdateManifest, Refusal> parse_update_manifest(std::string_view toml_text);
// The manifest is past its expiry (today in UTC): an old signed manifest, replayed to freeze updates, is no
// longer valid.
inline bool manifest_expired(const UpdateManifest& manifest, std::chrono::sys_days today) {
  return today > manifest.expires;
}

// Versions "major.minor.patch[-prerelease.N]": <0, 0, >0. A pre-release comes before its final version
// (0.5.0-rc.2 < 0.5.0); two pre-releases with the same start compare by their final number. nullopt if one of
// the texts is not a version.
std::optional<int> compare_versions(std::string_view a, std::string_view b);

}  // namespace kirari::core
