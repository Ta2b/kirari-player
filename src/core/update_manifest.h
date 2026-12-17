// The manifest of a player update (docs/ARCHITECTURE.md): a small TOML file published with the release,
// signed in Ed25519 (manifest.toml.sig, in hexadecimal); the player believes nothing that is not signed.
//
//   version = "0.5.0"
//   expires = "2027-02-27"     # beyond it, the manifest is refused: an old one cannot be replayed
//   notes_url = "https://github.com/…/releases/tag/v0.5.0"
//   revoked_keys = ["…"]      # public keys (64 hexadecimal digits) the player no longer trusts
//
// The player only reads these fields. For verify-download.sh, the manifest also carries the channel, the date
// and one section per archive ([linux-x64]… with url, sha256, size): it ignores them, so that a damaged
// section for one platform deprives no one of their notification.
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

struct UpdateManifest {
  std::string version;              // "0.5.0" or "0.5.0-rc.1"
  std::chrono::sys_days expires{};  // UTC day after which the manifest is no longer valid
  std::string notes_url;
  std::vector<std::string> revoked_keys;  // revoked public keys, in lowercase hexadecimal
};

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
