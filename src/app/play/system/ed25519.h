// Verification of an Ed25519 signature (RFC 8032), for the update manifest (docs/verifying-releases.md). Only
// verification exists here: the private key never lives in the player. The arithmetic is TweetNaCl's (public
// domain), rewritten; the curve's constants are recomputed at startup rather than copied, and SHA-512 comes
// from libavutil.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kirari::app::play {

// true if signature (64 bytes) is that of message under the public key (32 bytes).
bool ed25519_verify(std::span<const std::uint8_t, 32> public_key, std::span<const std::uint8_t> message,
                    std::span<const std::uint8_t, 64> signature);

// "7d78…" → bytes; nothing if the length or a digit is wrong.
std::optional<std::vector<std::uint8_t>> from_hex(std::string_view hex);

// The same, from hexadecimal text; false if the sizes are not 32 and 64 bytes.
bool ed25519_verify_hex(std::string_view public_key_hex, std::string_view message,
                        std::string_view signature_hex);

}  // namespace kirari::app::play
