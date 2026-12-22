// SHA-256 (FIPS 180-4): the fingerprint of the models and of the derived pieces (names of the derived files,
// manifests, artifact keys), and the check of the update downloads.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

#include "core/types.h"

namespace kirari::core {

class Sha256 {
 public:
  void update(std::span<const std::byte> bytes);
  void update(std::string_view bytes);
  // 64 lowercase hexadecimal digits; the current state stays usable.
  std::string hex() const;

 private:
  void integer(std::uint64_t value);  // 8 big-endian bytes: the length that ends the message
  void blocks(const std::uint8_t* data, std::size_t count);  // count blocks of 64 bytes

  std::array<std::uint32_t, 8> state_ = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                         0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  std::array<std::uint8_t, 64> buffer_{};
  std::size_t used_ = 0;
  std::uint64_t bytes_ = 0;
};

std::string sha256_hex(std::string_view bytes);

// Hash of a whole file, read by blocks. CacheIo refusal if it is unreadable.
std::expected<std::string, Refusal> sha256_file(const std::filesystem::path& file);
// Like sha256_file, kept for the process as long as the file keeps its size and modification time: each chain
// opening rehashed its models (tens of MB, hundreds of ms). To recognize a model, not to check a download.
std::expected<std::string, Refusal> sha256_file_known(const std::filesystem::path& file);

}  // namespace kirari::core
