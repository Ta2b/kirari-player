// A whole binary file in a single read: a model's ONNX, a weight package. Each caller keeps its own refusal
// (code and text); only the read is shared.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <ios>
#include <system_error>
#include <vector>

namespace kirari::core {

// Why the read failed. size: the size found, for BadSize.
struct BinaryReadError {
  enum class Kind { NotRegular, BadSize, Truncated };
  Kind kind = Kind::NotRegular;
  std::uintmax_t size = 0;
};

// A regular file of 1 byte to max_bytes, read whole. The size comes from the file system, never from tellg():
// on a directory, tellg() returns a position unrelated to any content (LLONG_MAX on ext4), and a special or
// huge file is not read.
inline std::expected<std::vector<std::byte>, BinaryReadError> read_binary_file(
    const std::filesystem::path& path, std::uintmax_t max_bytes) {
  using Kind = BinaryReadError::Kind;
  std::error_code error;
  const bool regular = std::filesystem::is_regular_file(path, error);
  const std::uintmax_t size = regular ? std::filesystem::file_size(path, error) : 0;
  if (!regular || error) return std::unexpected(BinaryReadError{.kind = Kind::NotRegular});
  if (size == 0 || size > max_bytes)
    return std::unexpected(BinaryReadError{.kind = Kind::BadSize, .size = size});
  std::vector<std::byte> bytes(static_cast<std::size_t>(size));
  std::ifstream stream(path, std::ios::binary);
  stream.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
  if (!stream || stream.gcount() != static_cast<std::streamsize>(size))
    return std::unexpected(BinaryReadError{.kind = Kind::Truncated, .size = size});
  return bytes;
}

}  // namespace kirari::core
