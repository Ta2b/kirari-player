// Reading a whole text file (text_file.h): only a regular file is read.
#include "core/text_file.h"

#include <array>
#include <cstddef>
#include <format>
#include <fstream>
#include <system_error>

#include "core/utf8_path.h"

namespace kirari::core {

std::expected<std::string, Refusal> read_text_file(const std::filesystem::path& path,
                                                   std::uintmax_t max_bytes) {
  // A directory opens on Linux and reads as empty: only a regular file is read.
  if (std::error_code error; !std::filesystem::is_regular_file(path, error)) {
    return refuse(RefusalCode::FileUnreadable, to_utf8(path));
  }
  std::ifstream in(path, std::ios::binary);
  if (!in) return refuse(RefusalCode::FileUnreadable, to_utf8(path));
  // Read up to one byte past the bound: a file that grows between a size check and the read is caught too.
  std::string text;
  std::array<char, std::size_t{64} * 1024> block{};
  while (in) {
    in.read(block.data(), block.size());
    text.append(block.data(), static_cast<std::size_t>(in.gcount()));
    if (text.size() > max_bytes)
      return refuse(RefusalCode::FileUnreadable,
                    std::format("{}: more than {} bytes", to_utf8(path), max_bytes));
  }
  if (in.bad()) return refuse(RefusalCode::FileUnreadable, to_utf8(path));
  return text;
}

std::expected<std::optional<std::string>, Refusal> read_text_file_if_present(
    const std::filesystem::path& path, std::uintmax_t max_bytes) {
  std::error_code error;
  const std::filesystem::file_status status = std::filesystem::status(path, error);
  if (status.type() == std::filesystem::file_type::not_found) return std::optional<std::string>{};
  if (error)
    return refuse(RefusalCode::FileUnreadable, std::format("{}: {}", to_utf8(path), error.message()));
  auto text = read_text_file(path, max_bytes);
  if (!text) return std::unexpected(text.error());
  return std::optional<std::string>{std::move(*text)};
}

}  // namespace kirari::core
