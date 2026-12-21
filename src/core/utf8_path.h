// Paths in UTF-8, whatever the system: the project's only pair of conversions.
//
// On Windows, path::string() goes through the ANSI code page and throws an exception on a character it cannot
// write, and path(std::string) reads its bytes in that same code page. A path written into a message, a log,
// a command line, a file or an FFmpeg call goes through to_utf8; a path read from those places, through
// path_from_utf8. tools/ci/check-path-string.sh keeps path::string() calls from multiplying.
#pragma once

#include <cstddef>
#include <exception>
#include <filesystem>
#include <string>
#include <string_view>

#include "core/utf8.h"

namespace kirari::core {

// An NTFS name that carries half of a surrogate pair has no UTF-8: u8string() throws. A message must never
// throw, so the character becomes U+FFFD.
inline std::string to_utf8(const std::filesystem::path& path) {
#ifdef _WIN32
  try {
    const std::u8string text = path.u8string();
    return {text.begin(), text.end()};
  } catch (const std::exception&) {
    const std::wstring& wide = path.native();
    std::string out;
    out.reserve(wide.size());
    const auto put = [&](char32_t c) {
      if (c < 0x80) {
        out += static_cast<char>(c);
      } else if (c < 0x800) {
        out += static_cast<char>(0xC0 | (c >> 6));
        out += static_cast<char>(0x80 | (c & 0x3F));
      } else if (c < 0x10000) {
        out += static_cast<char>(0xE0 | (c >> 12));
        out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (c & 0x3F));
      } else {
        out += static_cast<char>(0xF0 | (c >> 18));
        out += static_cast<char>(0x80 | ((c >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (c & 0x3F));
      }
    };
    for (std::size_t i = 0; i < wide.size(); ++i) {
      const auto c = static_cast<char32_t>(wide[i]);
      const bool high = c >= 0xD800 && c <= 0xDBFF;
      const bool low = c >= 0xDC00 && c <= 0xDFFF;
      if (high && i + 1 < wide.size() && wide[i + 1] >= 0xDC00 && wide[i + 1] <= 0xDFFF) {
        put(0x10000 + ((c - 0xD800) << 10) + (static_cast<char32_t>(wide[i + 1]) - 0xDC00));
        ++i;
      } else {
        put(high || low ? char32_t{0xFFFD} : c);
      }
    }
    return out;
  }
#else
  const std::u8string text = path.u8string();
  return {text.begin(), text.end()};
#endif
}

// Never throws either: an invalid byte (a damaged resume.tsv) becomes U+FFFD, where MSVC's conversion would
// throw std::system_error. Under Linux the bytes stay as they are, since a file name may hold any.
inline std::filesystem::path path_from_utf8(std::string_view text) {
#ifdef _WIN32
  if (!is_utf8(text)) {
    std::u8string valid;
    valid.reserve(text.size());
    for (std::size_t i = 0; i < text.size();) {
      const std::size_t length = utf8_sequence_length(text, i);
      if (length == 0) {
        valid += u8"\uFFFD";
        ++i;
      } else {
        valid.append(text.begin() + static_cast<std::ptrdiff_t>(i),
                     text.begin() + static_cast<std::ptrdiff_t>(i + length));
        i += length;
      }
    }
    return {valid};
  }
#endif
  return {std::u8string(text.begin(), text.end())};
}

}  // namespace kirari::core
