// Copy of a text into a fixed-size field of the interface (export path).
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <string_view>

namespace kirari::app::play {

// The longest prefix of text that fits in max_bytes bytes without cutting a UTF-8 character.
inline std::size_t utf8_prefix(std::string_view text, std::size_t max_bytes) {
  if (text.size() <= max_bytes) return text.size();
  std::size_t n = max_bytes;
  while (n > 0 && (static_cast<unsigned char>(text[n]) & 0xC0U) == 0x80U) --n;  // continuation byte
  return n;
}

// text into to, '\0'-terminated, truncated at a whole character.
template <std::size_t N>
void copy_text(std::array<char, N>& to, std::string_view text) {
  const std::size_t n = utf8_prefix(text, N - 1);
  std::copy_n(text.data(), n, to.data());
  to[n] = '\0';
}

}  // namespace kirari::app::play
