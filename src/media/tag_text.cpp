// A tag's text made safe to display (tag_text.h): UTF-8 validated (RFC 3629), control characters (C0, C1) and
// line or paragraph separators changed to spaces, bidirectional marks and invisible characters removed.
#include "media/tag_text.h"

#include <algorithm>
#include <cstdint>

#include "core/utf8.h"

namespace kirari::media {
namespace {

char32_t decode(std::string_view sequence) {
  const auto b0 = static_cast<unsigned char>(sequence[0]);
  switch (sequence.size()) {
    case 1:
      return b0;
    case 2:
      return (char32_t{b0 & 0x1FU} << 6) | (static_cast<unsigned char>(sequence[1]) & 0x3FU);
    case 3:
      return (char32_t{b0 & 0x0FU} << 12) | (char32_t{static_cast<unsigned char>(sequence[1]) & 0x3FU} << 6) |
             (static_cast<unsigned char>(sequence[2]) & 0x3FU);
    default:
      return (char32_t{b0 & 0x07U} << 18) |
             (char32_t{static_cast<unsigned char>(sequence[1]) & 0x3FU} << 12) |
             (char32_t{static_cast<unsigned char>(sequence[2]) & 0x3FU} << 6) |
             (static_cast<unsigned char>(sequence[3]) & 0x3FU);
  }
}

// Bidirectional marks, zero-width characters and the byte order mark: invisible, or a replacement box in
// ImGui's fonts.
bool is_invisible(char32_t c) {
  return c == 0x200E || c == 0x200F || c == 0x061C || (c >= 0x202A && c <= 0x202E) ||
         (c >= 0x2066 && c <= 0x2069) || (c >= 0x200B && c <= 0x200D) || c == 0xFEFF;
}

// What would break the line or draw a box: changed to a space.
bool is_control(char32_t c) {
  return c < 0x20 || (c >= 0x7F && c <= 0x9F) || c == 0x2028 || c == 0x2029;
}

}  // namespace

std::string clean_tag_text(std::string_view raw) {
  std::string out;
  out.reserve(std::min(raw.size(), kMaxTagBytes) + 3);
  for (std::size_t i = 0; i < raw.size();) {
    const std::size_t length = core::utf8_sequence_length(raw, i);
    std::string_view piece = length == 0 ? std::string_view("\xEF\xBF\xBD") : raw.substr(i, length);
    i += length == 0 ? 1 : length;
    const char32_t code = length == 0 ? 0xFFFD : decode(piece);
    if (is_invisible(code)) continue;
    if (is_control(code)) piece = " ";
    if (out.size() + piece.size() > kMaxTagBytes) break;
    out.append(piece);
  }
  return out;
}

}  // namespace kirari::media
