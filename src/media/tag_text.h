// The text of a container tag (track title, chapter title) made safe to display.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace kirari::media {

// UTF-8 bytes kept at most.
inline constexpr std::size_t kMaxTagBytes = 256;

// Invalid UTF-8 sequences become U+FFFD, control characters (C0, C1: line breaks, tab) and the line and
// paragraph separators (U+2028, U+2029) spaces, bidirectional marks (U+200E, U+200F, U+061C, U+202A to
// U+202E, U+2066 to U+2069), zero-width characters (U+200B to U+200D) and U+FEFF are removed: a U+202E would
// reverse the label that follows. Cut at kMaxTagBytes bytes, never in the middle of a character.
std::string clean_tag_text(std::string_view raw);

}  // namespace kirari::media
