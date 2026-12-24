// The accented letters of the titles that are compared: AniList's (series_match.cpp), a file's chapters
// (chapters.cpp).
#pragma once

#include <optional>
#include <string_view>

namespace kirari::app::play {

// A letter from U+00C0 to U+00FF in lower case without its accent, a space for the signs among them; empty
// for the accent of a decomposed letter (macOS); nothing for the other characters.
constexpr std::optional<std::string_view> latin_letter(char32_t c) {
  constexpr std::string_view kLetters = "aaaaaaaceeeeiiiidnooooo ouuuuytsaaaaaaaceeeeiiiidnooooo ouuuuyty";
  if (c >= 0x300 && c <= 0x36F) return std::string_view();
  if (c >= 0xC0 && c <= 0xFF) return kLetters.substr(c - 0xC0, 1);
  return std::nullopt;
}

}  // namespace kirari::app::play
