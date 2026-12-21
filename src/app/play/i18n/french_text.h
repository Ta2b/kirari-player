// French typography of the interface texts.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

#include "app/play/i18n/i18n.h"

namespace kirari::app::play {

// The non-breaking space of French typography: « » and : ; ? ! % never go alone at the start of a line (ImGui
// only breaks lines at ordinary spaces).
inline std::string french_spaces(std::string_view text) {
  constexpr std::string_view kNbsp = "\xC2\xA0";
  std::string out;
  out.reserve(text.size() + 16);
  for (std::size_t i = 0; i < text.size(); ++i) {
    const char c = text[i];
    const bool before = c == ' ' && i + 1 < text.size() &&
                        (text[i + 1] == ':' || text[i + 1] == ';' || text[i + 1] == '?' ||
                         text[i + 1] == '!' || text[i + 1] == '%');
    const bool after_open = c == ' ' && i >= 2 && text.substr(i - 2, 2) == "\xC2\xAB";  // « then space
    const bool before_close = c == ' ' && text.substr(i + 1, 2) == "\xC2\xBB";          // space then »
    if (before || after_open || before_close) {
      out += kNbsp;
    } else {
      out += c;
    }
  }
  return out;
}

// French spaces only in the French interface: an English tooltip or message keeps a file or chapter name
// ("Show : final") as it is written.
inline std::string localized_spaces(std::string_view text) {
  return i18n::language() == i18n::Language::French ? french_spaces(text) : std::string(text);
}

}  // namespace kirari::app::play
