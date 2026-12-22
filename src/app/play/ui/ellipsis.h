// A text cut with "…" to fit in a width of the interface.
#pragma once

#include <string>
#include <string_view>

namespace kirari::app::play {

// The width of a text; ImGui's current font by default.
using TextWidth = float (*)(std::string_view text);
float shown_width(std::string_view text);

// text cut at its end (whole UTF-8 characters); empty if not even "…" fits.
std::string ellipsize(std::string text, float max_width, TextWidth width = shown_width);
// A video's title cut in its middle: its end holds the episode number, which tells two lines of a list apart.
std::string ellipsize_title(std::string text, float max_width, TextWidth width = shown_width);

}  // namespace kirari::app::play
