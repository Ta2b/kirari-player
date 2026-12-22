// Texts cut with "…" (ellipsis.h).
#include "app/play/ui/ellipsis.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <vector>

#include <imgui.h>

#include "core/text.h"

namespace kirari::app::play {
namespace {

// The byte lengths of text that end on a whole character, shortest first, the full length left out. Searched
// by halves: a long fansub file name measured once per removed character cost O(n²) per composed frame.
std::vector<std::size_t> whole_cuts(std::string_view text) {
  std::vector<std::size_t> cuts{0};
  for (std::size_t i = 1; i < text.size(); ++i)
    if ((static_cast<unsigned char>(text[i]) & 0xC0U) != 0x80U) cuts.push_back(i);
  return cuts;
}

// The longest start of text that fits with "…" and end after it; nothing fits: npos.
std::size_t longest_start(std::string_view text, std::string_view end, float max_width, TextWidth width) {
  const std::vector<std::size_t> cuts = whole_cuts(text);
  // The first cut that no longer fits; the widths grow with the length.
  const auto past = std::ranges::partition_point(cuts, [&](std::size_t length) {
    return width(std::string(text.substr(0, length)) + "…" + std::string(end)) <= max_width;
  });
  return past == cuts.begin() ? std::string_view::npos : *std::prev(past);
}

}  // namespace

float shown_width(std::string_view text) {
  return ImGui::CalcTextSize(text.data(), text.data() + text.size()).x;
}

std::string ellipsize(std::string text, float max_width, TextWidth width) {
  if (width(text) <= max_width) return text;
  const std::size_t length = longest_start(text, {}, max_width, width);
  if (length == std::string_view::npos) return {};
  text.resize(length);
  return text + "…";
}

std::string ellipsize_title(std::string text, float max_width, TextWidth width) {
  if (width(text) <= max_width) return text;
  // The end that holds in a third of the place.
  const std::vector<std::size_t> cuts = whole_cuts(text);
  const std::string_view whole = text;
  const auto from = std::ranges::partition_point(
      cuts, [&](std::size_t start) { return width(whole.substr(start)) > max_width / 3.0F; });
  const std::string_view end = from == cuts.end() ? std::string_view() : core::trim(whole.substr(*from), " ");
  const std::size_t length = longest_start(whole, end, max_width, width);
  if (end.empty() || length == std::string_view::npos || length == 0)
    return ellipsize(std::move(text), max_width, width);
  return std::string(core::trim(whole.substr(0, length), " ")) + "…" + std::string(end);
}

}  // namespace kirari::app::play
