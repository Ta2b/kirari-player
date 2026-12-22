// Texts cut with "…" (ellipsis.h), measured here in characters.
#include "app/play/ui/ellipsis.h"

#include <algorithm>

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

float characters(std::string_view text) {
  return static_cast<float>(
      std::ranges::count_if(text, [](char c) { return (static_cast<unsigned char>(c) & 0xC0U) != 0x80U; }));
}

TEST_CASE("A text is cut at its end, between two characters", "[app][controls]") {
  CHECK(ellipsize("Part A", 6.0F, characters) == "Part A");
  CHECK(ellipsize("Opening", 5.0F, characters) == "Open…");
  CHECK(ellipsize("葬送的芙莉莲", 4.0F, characters) == "葬送的…");
  CHECK(ellipsize("Opening", 0.0F, characters).empty());
}

TEST_CASE("A title too long keeps its episode number", "[app][controls]") {
  CHECK(ellipsize_title("Sousou no Frieren - 05", 22.0F, characters) == "Sousou no Frieren - 05");
  const std::string first =
      ellipsize_title("Tensei Shitara Dai Nana Ouji Datta node S2 - 01", 30.0F, characters);
  CHECK(first == "Tensei Shitara Dai…de S2 - 01");
  CHECK(first != ellipsize_title("Tensei Shitara Dai Nana Ouji Datta node S2 - 02", 30.0F, characters));
  CHECK(ellipsize_title("葬送的芙莉莲葬送的芙莉莲 - 05", 12.0F, characters) == "葬送的芙莉莲葬…- 05");
  for (float width = 0.0F; width < 50.0F; width += 1.0F)
    CHECK(characters(ellipsize_title("Tensei Shitara Dai Nana Ouji Datta node S2 - 01", width, characters)) <=
          width);
}

}  // namespace
}  // namespace kirari::app::play
