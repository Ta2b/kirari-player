// The font field of the menu (subtitles, interface): the families of the system in a list, with a search box,
// the player's own first.
#pragma once

#include <array>
#include <string>
#include <string_view>

#include "app/play/system/font_families.h"

namespace kirari::app::play {

// The installed families and the search typed in the open list; one for the whole menu, a single list being
// open at a time.
struct FontPicker {
  FontFamilies families;
  std::array<char, 128> search{};
  float widest = 0.0F;  // of the names in the open list, measured when it opens and when they arrive
  std::size_t measured = 0;
};

// The families that contain what is typed, without regard to ASCII case.
bool family_matches(std::string_view family, std::string_view typed);

// family: the setting, empty for own, the player's font. A family the system no longer has stays chosen and
// says so. True when the choice changes. Followed by panel::tip.
bool font_field(const char* label, std::string& family, std::string_view own, FontPicker& picker);

}  // namespace kirari::app::play
