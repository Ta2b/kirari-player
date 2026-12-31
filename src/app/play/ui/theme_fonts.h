// The fonts and the icons of the themes (theme.h), embedded in the player byte for byte:
// third_party/theme-fonts and third_party/theme-icons, with their licences. Inter, Classic's, is in
// ui_fonts.h.
#pragma once

#include <string_view>

namespace kirari::app::play {

// Variable fonts cut to Latin, Greek and Cyrillic, their weights as named instances.
extern const std::string_view kFontInterTitles;  // the titles of the themes in Inter
extern const std::string_view kFontInterBold;    // the labels of the on-screen statistics (osd_text.cpp)
extern const std::string_view kFontRoboto;       // Material
extern const std::string_view kFontGeist;        // Minimal
extern const std::string_view kFontFigtree;      // Salon
extern const std::string_view kFontNotoSans;     // Breeze

extern const std::string_view kIconsFluent;
extern const std::string_view kIconsMaterial;
extern const std::string_view kIconsMinimal;
extern const std::string_view kIconsAdwaita;
extern const std::string_view kIconsSalon;
extern const std::string_view kIconsGlass;
extern const std::string_view kIconsBreeze;

}  // namespace kirari::app::play
