// The interface font table on Windows (ui_fonts.h) and the interface size (ui_scale.h).
#include "app/play/ui/ui_fonts.h"

#include <algorithm>
#include <cstddef>
#include <string_view>

#include <catch2/catch_test_macros.hpp>

#include "app/play/ui/ui_scale.h"

namespace kirari::app::play {
namespace {

std::size_t group_of(std::wstring_view file) {
  const auto at = std::ranges::find_if(kWindowsFonts, [&](const WindowsFontGroup& group) {
    return std::ranges::any_of(group.files,
                               [&](const wchar_t* name) { return name != nullptr && file == name; });
  });
  return static_cast<std::size_t>(at - kWindowsFonts.begin());
}

}  // namespace

TEST_CASE("Windows fonts: Korean and Chinese have their fallback font (A24-23)", "[app][ui]") {
  // The desktop font first, and the only one without which the search gives up.
  CHECK(group_of(L"segoeui.ttf") == 0);
  CHECK(kWindowsFonts[0].required);
  for (std::size_t i = 1; i < kWindowsFonts.size(); ++i) CHECK_FALSE(kWindowsFonts[i].required);
  // The fonts Windows 10 and 11 always install for each script.
  const std::size_t japanese = group_of(L"YuGothM.ttc");
  const std::size_t korean = group_of(L"malgun.ttf");
  const std::size_t chinese = group_of(L"msyh.ttc");
  REQUIRE(japanese < kWindowsFonts.size());
  REQUIRE(korean < kWindowsFonts.size());
  REQUIRE(chinese < kWindowsFonts.size());
  // Merged in order: a common ideogram keeps its Japanese shape.
  CHECK(japanese < chinese);
  CHECK(korean != japanese);
  CHECK(korean != chinese);
  // Each group has at least one font.
  for (const WindowsFontGroup& group : kWindowsFonts) CHECK(group.files[0] != nullptr);
}

TEST_CASE("ui_scale: a large display left at 100% outside Windows is enlarged, a choice wins", "[app][ui]") {
  // Fedora 42's 2560×1440 screen under GNOME at 100%: 125%, as Windows offers.
  CHECK(ui_scale(0, 1.0F, 1440, false) == 1.25F);
  CHECK(ui_scale(0, 1.0F, 2160, false) == 1.5F);
  CHECK(ui_scale(0, 1.0F, 1080, false) == 1.0F);
  // A desktop scale already chosen, or Windows' and macOS's, stays.
  CHECK(ui_scale(0, 1.5F, 1440, false) == 1.5F);
  CHECK(ui_scale(0, 1.0F, 1440, true) == 1.0F);
  CHECK(ui_scale(0, 0.0F, 0, false) == 1.0F);  // unknown scale
  // The user's choice, bounded to 100–200%.
  CHECK(ui_scale(100, 1.0F, 1440, false) == 1.0F);
  CHECK(ui_scale(175, 1.0F, 1080, true) == 1.75F);
  CHECK(ui_scale(400, 1.0F, 1080, true) == 2.0F);
}

// Under Windows, reading the height queries the display configuration: never during the resizing of a window,
// where every step asks for the scale.
TEST_CASE("interface size: the screen height is only read where the scale depends on it", "[app]") {
  CHECK(scale_reads_height(0, 1.0F, false));
  CHECK(scale_reads_height(0, 0.0F, false));
  for (const float system : {0.0F, 1.0F, 1.25F, 2.0F}) {
    for (const int percent : {0, 100, 150}) {
      CAPTURE(system, percent);
      CHECK_FALSE(scale_reads_height(percent, system, true));  // Windows, macOS
      for (const bool trusted : {false, true}) {
        if (scale_reads_height(percent, system, trusted)) continue;
        CHECK(ui_scale(percent, system, 2160, trusted) == ui_scale(percent, system, 0, trusted));
      }
    }
  }
}

}  // namespace kirari::app::play
