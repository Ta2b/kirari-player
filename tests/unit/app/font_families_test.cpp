// The installed fonts (font_families.h) and the search of the menu's font field (font_field.h). A machine
// without any font only answers an empty list.
#include "app/play/system/font_families.h"

#include <algorithm>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/eventually.h"
#include "app/play/ui/menu/font_field.h"
#include "core/text.h"

namespace kirari::app::play {
namespace {

TEST_CASE("Installed fonts: sorted, each family once, and each one has its file", "[app][fonts]") {
  const std::vector<std::string> families = installed_families();
  const auto low = [](const std::string& name) { return core::ascii_lower(name); };
  CHECK(std::ranges::is_sorted(families, {}, low));
  CHECK(std::ranges::adjacent_find(families, {}, low) == families.end());
  for (const std::string& family : families) {
    INFO(family);
    const auto file = family_file(family);
    REQUIRE(file);
    CHECK_FALSE(file->bytes.empty());
    CHECK(file->owner != nullptr);
  }
}

TEST_CASE("Installed fonts: a missing family gives nothing, not its closest one", "[app][fonts]") {
  CHECK_FALSE(family_file("No Such Family 7F3A"));
  CHECK_FALSE(family_file(""));
}

TEST_CASE("Installed fonts: the menu's list is read once, without waiting for it", "[app][fonts]") {
  FontFamilies families;
  CHECK_FALSE(families.pending());
  REQUIRE(kirari::test::eventually([&] { return families.request() != nullptr; }));
  CHECK_FALSE(families.pending());
  const std::vector<std::string>* const first = families.request();
  CHECK(families.request() == first);
  CHECK(*first == installed_families());
}

TEST_CASE("Font field: the search takes any part of the name, whatever its case", "[app][fonts]") {
  CHECK(family_matches("Noto Sans CJK JP", "sans cjk"));
  CHECK(family_matches("Noto Sans CJK JP", ""));
  CHECK(family_matches("Noto Sans CJK JP", " noto "));
  CHECK_FALSE(family_matches("Noto Sans CJK JP", "serif"));
}

}  // namespace
}  // namespace kirari::app::play
