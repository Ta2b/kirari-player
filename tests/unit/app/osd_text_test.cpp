// The OSD's ASS script (osd_script): the lines, even empty ones, separated by \N, and what ASS would
// interpret (tags, escapes, line ends) neutralised in the dialogue text.
#include "app/play/session/osd_text.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

namespace {

std::string dialogue_text(const std::string& script) {
  constexpr std::string_view kDialogue = "\nDialogue: ";
  std::size_t at = script.find(kDialogue);
  REQUIRE(at != std::string::npos);
  at += kDialogue.size();
  for (int comma = 0; comma < 9; ++comma) at = script.find(',', at) + 1;
  return script.substr(at, script.size() - at - 1);
}

}  // namespace

TEST_CASE("OSD: ASS script", "[app][osd]") {
  using kirari::app::play::osd_script;
  constexpr kirari::app::play::OutputSize kSize{.width = 1920, .height = 1080};

  SECTION("a break between each line, even empty") {
    CHECK(dialogue_text(osd_script(std::vector<std::string>{"a", "b"}, kSize)) == "a\\Nb");
    // Found by tests/fuzz: the leading empty line disappeared.
    CHECK(dialogue_text(osd_script(std::vector<std::string>{"", "title"}, kSize)) == "\\Ntitle");
    CHECK(dialogue_text(osd_script(std::vector<std::string>{"a", "", ""}, kSize)) == "a\\N\\N");
    CHECK(dialogue_text(osd_script(std::vector<std::string>{}, kSize)).empty());
  }
  SECTION("tags, escapes and line endings neutralized") {
    CHECK(dialogue_text(osd_script(std::vector<std::string>{"{\\b1}x\\N\r\ny"}, kSize)) == "(∖b1)x∖Ny");
  }
  SECTION("a Windows path keeps its form, without a line break on \"\\new\" (B24-12)") {
    CHECK(dialogue_text(osd_script(std::vector<std::string>{"C:\\Videos\\new\\a.mkv"}, kSize)) ==
          "C:∖Videos∖new∖a.mkv");
  }
  SECTION("long lines wrap at the window's width (WrapStyle 0)") {
    CHECK(osd_script(std::vector<std::string>{"a"}, kSize).contains("WrapStyle: 0"));
  }
}

TEST_CASE("C24-08: a text that changes on every frame is only re-rendered every 250 ms", "[app][osd]") {
  CHECK(kirari::app::play::osd_refresh_due(false, true, false, 0));            // first text: at once
  CHECK(kirari::app::play::osd_refresh_due(true, false, false, 0));            // it disappears: at once
  CHECK(kirari::app::play::osd_refresh_due(true, true, true, 0));              // another size: at once
  CHECK_FALSE(kirari::app::play::osd_refresh_due(true, true, false, 16'000));  // statistics at every frame
  CHECK(kirari::app::play::osd_refresh_due(true, true, false,
                                           kirari::app::play::kOsdRefreshUs));  // the next render
}
