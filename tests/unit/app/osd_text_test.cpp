// The OSD's ASS script (osd_script): the lines, even empty ones, separated by \N, and what ASS would
// interpret (tags, escapes, line ends) neutralised in the dialogue text.
#include "app/play/session/osd_text.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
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

// Their pace is the session's (session_test.cpp): what comes here is what is shown.
TEST_CASE("OSD: the lines given are the lines drawn", "[app][osd]") {
  using namespace kirari::app::play;
  constexpr OutputSize kSize{.width = 1280, .height = 720};
  const auto osd = OsdText::create();
  REQUIRE(osd);
  const auto width = [&](std::string line) {
    const std::vector<std::string> lines{std::move(line)};
    const auto frame = (*osd)->render(lines, kSize);
    REQUIRE(frame);
    REQUIRE(*frame != nullptr);
    int right = 0;
    for (const auto& rect : (*frame)->rects) right = std::max(right, rect.dst_x + rect.src.width);
    return right;
  };
  const int brief = width("24 FPS");
  CHECK(width("24 FPS, dropped 0, missed 0, late 0.0 ms") > brief + 100);
  CHECK(width("24 FPS") == brief);
}

// One box per line overlapped its neighbours by its margins: over the picture, a darker bar between two
// lines.
TEST_CASE("OSD: the boxes behind the lines do not overlap", "[app][osd]") {
  using namespace kirari::app::play;
  constexpr OutputSize kSize{.width = 1280, .height = 720};
  const auto osd = OsdText::create();
  REQUIRE(osd);
  const std::vector<std::string> lines{"Video: H.264 1920x1080", "24 FPS, dropped 0", "SPAN 1080p"};
  const auto drawn = (*osd)->render(lines, kSize);
  REQUIRE(drawn);
  REQUIRE(*drawn != nullptr);
  std::vector<kirari::subs::SubtitleRect> boxes;
  for (const auto& rect : (*drawn)->rects)
    if (rect.color.a > 0 && rect.color.a < 255) boxes.push_back(rect);
  CHECK_FALSE(boxes.empty());
  const auto overlap = [](const kirari::subs::SubtitleRect& a, const kirari::subs::SubtitleRect& b) {
    return a.dst_x < b.dst_x + b.src.width && b.dst_x < a.dst_x + a.src.width &&
           a.dst_y < b.dst_y + b.src.height && b.dst_y < a.dst_y + a.src.height;
  };
  for (std::size_t i = 0; i < boxes.size(); ++i)
    for (std::size_t k = i + 1; k < boxes.size(); ++k) CHECK_FALSE(overlap(boxes[i], boxes[k]));
}
