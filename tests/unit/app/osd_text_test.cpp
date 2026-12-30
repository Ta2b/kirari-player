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

#include "french_ui.h"

namespace {

std::string dialogue_text(const std::string& script) {
  constexpr std::string_view kDialogue = "\nDialogue: ";
  std::size_t at = script.find(kDialogue);
  REQUIRE(at != std::string::npos);
  at += kDialogue.size();
  for (int comma = 0; comma < 9; ++comma) at = script.find(',', at) + 1;
  return script.substr(at, script.size() - at - 1);
}

// Details without a label: what the script does with the text alone.
std::vector<kirari::app::play::OsdLine> values(const std::vector<std::string>& texts) {
  std::vector<kirari::app::play::OsdLine> lines;
  for (const std::string& text : texts) lines.push_back({.fields = {{{}, text}}, .detail = true});
  return lines;
}

// The text of these lines in the script, without their indent.
std::string value_text(const std::vector<std::string>& texts) {
  std::string text =
      dialogue_text(kirari::app::play::osd_script(values(texts), {.width = 1920, .height = 1080}));
  constexpr std::string_view kNoBreakSpace = "\u00A0";
  for (std::size_t at = 0; (at = text.find(kNoBreakSpace, at)) != std::string::npos;)
    text.erase(at, kNoBreakSpace.size());
  return text;
}

}  // namespace

TEST_CASE("OSD: ASS script", "[app][osd]") {
  using namespace kirari::app::play;
  constexpr OutputSize kSize{.width = 1920, .height = 1080};

  SECTION("a break between each line, even empty") {
    CHECK(value_text({"a", "b"}) == "a\\Nb");
    // Found by tests/fuzz: the leading empty line disappeared.
    CHECK(value_text({"", "title"}) == "\\Ntitle");
    CHECK(value_text({"a", "", ""}) == "a\\N\\N");
    CHECK(value_text({}).empty());
  }
  SECTION("tags, escapes and line endings neutralized") {
    CHECK(value_text({"{\\b1}x\\N\r\ny"}) == "(∖b1)x∖Ny");
  }
  SECTION("a Windows path keeps its form, without a line break on \"\\new\" (B24-12)") {
    CHECK(value_text({"C:\\Videos\\new\\a.mkv"}) == "C:∖Videos∖new∖a.mkv");
  }
  SECTION("long lines wrap at the window's width (WrapStyle 0)") {
    CHECK(osd_script(values(std::vector<std::string>{"a"}), kSize).contains("WrapStyle: 0"));
  }
  SECTION("labels in bold, details indented, a gap before each section after the first") {
    const std::vector<OsdLine> lines{
        {.fields = {{"Video", "hevc"}, {"Decoder", "nvdec"}}},
        {.fields = {{"Size", "1080p"}}, .detail = true},
        {.fields = {{"Audio", "flac"}}},
    };
    CHECK(dialogue_text(osd_script(lines, kSize)) ==
          "{\\b1}Video:{\\b0} hevc\u00A0\u00A0 {\\b1}Decoder:{\\b0} nvdec\\N"
          "\u00A0\u00A0\u00A0\u00A0{\\b1}Size:{\\b0} 1080p\\N\\N{\\b1}Audio:{\\b0} flac");
    CHECK(plain_text(lines[0]) == "Video: hevc · Decoder: nvdec");
    const FrenchUi french;
    CHECK(plain_text(lines[1]) == "Size\u00A0: 1080p");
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
    const auto frame = (*osd)->render(values(lines), kSize);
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
  const std::vector<OsdLine> lines{
      {.fields = {{"Video", "h264"}, {"Decoder", "nvdec"}}},
      {.fields = {{"Resolution", "1920x1080"}}, .detail = true},
      {.fields = {{"Upscaling", "SPAN"}}},
  };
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

// Every section at its longest, on an RTX card in Fast mode after three errors: nothing goes under the
// window.
TEST_CASE("OSD: all the statistics fit in the window's height", "[app][osd]") {
  using namespace kirari::app::play;
  constexpr OutputSize kSize{.width = 1280, .height = 720};
  const auto osd = OsdText::create();
  REQUIRE(osd);
  const OsdLine head{.fields = {{"Section", std::string(70, 'x')}}};
  const OsdLine detail{.fields = {{"Label", std::string(30, 'x')}, {"Label", std::string(30, 'x')}},
                       .detail = true};
  std::vector<OsdLine> lines;
  // File, video, audio, subtitles, upscaling, interpolation, display, card, errors.
  for (const int details : {1, 1, 0, 0, 1, 2, 3, 3, 3}) {
    lines.push_back(head);
    lines.insert(lines.end(), static_cast<std::size_t>(details), detail);
  }
  const auto drawn = (*osd)->render(lines, kSize);
  REQUIRE(drawn);
  REQUIRE(*drawn != nullptr);
  int bottom = 0;
  for (const auto& rect : (*drawn)->rects) bottom = std::max(bottom, rect.dst_y + rect.src.height);
  CHECK(bottom < kSize.height * 9 / 10);  // the window's title goes above
}
