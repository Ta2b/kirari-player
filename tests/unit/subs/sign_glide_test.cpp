// The signs written source by source, taken with the interpolated picture (subs/sign_glide.h).
#include "subs/sign_glide.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <ass/ass.h>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "subs/ass_library.h"
#include "subs/atlas_pool.h"
#include "subs/subtitle_renderer.h"
#include "subs/subtitle_track.h"
#include "support.h"

namespace kirari::subs {
namespace {

std::optional<std::string> between(std::string_view from, std::string_view to, double at) {
  const auto a = sign_shape(from);
  const auto b = sign_shape(to);
  if (!a || !b) return std::nullopt;
  return sign_between(*a, *b, at);
}

// The events alone, on [start, end) in centiseconds.
struct Line {
  int start = 0;
  int end = 0;
  std::string text;
};

std::string script(const std::vector<Line>& lines) {
  std::string out =
      "[Script Info]\nScriptType: v4.00+\nPlayResX: 640\nPlayResY: 360\n\n[V4+ Styles]\n"
      "Format: Name, Fontname, Fontsize, PrimaryColour, Outline, Shadow, Alignment\n"
      "Style: Default,DejaVu Sans,40,&H00FFFFFF,0,0,7\n\n[Events]\n"
      "Format: Layer, Start, End, Style, Text\n";
  for (const Line& line : lines)
    out += std::format("Dialogue: 0,0:00:{:02}.{:02},0:00:{:02}.{:02},Default,{}\n", line.start / 100,
                       line.start % 100, line.end / 100, line.end % 100, line.text);
  return out;
}

struct Bench {
  AssLibrary library = AssLibrary::create().value();
  AtlasPool pool{[](const std::unique_ptr<SubtitleAtlas>&) {}};
  SubtitleRenderer renderer = SubtitleRenderer::create(library, {}).value();
  SubtitleTrack track;
  explicit Bench(const std::vector<Line>& lines)
      : track(SubtitleTrack::from_ass(library, script(lines)).value()) {}

  test::Box covered(std::int64_t pts_us, std::optional<Between> pair, std::int64_t delay_us = 0) {
    auto outcome = renderer.render(
        track,
        {.pts_us = pts_us, .delay_us = delay_us, .between = pair, .target = {.width = 640, .height = 360}},
        pool);
    REQUIRE(outcome);
    REQUIRE(std::holds_alternative<SubtitleFrame>(*outcome));
    return test::draw(std::get<SubtitleFrame>(*outcome)).covered();
  }
};

// A square of 40, its corner at x: exact edges, without a font.
std::string square(int x) {
  return std::format(R"({{\pos({},100)\p1}}m 0 0 l 40 0 40 40 0 40)", x);
}

}  // namespace

TEST_CASE("A sign between two sources takes each number of its placement on the way", "[subs][glide]") {
  CHECK(between(R"({\pos(100,50)}Sign)", R"({\pos(110,50)}Sign)", 0.25) == R"({\pos(102.500,50)}Sign)");
  CHECK(between(R"({\an5\fnArial 2\fscx100\pos(1,2)}A)", R"({\an5\fnArial 2\fscx104\pos(1,2)}A)", 0.5) ==
        R"({\an5\fnArial 2\fscx102.000\pos(1,2)}A)");
  CHECK(between(R"({\pos(0,0)\frz359}A)", R"({\pos(0,0)\frz1}A)", 0.5) == R"({\pos(0,0)\frz360.000}A)");
  CHECK(between(R"({\pos(0,0)\clip(0,0,10,10)}A)", R"({\pos(0,0)\clip(3,0,10,10)}A)", 0.5) ==
        R"({\pos(0,0)\clip(2,0,10,10)}A)");
  CHECK(between(R"({\pos(0,0)\1c&H0000FF&}A)", R"({\pos(0,0)\1c&HFF0000&}A)", 0.0) ==
        R"({\pos(0,0)\1c&HFF&}A)");
  CHECK(between(R"({\pos(0,0)\p1}m 0 0 l 10 0{\p0}12)", R"({\pos(0,0)\p1}m 0 0 l 20 0{\p0}12)", 0.5) ==
        R"({\pos(0,0)\p1}m 0 0 l 15.000 0{\p0}12)");
}

TEST_CASE("A mask redrawn with other points takes the nearest one, the sign still moves", "[subs][glide]") {
  const std::string from = R"({\pos(0,0)\iclip(m 0 0 l 8 8)}A)";
  const std::string to = R"({\pos(10,0)\iclip(m 0 0 l 8 8 9 9)}A)";
  CHECK(between(from, to, 0.4) == R"({\pos(4.000,0)\iclip(m 0 0 l 8 8)}A)");
  CHECK(between(from, to, 0.6) == R"({\pos(6.000,0)\iclip(m 0 0 l 8 8 9 9)}A)");
}

TEST_CASE("What does not follow the picture is left as the script says", "[subs][glide]") {
  CHECK_FALSE(between("Same line", "Same line", 0.5));  // dialogue: no \pos
  CHECK_FALSE(between(R"({\pos(0,0)}One)", R"({\pos(9,0)}Two)", 0.5));
  CHECK_FALSE(between(R"({\pos(0,0)}Room 1)", R"({\pos(9,0)}Room 2)", 0.5));  // a digit of the text
  CHECK_FALSE(between(R"({\pos(0,0)\fnA1}A)", R"({\pos(9,0)\fnA2}A)", 0.5));
  for (const std::string_view own : {R"(\t(\frz9))", R"(\fad(9,9))", R"(\k9)", R"(\fs+4)"})
    CHECK_FALSE(sign_shape(std::format(R"({{\pos(0,0){}}}A)", own)));
  CHECK_FALSE(sign_shape(R"({\move(0,0,9,9)}A)"));
  CHECK_FALSE(sign_shape(R"({\pos(0,0)A)"));
}

// Two sources at 1.000 and 1.040 s; the script changes line halfway, as Aegisub writes it.
TEST_CASE("Between two sources, a tracked sign is where the picture is", "[subs][glide]") {
  Bench bench(
      {{.start = 98, .end = 102, .text = square(100)}, {.start = 102, .end = 106, .text = square(140)}});
  const auto pair = [](double at) { return Between{.from_us = 1'000'000, .to_us = 1'040'000, .at = at}; };
  CHECK(bench.covered(1'010'000, std::nullopt).x0 == 100);  // without interpolation: the script
  CHECK(bench.covered(1'010'000, pair(0.25)).x0 == 110);
  CHECK(bench.covered(1'020'000, pair(0.5)).x0 == 120);  // on the edge of the two lines
  CHECK(bench.covered(1'030'000, pair(0.75)).x0 == 130);
  CHECK(bench.covered(1'030'000, pair(0.75)).x1 == 170);  // one sign, not two
  CHECK(bench.covered(1'030'000, pair(0.0)).x0 == 100);   // the picture still shows the first source
  CHECK(bench.covered(1'530'000, Between{.from_us = 1'500'000, .to_us = 1'540'000, .at = 0.75}, 500'000).x0 ==
        130);
  // The script is given back whole.
  CHECK(bench.covered(1'010'000, std::nullopt).x0 == 100);
  CHECK(bench.covered(1'030'000, std::nullopt).x0 == 140);
}

TEST_CASE("A gap between the two lines of a tracked sign does not make it blink", "[subs][glide]") {
  Bench bench(
      {{.start = 98, .end = 101, .text = square(100)}, {.start = 103, .end = 106, .text = square(140)}});
  CHECK(bench.covered(1'020'000, std::nullopt).empty());
  CHECK(bench.covered(1'020'000, Between{.from_us = 1'000'000, .to_us = 1'040'000, .at = 0.5}).x0 == 120);
}

TEST_CASE("A line that starts or ends between two sources keeps its own time", "[subs][glide]") {
  Bench bench({{.start = 98, .end = 102, .text = square(100)}});
  const Between pair{.from_us = 1'000'000, .to_us = 1'040'000, .at = 0.75};
  CHECK(bench.covered(1'010'000, pair).x0 == 100);
  CHECK(bench.covered(1'030'000, pair).empty());
}

}  // namespace kirari::subs
