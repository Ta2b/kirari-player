// The viewer's subtitle style (subtitle_style.h): what it changes on a text track and on the dialogue of a
// styled one, what it leaves (the signs), and how far a line goes down.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "subs/ass_library.h"
#include "subs/atlas_pool.h"
#include "subs/subtitle_renderer.h"
#include "subs/subtitle_style.h"
#include "subs/subtitle_track.h"
#include "support.h"

namespace kirari::subs::test {
namespace {

constexpr Rgba8 kWhite{255, 255, 255, 255};
constexpr Rgba8 kBlack{0, 0, 0, 255};

// Two families the system has: libass draws a missing one with its default font, and both would look the
// same.
#if defined(_WIN32) || defined(__APPLE__)
constexpr const char* kSansFamily = "Arial";
constexpr const char* kMonoFamily = "Courier New";
#else
constexpr const char* kSansFamily = "DejaVu Sans";
constexpr const char* kMonoFamily = "DejaVu Sans Mono";
#endif

struct Scene {
  AssLibrary library = AssLibrary::create().value();
  std::vector<std::unique_ptr<SubtitleAtlas>> returned;
  AtlasPool pool{[this](std::unique_ptr<SubtitleAtlas> atlas) { returned.push_back(std::move(atlas)); }};
  SubtitleRenderer renderer = SubtitleRenderer::create(library, {}).value();
  SubtitleTrack track;

  static Scene ass(std::string_view script) {
    return Scene([&](const AssLibrary& library) { return SubtitleTrack::from_ass(library, script).value(); });
  }
  static Scene srt(std::string_view text) {
    return Scene([&](const AssLibrary& library) {
      return srt_track(library, std::format("1\n00:00:00,000 --> 00:00:01,000\n{}\n", text)).value();
    });
  }
  template <class Make>
  explicit Scene(Make make) : track(make(library)) {}
  Scene(const Scene&) = delete;
  Scene& operator=(const Scene&) = delete;

  SubtitleFrame render(double seconds, const RenderTarget& target) {
    for (auto& atlas : returned) pool.give_back(std::move(atlas));
    returned.clear();
    auto outcome = renderer.render(
        track, {.pts_us = static_cast<std::int64_t>(seconds * 1e6), .epoch = 0, .target = target}, pool);
    REQUIRE(outcome);
    REQUIRE(std::holds_alternative<SubtitleFrame>(*outcome));
    return std::get<SubtitleFrame>(std::move(*outcome));
  }
  SubtitleFrame styled(double seconds, SubtitleStyle style) {
    return render(seconds, {.width = 1280, .height = 720, .style = std::move(style)});
  }
  Box at(double seconds, float position, float lift = 0.0F) {
    return draw(render(seconds, {.width = 640, .height = 360, .line_lift = lift, .line_position = position}))
        .covered();
  }
};

bool shows(const SubtitleFrame& frame, Rgba8 color) {
  return std::ranges::any_of(frame.rects, [&](const SubtitleRect& rect) { return rect.color == color; });
}

int width(const Box& box) {
  return box.x1 - box.x0;
}

bool same_picture(const SubtitleFrame& a, const SubtitleFrame& b) {
  return a.atlas != nullptr && b.atlas != nullptr && a.rects == b.rects && a.atlas->pixels == b.atlas->pixels;
}

// A script of one line on [0, 1) s, its header's height and lines free.
std::string script(int play_res_y, std::string_view info, std::string_view line, int margin = 20) {
  return std::format(
      "[Script Info]\nScriptType: v4.00+\nPlayResX: {}\nPlayResY: {}\n{}\n"
      "[V4+ Styles]\n"
      "Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, BorderStyle, Outline, "
      "Shadow, "
      "Alignment, MarginL, MarginR, MarginV\n"
      "Style: Default,DejaVu Sans,{},&H0000FFFF,&H00FF0000,&H00000000,1,0,0,2,0,0,{}\n"
      "Style: Sign,DejaVu Sans,{},&H0000FFFF,&H00FF0000,&H00000000,1,0,0,2,0,0,0\n"
      "[Events]\n"
      "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n{}\n",
      play_res_y * 16 / 9, play_res_y, info, play_res_y / 15, margin * play_res_y / 360, play_res_y / 15,
      line);
}
constexpr std::string_view kLine = "Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,Wait for me";

}  // namespace

// --- Text tracks ---

TEST_CASE("Style: a text track takes the colors, the outline and the shadow, and gives them back",
          "[render][style]") {
  Scene scene = Scene::srt("Wait for me");
  const SubtitleFrame plain = scene.styled(0.5, {});
  CHECK(shows(plain, kWhite));
  CHECK(shows(plain, kBlack));

  const SubtitleFrame colored = scene.styled(0.5, {.text_color = 0xFFE08A, .outline_color = 0x203040});
  CHECK(shows(colored, {0xFF, 0xE0, 0x8A, 255}));
  CHECK(shows(colored, {0x20, 0x30, 0x40, 255}));
  CHECK_FALSE(shows(colored, kWhite));

  const SubtitleFrame bare = scene.styled(0.5, {.outline = 0, .shadow = 0});
  CHECK(shows(bare, kWhite));
  CHECK_FALSE(shows(bare, kBlack));
  const Box text = draw(bare).covered();
  const Box thick = draw(scene.styled(0.5, {.outline = 300, .shadow = 0})).covered();
  CHECK(std::abs(width(thick) - width(text) - 12) <= 2);  // three lines out of 360, on each side, at 720

  CHECK(same_picture(scene.styled(0.5, {}), plain));
}

TEST_CASE("Style: a text track takes the font and the weight", "[render][style]") {
  Scene scene = Scene::srt("Wait for me");
  const SubtitleStyle flat{.font = kMonoFamily, .bold = false, .outline = 0, .shadow = 0};
  SubtitleStyle sans = flat;
  sans.font = kSansFamily;
  SubtitleStyle heavy = sans;
  heavy.bold = true;
  const SubtitleFrame mono = scene.styled(0.5, flat);
  const SubtitleFrame plain = scene.styled(0.5, sans);
  CHECK_FALSE(same_picture(mono, plain));
  CHECK_FALSE(same_picture(scene.styled(0.5, heavy), plain));
  // A family that is not there: the text still shows.
  CHECK_FALSE(draw(scene.styled(0.5, {.font = "No such family"})).covered().empty());
}

TEST_CASE("Style: the box comes and goes on a line on screen", "[render][style]") {
  Scene scene = Scene::srt("Wait for me");
  const auto translucent = [](const SubtitleFrame& frame) {
    return std::ranges::any_of(
        frame.rects, [](const SubtitleRect& rect) { return rect.color == Rgba8{0, 0, 0, 255 - 0x60}; });
  };
  CHECK_FALSE(translucent(scene.styled(0.5, {})));
  CHECK(translucent(scene.styled(0.5, {.box = true})));
  CHECK_FALSE(translucent(scene.styled(0.5, {})));
}

// --- Styled tracks ---

TEST_CASE("Style: a styled track keeps its look unless asked otherwise, its signs always",
          "[render][style]") {
  Scene scene = Scene::ass(reference_script());
  SubtitleStyle style{.text_color = 0x80FF80, .outline_color = 0x102030};
  const Rgba8 green{0x80, 0xFF, 0x80, 255};
  std::vector<SubtitleFrame> authored;
  for (const double at : {0.5, 1.5, 2.5, 3.5, 4.5}) {
    authored.push_back(scene.styled(at, {}));
    CHECK(same_picture(scene.styled(at, style), authored.back()));
  }
  style.on_styled = true;
  // The bottom line and the one at the top are dialogue.
  CHECK(shows(scene.styled(0.5, style), green));
  CHECK(shows(scene.styled(1.5, style), green));
  // \pos and \move: signs.
  CHECK(same_picture(scene.styled(2.5, style), authored[2]));
  CHECK(same_picture(scene.styled(3.5, style), authored[3]));
  CHECK(same_picture(scene.styled(4.5, style), authored[4]));
  // Taken back, the script's look is whole.
  CHECK(same_picture(scene.styled(0.5, {}), authored[0]));
  CHECK(same_picture(scene.styled(1.5, {}), authored[1]));
}

TEST_CASE("Style: the outline has the same thickness whatever the script's units", "[render][style]") {
  const auto growth = [](int play_res_y, std::string_view info, int storage_height) {
    Scene scene = Scene::ass(script(play_res_y, info, kLine));
    const auto box = [&](int outline) {
      return draw(scene.render(0.5, {.width = 1280,
                                     .height = 720,
                                     .video_width = storage_height * 16 / 9,
                                     .video_height = storage_height,
                                     .style = {.outline = outline, .shadow = 0, .on_styled = true}}))
          .covered();
    };
    return width(box(200)) - width(box(0));
  };
  // Two lines out of 360 on each side, that is 8 pixels at 720.
  for (const int lines : {288, 360, 720, 1080}) {
    INFO("script of " << lines << " lines");
    CHECK(std::abs(growth(lines, "ScaledBorderAndShadow: yes", 1080) - 8) <= 2);
    CHECK(std::abs(growth(lines, "ScaledBorderAndShadow: no", 1080) - 8) <= 2);
    CHECK(std::abs(growth(lines, "", 720) - 8) <= 2);
    CHECK(std::abs(growth(lines, "ScaledBorderAndShadow: no\nLayoutResX: 640\nLayoutResY: 360", 1080) - 8) <=
          2);
  }
}

TEST_CASE("Style: the size of the dialogue stays the script's", "[render][style]") {
  Scene scene = Scene::ass(script(360, "", kLine));
  const SubtitleStyle same_font{.font = "DejaVu Sans", .outline = 0, .shadow = 0, .on_styled = true};
  const Box authored = draw(scene.styled(0.5, {})).covered();
  const Box styled = draw(scene.styled(0.5, same_font)).covered();
  CHECK(width(styled) == width(authored));
  CHECK(styled.y1 == authored.y1);
}

TEST_CASE("Style: the viewer's colors are not converted like the script's", "[render][style][compat]") {
  Scene scene = Scene::ass(reference_script());  // no YCbCr Matrix: TV.601 assumed on a BT.709 video
  const auto shown = [&](double at, const SubtitleStyle& style) {
    return scene.render(at, {.width = 640, .height = 360, .video_matrix = VideoMatrix{}, .style = style});
  };
  CHECK(shows(shown(0.5, {.text_color = 0xFFFF00, .on_styled = true}), {255, 255, 0, 255}));
  CHECK(shows(shown(2.5, {.text_color = 0xFFFF00, .on_styled = true}), {255, 24, 0, 255}));  // the red sign
}

TEST_CASE("Style: the next track takes it too", "[render][style]") {
  Scene scene = Scene::ass(script(360, "ScaledBorderAndShadow: yes", kLine));
  const SubtitleStyle style{.text_color = 0x80FF80, .outline = 300, .shadow = 0, .on_styled = true};
  std::ignore = scene.styled(0.5, style);
  scene.track =
      SubtitleTrack::from_ass(scene.library, script(1080, "ScaledBorderAndShadow: yes", kLine)).value();
  scene.renderer.forget();
  const SubtitleFrame next = scene.styled(0.5, style);
  Scene alone = Scene::ass(script(1080, "ScaledBorderAndShadow: yes", kLine));
  CHECK(same_picture(next, alone.styled(0.5, style)));
}

// --- Position ---

TEST_CASE("Position: the dialogue goes up and down, the signs stay", "[render][style]") {
  Scene scene = Scene::ass(reference_script());
  const Box plain = scene.at(0.5, 0.0F);
  const Box higher = scene.at(0.5, 0.2F);
  CHECK(std::abs(plain.y1 - higher.y1 - 68) <= 4);
  const Box lower = scene.at(0.5, -0.03F);
  CHECK(std::abs(lower.y1 - plain.y1 - 10) <= 2);
  CHECK(std::abs((lower.y1 - lower.y0) - (plain.y1 - plain.y0)) <= 1);
  for (const double at : {1.5, 2.5}) {
    CHECK(scene.at(at, -0.1F).y1 == scene.at(at, 0.0F).y1);
    CHECK(scene.at(at, 0.2F).y1 == scene.at(at, 0.0F).y1);
  }
}

TEST_CASE("Position: a line never leaves the picture by the bottom", "[render][style]") {
  for (const int margin : {0, 2, 10, 40}) {
    INFO("margin of " << margin);
    Scene scene = Scene::ass(script(360, "", kLine, margin));
    const Box plain = scene.at(0.5, 0.0F);
    const Box lowest = scene.at(0.5, kMinLinePosition);
    CHECK(lowest.y1 <= 360);
    CHECK(std::abs((lowest.y1 - lowest.y0) - (plain.y1 - plain.y0)) <= 1);  // whole
    CHECK(lowest.y1 >= plain.y1);
    if (margin >= 10) CHECK(lowest.y1 > plain.y1);
  }
}

TEST_CASE("Position: a sign or a margin of its own does not hold the other lines", "[render][style]") {
  const Box alone = Scene::ass(script(360, "", kLine)).at(0.5, kMinLinePosition);
  const std::string with_sign =
      std::string(kLine) + "\nDialogue: 0,0:00:00.00,0:00:01.00,Sign,,0,0,0,,{\\an7\\pos(20,20)}Shop";
  CHECK(Scene::ass(script(360, "", with_sign)).at(0.5, kMinLinePosition).y1 == alone.y1);
  // The event's margin counts before the style's.
  const std::string own = "Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,60,,Wait for me";
  CHECK(std::abs(Scene::ass(script(360, "", own)).at(0.5, kMinLinePosition).y1 - alone.y1) <= 1);
}

TEST_CASE("Position: the playback bar still raises a lowered line, a raised one stays", "[render][style]") {
  Scene scene = Scene::ass(reference_script());
  const Box above_bar = scene.at(0.5, 0.0F, 0.1F);
  CHECK(scene.at(0.5, -0.05F, 0.1F).y1 == above_bar.y1);
  CHECK(scene.at(0.5, 0.05F, 0.1F).y1 == above_bar.y1);
  CHECK(scene.at(0.5, 0.3F, 0.1F).y1 == scene.at(0.5, 0.3F).y1);
}

TEST_CASE("Position: with black bars, a text track goes down to the window's edge", "[render][style]") {
  Scene scene = Scene::srt("Wait for me");
  const auto bottom = [&](float position) {
    return draw(scene.render(0.5, {.width = 640,
                                   .height = 480,
                                   .video_width = 640,
                                   .video_height = 360,
                                   .line_position = position}))
        .covered()
        .y1;
  };
  CHECK(bottom(kMinLinePosition) > bottom(0.0F));
  CHECK(bottom(kMinLinePosition) <= 480);
}

TEST_CASE("Position: out of range is refused", "[render][style]") {
  Scene scene = Scene::ass(reference_script());
  for (const float position : {-0.5F, 0.75F}) {
    const auto refused = scene.renderer.render(
        scene.track,
        RenderRequest{.pts_us = 500'000, .target = {.width = 640, .height = 360, .line_position = position}},
        scene.pool);
    REQUIRE_FALSE(refused);
    CHECK(refused.error().code == RefusalCode::FieldOutOfRange);
  }
}

}  // namespace kirari::subs::test
