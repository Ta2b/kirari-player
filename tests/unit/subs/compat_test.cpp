// Compatibility with the current player (mpv): VSFilter colors, fonts of [Fonts] sections, and a single
// refusal of content too large for the atlas.
#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "subs/ass_library.h"
#include "subs/atlas_pool.h"
#include "subs/subs_worker.h"
#include "subs/subtitle_renderer.h"
#include "subs/subtitle_track.h"
#include "subs/vsfilter_color.h"
#include "support.h"

using kirari::ColorMatrix;
using kirari::ColorRange;
using kirari::RefusalCode;
using kirari::subs::Rgba8;
using kirari::subs::ScriptMatrix;
using kirari::subs::SubtitleFrame;
using kirari::subs::VideoMatrix;
using kirari::subs::vsfilter_bt601_on_bt709;
using kirari::subs::vsfilter_converts;

namespace {

constexpr VideoMatrix kHd{.matrix = ColorMatrix::Bt709, .range = ColorRange::Limited};

// A track, a renderer and its reserve; released atlases come back at each render.
struct Scene {
  kirari::subs::AssLibrary library = kirari::subs::AssLibrary::create().value();
  std::vector<std::unique_ptr<kirari::subs::SubtitleAtlas>> returned;
  kirari::subs::AtlasPool pool{
      [this](std::unique_ptr<kirari::subs::SubtitleAtlas> atlas) { returned.push_back(std::move(atlas)); }};
  kirari::subs::SubtitleRenderer renderer;
  kirari::subs::SubtitleTrack track;

  explicit Scene(std::string_view script, kirari::subs::RendererOptions options = {})
      : renderer(kirari::subs::SubtitleRenderer::create(library, options).value()),
        track(kirari::subs::SubtitleTrack::from_ass(library, script).value()) {}

  auto render(double seconds, kirari::subs::RenderTarget target) {
    for (auto& atlas : returned) pool.give_back(std::move(atlas));
    returned.clear();
    return renderer.render(
        track, {.pts_us = static_cast<std::int64_t>(seconds * 1e6), .epoch = 0, .target = target}, pool);
  }

  SubtitleFrame frame(double seconds, kirari::subs::RenderTarget target) {
    auto outcome = render(seconds, target);
    REQUIRE(outcome);
    REQUIRE(std::holds_alternative<SubtitleFrame>(*outcome));
    return std::get<SubtitleFrame>(std::move(*outcome));
  }

  // Fill color of the red text \1c&H0000FF& at 2.5 s.
  Rgba8 red_text(std::optional<VideoMatrix> video) {
    const SubtitleFrame red = frame(2.5, {.width = 640, .height = 360, .video_matrix = video});
    REQUIRE_FALSE(red.rects.empty());
    for (const auto& rect : red.rects) CHECK(rect.color == red.rects.front().color);
    return red.rects.front().color;
  }
};

std::string with_matrix(std::string_view matrix) {
  return kirari::subs::test::with_info_line(kirari::subs::test::reference_script(), matrix);
}

}  // namespace

TEST_CASE("vsfilter_bt601_on_bt709: RGB, 8-bit limited BT.601 YCbCr, then RGB through BT.709", "[compat]") {
  // Values of mpv's conversion (mp_get_csp_matrix then mp_map_fixp_color), recomputed separately.
  CHECK(vsfilter_bt601_on_bt709({255, 0, 0, 255}) == Rgba8{255, 24, 0, 255});
  CHECK(vsfilter_bt601_on_bt709({0, 255, 0, 255}) == Rgba8{0, 216, 0, 255});
  CHECK(vsfilter_bt601_on_bt709({0, 0, 255, 255}) == Rgba8{0, 15, 255, 255});
  CHECK(vsfilter_bt601_on_bt709({255, 255, 0, 255}) == Rgba8{255, 240, 0, 255});
  CHECK(vsfilter_bt601_on_bt709({255, 128, 0, 255}) == Rgba8{255, 133, 0, 255});
  CHECK(vsfilter_bt601_on_bt709({200, 100, 50, 255}) == Rgba8{209, 107, 46, 255});
  // Grays do not change: both matrices have the same white luminance.
  CHECK(vsfilter_bt601_on_bt709({255, 255, 255, 255}) == Rgba8{255, 255, 255, 255});
  CHECK(vsfilter_bt601_on_bt709({128, 128, 128, 255}) == Rgba8{128, 128, 128, 255});
  CHECK(vsfilter_bt601_on_bt709({0, 0, 0, 255}) == Rgba8{0, 0, 0, 255});
  CHECK(vsfilter_bt601_on_bt709({255, 0, 0, 0x37}).a == 0x37);  // alpha passes as is
}

TEST_CASE("vsfilter_converts: only TV.601 or without a header, on limited BT.709", "[compat]") {
  CHECK(vsfilter_converts(ScriptMatrix::Bt601Tv, kHd));
  CHECK(vsfilter_converts(ScriptMatrix::Absent, kHd));
  CHECK_FALSE(vsfilter_converts(ScriptMatrix::None, kHd));
  CHECK_FALSE(vsfilter_converts(ScriptMatrix::Other, kHd));
  CHECK_FALSE(vsfilter_converts(ScriptMatrix::Bt601Tv, std::nullopt));
  CHECK_FALSE(vsfilter_converts(ScriptMatrix::Bt601Tv, VideoMatrix{.matrix = ColorMatrix::Bt601}));
  CHECK_FALSE(vsfilter_converts(ScriptMatrix::Bt601Tv, VideoMatrix{.range = ColorRange::Full}));
  CHECK_FALSE(vsfilter_converts(ScriptMatrix::Bt601Tv, VideoMatrix{.matrix = ColorMatrix::Bt2020Ncl}));
}

TEST_CASE("Rendering: a TV.601 script on a BT.709 video takes VSFilter's colors", "[compat][render]") {
  Scene tv601(with_matrix("YCbCr Matrix: TV.601"));
  CHECK(tv601.track.script_matrix() == ScriptMatrix::Bt601Tv);
  CHECK(tv601.red_text(kHd) == Rgba8{255, 24, 0, 255});
  CHECK(tv601.red_text(std::nullopt) == Rgba8{255, 0, 0, 255});  // unknown video: as is
  CHECK(tv601.red_text(VideoMatrix{.matrix = ColorMatrix::Bt601}) == Rgba8{255, 0, 0, 255});
  CHECK(tv601.red_text(kHd) == Rgba8{255, 24, 0, 255});  // and back, on the same renderer

  Scene absent(kirari::subs::test::reference_script());
  CHECK(absent.track.script_matrix() == ScriptMatrix::Absent);
  CHECK(absent.red_text(kHd) == Rgba8{255, 24, 0, 255});

  Scene tv709(with_matrix("YCbCr Matrix: TV.709"));
  CHECK(tv709.track.script_matrix() == ScriptMatrix::Other);
  CHECK(tv709.red_text(kHd) == Rgba8{255, 0, 0, 255});

  Scene none(with_matrix("YCbCr Matrix: None"));
  CHECK(none.red_text(kHd) == Rgba8{255, 0, 0, 255});
}

TEST_CASE("Rendering: same frame, other track header, colors redone", "[compat][render]") {
  // libass sees the same coverages (change 0); only the colors differ.
  Scene scene(with_matrix("YCbCr Matrix: TV.601"));
  const auto plain = kirari::subs::SubtitleTrack::from_ass(scene.library, with_matrix("YCbCr Matrix: None"));
  REQUIRE(plain);
  CHECK(scene.red_text(kHd) == Rgba8{255, 24, 0, 255});
  const kirari::subs::RenderTarget target{.width = 640, .height = 360, .video_matrix = kHd};
  auto outcome =
      scene.renderer.render(*plain, {.pts_us = 2'500'000, .epoch = 0, .target = target}, scene.pool);
  REQUIRE(outcome);
  REQUIRE(std::holds_alternative<SubtitleFrame>(*outcome));
  const auto& frame = std::get<SubtitleFrame>(*outcome);
  REQUIRE_FALSE(frame.rects.empty());
  CHECK(frame.rects.front().color == Rgba8{255, 0, 0, 255});
}

TEST_CASE("Text track: None header, colors never converted", "[compat][track]") {
  auto library = kirari::subs::AssLibrary::create();
  REQUIRE(library);
  auto track = kirari::subs::SubtitleTrack::text(*library);
  REQUIRE(track);
  CHECK(track->script_matrix() == ScriptMatrix::None);
  CHECK_FALSE(track->embeds_fonts());
}

TEST_CASE("Rendering: the fonts of a [Fonts] section serve without a system font", "[compat][render]") {
  const std::vector<std::byte> font = kirari::subs::test::system_font_bytes();
  if (font.empty()) SKIP("DejaVu Sans missing from the system");
  const kirari::subs::RendererOptions no_system{.fonts = kirari::subs::FontProvider::None};
  const kirari::subs::RenderTarget target{.width = 640, .height = 360};

  Scene without(kirari::subs::test::reference_script(), no_system);
  CHECK_FALSE(without.track.embeds_fonts());
  CHECK(without.frame(0.5, target).atlas == nullptr);  // control: no known font

  const std::string script = std::string(kirari::subs::test::reference_script()) +
                             kirari::subs::test::ass_font_section("DejaVuSans_0.ttf", font);
  Scene with(script, no_system);
  CHECK(with.track.embeds_fonts());
  kirari::subs::test::check_atlas(with.frame(0.5, target));
}

TEST_CASE("SubsWorker: the fonts of a script chosen after a first rendering serve", "[compat][worker]") {
  const std::vector<std::byte> font = kirari::subs::test::system_font_bytes();
  if (font.empty()) SKIP("DejaVu Sans missing from the system");
  kirari::subs::test::RecordingSink sink;
  const auto discard = [](std::unique_ptr<kirari::subs::SubtitleAtlas>) {};
  auto worker = kirari::subs::SubsWorker::create({.fonts = kirari::subs::FontProvider::None}, sink, discard);
  REQUIRE(worker);
  const auto select = [&](std::uint32_t id, std::string_view script) {
    const kirari::subs::test::TempFile file("track.ass", script);
    (*worker)->handle(kirari::subs::SelectTrack{.id = id, .source = kirari::subs::ExternalFile{file.path()}});
  };
  const kirari::subs::RenderRequest request{
      .pts_us = 500'000, .epoch = 0, .target = {.width = 640, .height = 360}};

  select(1, kirari::subs::test::reference_script());
  (*worker)->handle(request);  // the renderer looks for DejaVu Sans, in vain, and remembers it
  select(2, std::string(kirari::subs::test::reference_script()) +
                kirari::subs::test::ass_font_section("DejaVuSans_0.ttf", font));
  (*worker)->handle(request);
  auto frames = sink.take_frames();
  REQUIRE(frames.size() == 2);
  CHECK(frames[0].atlas == nullptr);
  kirari::subs::test::check_atlas(frames[1]);
}

TEST_CASE("Rendering: content too large for the atlas is rendered smaller, not thrown away",
          "[compat][render]") {
  // A full square over the whole image, bordered: fill and border are each 2050 × 2050, and two such
  // rectangles do not fit in 4096 × 4096.
  const std::string script =
      "[Script Info]\nScriptType: v4.00+\nPlayResX: 100\nPlayResY: 100\n\n"
      "[V4+ Styles]\n"
      "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
      "Italic, "
      "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
      "MarginL, "
      "MarginR, MarginV, Encoding\n"
      "Style: Default,DejaVu "
      "Sans,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,7,0,0,0,"
      "1\n\n"
      "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
      "Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,{\\pos(0,0)\\p1}m 0 0 l 100 0 100 100 0 100\n"
      "Dialogue: 0,0:00:02.00,0:00:03.00,Default,,0,0,0,,{\\pos(0,0)\\p1}m 0 0 l 100 0 100 100 0 100\n";
  Scene scene(script);
  const kirari::subs::RenderTarget target{.width = 2050, .height = 2050};

  // Rendered at half size, stretched at display: the drawing stays on screen.
  const kirari::subs::SubtitleFrame first = scene.frame(0.2, target);
  REQUIRE(first.atlas != nullptr);
  CHECK(first.width == 1025);
  CHECK(first.height == 1025);
  CHECK(first.rects.size() >= 2);
  CHECK(scene.frame(1.5, target).atlas == nullptr);  // between the two events
  const kirari::subs::SubtitleFrame again = scene.frame(2.5, target);
  REQUIRE(again.atlas != nullptr);
  CHECK(again.width == 1025);

  // On a card whose textures allow a larger atlas, the same drawing keeps its size.
  Scene large(script);
  const kirari::subs::SubtitleFrame whole =
      large.frame(0.2, {.width = 2050, .height = 2050, .atlas_side = kirari::subs::kMaxAtlasSide});
  REQUIRE(whole.atlas != nullptr);
  CHECK(whole.width == 2050);
  CHECK(std::max(whole.atlas->width, whole.atlas->height) > kirari::subs::kGuaranteedAtlasSide);
}

TEST_CASE("Rendering: the line left after a drawing too heavy comes back at full size", "[compat][render]") {
  // The full-screen drawing forces the reduced render; once it is over, the line that still lasts is new
  // content that fits in the atlas, rendered at full size.
  const std::string script =
      "[Script Info]\nScriptType: v4.00+\nPlayResX: 100\nPlayResY: 100\n\n"
      "[V4+ Styles]\n"
      "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
      "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
      "Alignment, "
      "MarginL, MarginR, MarginV, Encoding\n"
      "Style: Default,DejaVu Sans,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,7,"
      "0,0,0,1\n\n"
      "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
      "Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,{\\pos(0,0)\\p1}m 0 0 l 100 0 100 100 0 100\n"
      "Dialogue: 1,0:00:00.00,0:01:00.00,Default,,0,0,0,,{\\an2\\bord0\\fs6}Next dialogue\n";
  Scene scene(script);
  const kirari::subs::RenderTarget target{.width = 2050, .height = 2050};
  CHECK(scene.frame(0.5, target).width == 1025);
  const kirari::subs::SubtitleFrame after = scene.frame(30.0, target);
  REQUIRE(after.atlas != nullptr);
  CHECK(after.width == 2050);
  CHECK(after.height == 2050);
  CHECK(scene.frame(31.0, target).width == 2050);  // what follows stays at full size
}
