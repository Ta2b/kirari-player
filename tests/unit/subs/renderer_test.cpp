#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <initializer_list>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../app/captured_log.h"
#include "subs/ass_library.h"
#include "subs/atlas_pool.h"
#include "subs/subtitle_renderer.h"
#include "subs/subtitle_track.h"
#include "support.h"

using kirari::RefusalCode;
using kirari::subs::AtlasPool;
using kirari::subs::RenderRequest;
using kirari::subs::SubtitleAtlas;
using kirari::subs::SubtitleFrame;
using kirari::subs::SubtitleRenderer;
using kirari::subs::WaitForAtlas;
using kirari::subs::test::Box;
using kirari::subs::test::draw;
using kirari::subs::test::kScriptHeight;
using kirari::subs::test::kScriptWidth;

namespace {

// Library, renderer, track and reserve of a test; released atlases wait in returned, as in the thread's
// mailbox.
struct Bench {
  kirari::subs::AssLibrary library = kirari::subs::AssLibrary::create().value();
  std::vector<std::unique_ptr<SubtitleAtlas>> returned;
  AtlasPool pool{[this](std::unique_ptr<SubtitleAtlas> atlas) { returned.push_back(std::move(atlas)); }};
  SubtitleRenderer renderer = SubtitleRenderer::create(library, {}).value();
  kirari::subs::SubtitleTrack track;
  kirari::subs::SubtitleStyle style;  // the one render() asks for

  enum class Format : std::uint8_t { Ass, Srt };

  explicit Bench(std::string_view script, Format format = Format::Ass,
                 kirari::subs::SubtitleStyle wanted = {})
      : track(format == Format::Ass ? kirari::subs::SubtitleTrack::from_ass(library, script).value()
                                    : kirari::subs::test::srt_track(library, script).value()),
        style(std::move(wanted)) {}

  void recycle() {
    for (auto& atlas : returned) pool.give_back(std::move(atlas));
    returned.clear();
  }

  SubtitleFrame render(double seconds, int width = kScriptWidth, int height = kScriptHeight,
                       float scale = 1.0F) {
    return render_on(seconds, {.width = width, .height = height, .font_scale = scale, .style = style});
  }

  SubtitleFrame render_on(double seconds, const kirari::subs::RenderTarget& target) {
    recycle();
    const RenderRequest request{
        .pts_us = static_cast<std::int64_t>(seconds * 1e6), .epoch = 0, .target = target};
    auto outcome = renderer.render(track, request, pool);
    REQUIRE(outcome);
    REQUIRE(std::holds_alternative<SubtitleFrame>(*outcome));
    return std::get<SubtitleFrame>(std::move(*outcome));
  }
};

}  // namespace

TEST_CASE("Rendering: the Default style is placed at the bottom center, bordered in black", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const SubtitleFrame frame = bench.render(0.5);
  CHECK(frame.pts_us == 500'000);
  CHECK(frame.width == kScriptWidth);
  kirari::subs::test::check_atlas(frame);

  const Box box = draw(frame).covered();
  REQUIRE_FALSE(box.empty());
  CHECK(box.y0 > kScriptHeight / 2);        // bottom half
  CHECK(box.y1 <= kScriptHeight - 20 + 4);  // above the vertical margin (border included)
  CHECK(std::abs((box.x0 + box.x1) / 2 - kScriptWidth / 2) < 8);  // centered
  // Black border and white fill: two colors among the rectangles.
  bool white = false;
  bool black = false;
  for (const auto& rect : frame.rects) {
    white = white || (rect.color == kirari::subs::Rgba8{255, 255, 255, 255});
    black = black || (rect.color == kirari::subs::Rgba8{0, 0, 0, 255});
  }
  CHECK(white);
  CHECK(black);
}

TEST_CASE("Rendering: the Top style is placed at the top, in yellow", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const SubtitleFrame frame = bench.render(1.5);
  kirari::subs::test::check_atlas(frame);
  const auto canvas = draw(frame);
  const Box box = canvas.covered();
  REQUIRE_FALSE(box.empty());
  CHECK(box.y0 >= 20 - 2);
  CHECK(box.y1 < kScriptHeight / 2);
  REQUIRE(frame.rects.size() >= 1);
  CHECK(frame.rects.front().color == kirari::subs::Rgba8{255, 255, 0, 255});
}

TEST_CASE("Rendering: \\pos places the text, \\1c colors it", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const SubtitleFrame frame = bench.render(2.5);
  kirari::subs::test::check_atlas(frame);
  const auto canvas = draw(frame);
  const Box box = canvas.covered();
  REQUIRE_FALSE(box.empty());
  CHECK(box.x0 >= 40);
  CHECK(box.x0 < 40 + 8);
  CHECK(box.y0 >= 60);
  CHECK(box.y0 < 60 + 16);
  CHECK(canvas.opacity_at(20, 20) == 0.0F);    // nothing at the top left
  CHECK(canvas.opacity_at(600, 300) == 0.0F);  // nothing at the bottom right
  for (const auto& rect : frame.rects) CHECK(rect.color == kirari::subs::Rgba8{255, 0, 0, 255});
}

TEST_CASE("Rendering: \\alpha becomes the opacity of the rectangles", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const SubtitleFrame frame = bench.render(3.5);
  kirari::subs::test::check_atlas(frame);
  for (const auto& rect : frame.rects) CHECK(rect.color.a == 255 - 0x80);
  const auto canvas = draw(frame);
  float peak = 0.0F;
  for (const float o : canvas.opacity) peak = std::max(peak, o);
  CHECK(peak > 0.45F);
  CHECK(peak < 0.55F);
}

TEST_CASE("Rendering: at the output resolution, without cropping the script", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const SubtitleFrame frame = bench.render(2.5, 2 * kScriptWidth, 2 * kScriptHeight);
  CHECK(frame.width == 2 * kScriptWidth);
  const Box box = draw(frame).covered();
  REQUIRE_FALSE(box.empty());
  CHECK(box.x0 >= 80);
  CHECK(box.x0 < 80 + 16);
  CHECK(box.y0 >= 120);
}

TEST_CASE("Rendering: nothing to draw outside the events", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const SubtitleFrame frame = bench.render(6.0);
  CHECK(frame.atlas == nullptr);
  CHECK(frame.rects.empty());
}

TEST_CASE("Rendering: the offset reads the instant pts − delay (P3.72)", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  bench.recycle();
  // At 6 s, nothing; a 2 s delay reads instant 4 s, which has its event.
  const RenderRequest late{.pts_us = 6'000'000,
                           .epoch = 0,
                           .delay_us = 2'000'000,
                           .target = {.width = kScriptWidth, .height = kScriptHeight}};
  auto outcome = bench.renderer.render(bench.track, late, bench.pool);
  REQUIRE(outcome);
  REQUIRE(std::holds_alternative<SubtitleFrame>(*outcome));
  const SubtitleFrame& frame = std::get<SubtitleFrame>(*outcome);
  CHECK(frame.pts_us == 6'000'000);
  CHECK_FALSE(frame.rects.empty());
}

TEST_CASE("Rendering: an extreme delay is refused before computing the instant", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const RenderRequest request{.pts_us = 500'000,
                              .delay_us = std::numeric_limits<std::int64_t>::min(),
                              .target = {.width = kScriptWidth, .height = kScriptHeight}};
  const auto result = bench.renderer.render(bench.track, request, bench.pool);
  REQUIRE_FALSE(result);
  CHECK(result.error().code == RefusalCode::FieldOutOfRange);
}

TEST_CASE("Rendering: unchanged content reuses the atlas without a new upload", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const SubtitleFrame first = bench.render(0.2);
  const SubtitleFrame second = bench.render(0.6);
  REQUIRE(first.atlas != nullptr);
  CHECK(second.atlas == first.atlas);
  CHECK(second.atlas->generation == first.atlas->generation);
  CHECK(second.rects == first.rects);
  CHECK(bench.pool.in_flight() == 1);

  const SubtitleFrame third = bench.render(1.5);  // another event
  REQUIRE(third.atlas != nullptr);
  CHECK(third.atlas->generation > first.atlas->generation);
}

TEST_CASE("Rendering: two successive renderings do not start from the same generation (B24-01)", "[render]") {
  std::uint64_t last_of_first = 0;
  {
    Bench first(kirari::subs::test::reference_script());
    const SubtitleFrame frame = first.render(0.2);
    REQUIRE(frame.atlas != nullptr);
    last_of_first = frame.atlas->generation;
  }
  // A new render (chain reopening, next episode): the screen keeps the last uploaded pair (address,
  // generation); a generation that fell back on a value already seen would make it skip an upload.
  Bench second(kirari::subs::test::reference_script());
  const SubtitleFrame frame = second.render(0.2);
  REQUIRE(frame.atlas != nullptr);
  CHECK(frame.atlas->generation > last_of_first);
}

TEST_CASE("Rendering: a move alone keeps the atlas and changes the positions", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const SubtitleFrame start = bench.render(4.2);
  const SubtitleFrame later = bench.render(4.6);
  REQUIRE(start.atlas != nullptr);
  CHECK(later.atlas == start.atlas);
  REQUIRE(later.rects.size() == start.rects.size());
  CHECK(later.rects.front().src == start.rects.front().src);
  CHECK(later.rects.front().dst_x > start.rects.front().dst_x + 100);  // 400 px in 1 s, 0.4 s later
  CHECK(draw(later).covered().x0 > draw(start).covered().x0 + 100);
}

TEST_CASE("Rendering: new content past the reserve waits for an atlas to come back", "[render]") {
  constexpr int kReserve = static_cast<int>(kirari::subs::kMaxAtlasesInFlight);
  Bench bench(kirari::subs::test::numbered_script(kReserve + 2));
  std::vector<SubtitleFrame> held;
  for (int i = 0; i < kReserve; ++i) held.push_back(bench.render(i + 0.5));
  CHECK(bench.pool.in_flight() == kirari::subs::kMaxAtlasesInFlight);

  const RenderRequest next{
      .pts_us = (kReserve * 1'000'000LL) + 500'000, .epoch = 0, .target = {.width = 640, .height = 360}};
  auto waiting = bench.renderer.render(bench.track, next, bench.pool);
  REQUIRE(waiting);
  CHECK(std::holds_alternative<WaitForAtlas>(*waiting));

  held.erase(held.begin());  // render releases the oldest image
  REQUIRE(bench.returned.size() == 1);
  bench.recycle();
  auto served = bench.renderer.render(bench.track, next, bench.pool);
  REQUIRE(served);
  REQUIRE(std::holds_alternative<SubtitleFrame>(*served));
  kirari::subs::test::check_atlas(std::get<SubtitleFrame>(*served));
  CHECK(bench.pool.in_flight() == kirari::subs::kMaxAtlasesInFlight);
}

TEST_CASE("Rendering: the font scale enlarges the text, live", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const Box normal = draw(bench.render(0.5)).covered();
  const Box bigger = draw(bench.render(0.5, kScriptWidth, kScriptHeight, 1.5F)).covered();
  REQUIRE_FALSE(normal.empty());
  REQUIRE_FALSE(bigger.empty());
  CHECK(bigger.y1 - bigger.y0 > (normal.y1 - normal.y0) * 5 / 4);
  CHECK(bigger.x1 - bigger.x0 > (normal.x1 - normal.x0) * 5 / 4);
  const Box back = draw(bench.render(0.5)).covered();  // back to 1: the original size
  CHECK(back.y1 - back.y0 == normal.y1 - normal.y0);
}

// The bound of the libass patch (ports/libass): a glyph image beyond four times the image's area, 4096 × 4096
// at least, is not rendered. An oversized \fscx or drawing took GBs per render thread.
TEST_CASE("Rendering: an oversized drawing is not rendered, a drawing that overflows the frame is",
          "[render]") {
  Bench within(kirari::subs::test::shape_script(-1000, -1000, 3000));  // 9 Mpx, under the bound
  const Box box = draw(within.render(0.5)).covered();
  CHECK(box.x0 == 0);
  CHECK(box.y0 == 0);
  CHECK(box.x1 == kScriptWidth);
  CHECK(box.y1 == kScriptHeight);

  Bench beyond(kirari::subs::test::shape_script(-3000, -3000, 6000));  // 36 Mpx
  CHECK(beyond.render(0.5).rects.empty());
}

// The other bound of the libass patch: each drawing is under the first one, their sum is not. A script of 18
// KB took more than 11 GB; this one takes 760 MB without the bound, so that a libass that lacks it only fails
// the test.
TEST_CASE("Rendering: the drawings of one frame are bounded together", "[render]") {
  INFO(
      "needs a libass built with the current ports/libass/multithreaded-rendering.patch: run "
      "tools/deps/linux-from-source.sh again");
  constexpr std::size_t kDrawings = 40;  // 19 MB each, for the 512 MiB libass may hold
  std::string script = kirari::subs::test::shape_script(-1000, -1000, 3000);
  for (std::size_t i = 1; i < kDrawings; ++i) {  // each one distinct: nothing comes from the caches
    script += std::format(
        "Dialogue: 0,0:00:00.00,0:00:0{1}.00,Default,,0,0,0,,"
        "{{\\an7\\pos(-1000,-1000)\\bord0\\shad0\\p1}}m 0 0 l {0} 0 {0} {0} 0 {0}{{\\p0}}\n",
        3000 + i, i + 1 < kDrawings ? 1 : 3);
  }
  Bench bench(script);
  const std::size_t shown = bench.render(0.5).rects.size();
  CHECK(shown > kDrawings / 2);
  CHECK(shown < kDrawings);
  // The last drawing, left out, stays alone after the others: it is drawn, not remembered as empty.
  bench.render(1.5);
  CHECK(bench.render(1.6).rects.size() == 1);
}

TEST_CASE("Rendering: refuses an out-of-range target", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const auto refused = [&](kirari::subs::RenderTarget target) {
    auto outcome =
        bench.renderer.render(bench.track, {.pts_us = 0, .epoch = 0, .target = target}, bench.pool);
    return !outcome && outcome.error().code == RefusalCode::FieldOutOfRange;
  };
  CHECK(refused({.width = 0, .height = 360}));
  CHECK(refused({.width = 640, .height = kirari::subs::kMaxTargetSide + 1}));
  CHECK(refused({.width = 640, .height = 360, .video_width = 1920, .video_height = 0}));
  CHECK(refused({.width = 640, .height = 360, .font_scale = 0.1F}));
  CHECK(refused({.width = 640, .height = 360, .font_scale = 5.0F}));
  CHECK(kirari::subs::SubtitleRenderer::create(bench.library, {.render_threads = -1}).error().code ==
        RefusalCode::FieldOutOfRange);
}

TEST_CASE("Rendering: a converted SRT file shows at its timestamps, at the bottom, colored",
          "[render][srt]") {
  Bench bench(
      "1\n00:00:01,000 --> 00:00:02,000\n<font color=\"#00FF00\">Green</font>\n\n"
      "2\n00:00:03,000 --> 00:00:04,000\n<i>Slanted</i>\non two lines\n",
      Bench::Format::Srt);
  CHECK(bench.render(0.5).atlas == nullptr);
  CHECK(bench.render(2.5).atlas == nullptr);

  const SubtitleFrame green = bench.render(1.5);
  kirari::subs::test::check_atlas(green);
  bool fill = false;
  for (const auto& rect : green.rects) fill = fill || rect.color == kirari::subs::Rgba8{0, 255, 0, 255};
  CHECK(fill);
  const Box one = draw(green).covered();
  CHECK(one.y0 > kScriptHeight / 2);  // Default style: at the bottom

  // Two lines: clearly higher than a single one.
  const Box two = draw(bench.render(3.5)).covered();
  CHECK(two.y1 - two.y0 > 3 * (one.y1 - one.y0) / 2);
}

TEST_CASE("Rendering: with black bars, the script fits the frame and its pixels stay square", "[render]") {
  Bench bench(kirari::subs::test::square_script());
  // 16:9 on 16:10: a 20-line bar at the top and bottom. The square stays square (libass made it 11% taller
  // than wide) and sits on the image, 20 lines lower.
  const Box letterbox =
      draw(bench.render_on(0.5, {.width = 640, .height = 400, .video_width = 1920, .video_height = 1080}))
          .covered();
  REQUIRE_FALSE(letterbox.empty());
  CHECK(std::abs(letterbox.x0 - 100) <= 1);
  CHECK(std::abs(letterbox.y0 - 120) <= 1);
  CHECK(std::abs((letterbox.x1 - letterbox.x0) - 100) <= 2);
  CHECK(std::abs((letterbox.y1 - letterbox.y0) - 100) <= 2);

  // Window wider than the video: 80 columns on each side.
  const Box pillarbox =
      draw(bench.render_on(0.5, {.width = 800, .height = 360, .video_width = 640, .video_height = 360}))
          .covered();
  REQUIRE_FALSE(pillarbox.empty());
  CHECK(std::abs(pillarbox.x0 - 180) <= 1);
  CHECK(std::abs(pillarbox.y0 - 100) <= 1);
  CHECK(std::abs((pillarbox.x1 - pillarbox.x0) - (pillarbox.y1 - pillarbox.y0)) <= 2);
}

TEST_CASE("Rendering: a non-square pixel stretches the video at display, the script follows it", "[render]") {
  Bench bench(kirari::subs::test::square_script());
  // An anamorphic 4:3 DVD: 480 × 480 storage, 4:3 pixel, so 640 × 480 on screen. The video fills the 640 ×
  // 480 window without a bar; with square pixels it would leave 80 columns.
  const Box square =
      draw(bench.render_on(0.5, {.width = 640, .height = 480, .video_width = 480, .video_height = 480}))
          .covered();
  const Box anamorphic = draw(bench.render_on(0.5, {.width = 640,
                                                    .height = 480,
                                                    .video_width = 480,
                                                    .video_height = 480,
                                                    .sample_aspect = 4.0 / 3.0}))
                             .covered();
  REQUIRE_FALSE(square.empty());
  REQUIRE_FALSE(anamorphic.empty());
  CHECK(anamorphic.x0 < square.x0 - 50);
}

namespace {
// The box of a cue is black, let through at 38 %; the text over it is opaque.
bool box_colour(const kirari::subs::Rgba8& colour) {
  return colour.r == 0 && colour.g == 0 && colour.b == 0 && colour.a > 0 && colour.a < 255;
}
// How many boxes each pixel of the image carries, at most; 0: no box.
int box_layers(const SubtitleFrame& frame) {
  std::vector<int> layers(static_cast<std::size_t>(frame.width) * static_cast<std::size_t>(frame.height));
  for (const auto& rect : frame.rects) {
    if (!box_colour(rect.color)) continue;
    for (int y = 0; y < rect.src.height; ++y) {
      for (int x = 0; x < rect.src.width; ++x) {
        const int px = rect.dst_x + x;
        const int py = rect.dst_y + y;
        if (px < 0 || py < 0 || px >= frame.width || py >= frame.height) continue;
        const auto at = static_cast<std::size_t>((rect.src.y + y) * frame.atlas->width + rect.src.x + x);
        if (frame.atlas->pixels[at] > 0)
          ++layers[static_cast<std::size_t>(py) * static_cast<std::size_t>(frame.width) +
                   static_cast<std::size_t>(px)];
      }
    }
  }
  return *std::ranges::max_element(layers);
}
}  // namespace

// The box lets the picture through: two boxes over each other make a darker bar.
TEST_CASE("Rendering: the box of a text track never darkens itself", "[render][srt]") {
  constexpr std::string_view kOver = "00:00:00,000 --> 00:00:01,000\n";
  const auto layers = [&](std::initializer_list<std::string_view> cues, int width, int height) {
    std::string srt;
    for (const std::string_view cue : cues) srt += std::format("1\n{}{}\n\n", kOver, cue);
    Bench bench(srt, Bench::Format::Srt, {.box = true});
    const SubtitleFrame frame = bench.render(0.5, width, height);
    REQUIRE(frame.atlas != nullptr);
    return box_layers(frame);
  };
  for (const auto& [width, height] : {std::pair{640, 360}, std::pair{1280, 720}, std::pair{2560, 1440}}) {
    INFO(width << " x " << height);
    CHECK(layers({"Are you coming?"}, width, height) == 1);
    CHECK(layers({"- Are you coming?\n- Yes, right now!"}, width, height) == 1);
    CHECK(layers({"Yes, <i>right</i> now!"}, width, height) == 1);
    CHECK(layers({"- Are you coming?\n- Yes, <i>right now</i>!"}, width, height) == 1);
    CHECK(layers({"The first one", "The second one", "And a third\non two lines"}, width, height) == 1);
  }
}

TEST_CASE("Rendering: a line on a box keeps its atlas while it stays on screen", "[render][srt]") {
  Bench bench(
      "1\n00:00:00,000 --> 00:00:01,000\n- Are you coming?\n- Yes, <i>right</i> now!\n\n"
      "2\n00:00:01,000 --> 00:00:02,000\nAnother line\n",
      Bench::Format::Srt, {.box = true});
  const SubtitleFrame first = bench.render(0.2);
  const SubtitleFrame second = bench.render(0.6);
  REQUIRE(first.atlas != nullptr);
  CHECK(second.atlas == first.atlas);
  CHECK(second.atlas->generation == first.atlas->generation);
  CHECK(second.rects == first.rects);

  const SubtitleFrame other = bench.render(1.5);
  REQUIRE(other.atlas != nullptr);
  CHECK(other.atlas->generation > first.atlas->generation);
  // The same line at another size is another content.
  const SubtitleFrame bigger = bench.render(1.6, kScriptWidth * 2, kScriptHeight * 2);
  CHECK(bigger.atlas->generation > other.atlas->generation);
}

TEST_CASE("Rendering: a text track keeps square letters on a non-square pixel (F32-04)", "[render][srt]") {
  // The same SRT over a 480 × 480 storage, at the same height on screen: an SRT is not written for the
  // storage, its letters do not widen with the 4:3 pixel.
  Bench srt("1\n00:00:00,000 --> 00:00:01,000\nWWWW\n", Bench::Format::Srt);
  const Box square =
      draw(srt.render_on(0.5, {.width = 640, .height = 480, .video_width = 480, .video_height = 480}))
          .covered();
  const Box anamorphic = draw(srt.render_on(0.5, {.width = 640,
                                                  .height = 480,
                                                  .video_width = 480,
                                                  .video_height = 480,
                                                  .sample_aspect = 4.0 / 3.0}))
                             .covered();
  REQUIRE_FALSE(square.empty());
  REQUIRE_FALSE(anamorphic.empty());
  CHECK(std::abs((anamorphic.x1 - anamorphic.x0) - (square.x1 - square.x0)) <= 2);
}

TEST_CASE("Rendering: with black bars, ASS stays on the frame, SRT goes down into the bar", "[render][srt]") {
  // 16:9 on 4:3: 60 lines of bar at the bottom, the image ends at line 420.
  const kirari::subs::RenderTarget target{
      .width = 640, .height = 480, .video_width = 640, .video_height = 360};
  Bench ass(kirari::subs::test::reference_script());
  const Box on_image = draw(ass.render_on(0.5, target)).covered();
  REQUIRE_FALSE(on_image.empty());
  CHECK(on_image.y1 <= 420 - 20 + 4);  // the style's vertical margin above the bottom of the image

  Bench srt("1\n00:00:00,000 --> 00:00:01,000\nBottom\n", Bench::Format::Srt);
  const Box in_band = draw(srt.render_on(0.5, target)).covered();
  REQUIRE_FALSE(in_band.empty());
  CHECK(in_band.y1 > 420);
}

TEST_CASE("Rendering: with the video's own bars trimmed, signs follow the picture, dialogue stays on screen",
          "[render]") {
  // 640×360 with bars of 45 lines, shown without them on 640×270: the scale does not change.
  const kirari::ShownArea area{.top = 0.125, .bottom = 0.875};
  const kirari::subs::RenderTarget whole{
      .width = 640, .height = 360, .video_width = 640, .video_height = 360};
  kirari::subs::RenderTarget trimmed = whole;
  trimmed.height = 270;
  trimmed.shown = area;
  Bench square(kirari::subs::test::square_script());
  const Box before = draw(square.render_on(0.5, whole)).covered();
  const Box after = draw(square.render_on(0.5, trimmed)).covered();
  CHECK(after.x0 == before.x0);
  CHECK(after.x1 == before.x1);
  CHECK(after.y0 == before.y0 - 45);
  CHECK(after.y1 == before.y1 - 45);
  // The dialogue was in the bottom bar.
  Bench dialogue(kirari::subs::test::reference_script());
  CHECK(draw(dialogue.render_on(0.5, whole)).covered().y1 > 315);
  const SubtitleFrame line = dialogue.render_on(0.5, trimmed);
  REQUIRE_FALSE(line.rects.empty());
  const Box box = draw(line).covered();
  CHECK(box.y0 > 135);
  CHECK(box.y1 < 270);
  // Refused: a part that is none.
  trimmed.shown = {.top = 0.6, .bottom = 0.4};
  CHECK_FALSE(
      dialogue.renderer.render(dialogue.track, {.pts_us = 500'000, .target = trimmed}, dialogue.pool));
}

TEST_CASE("Rendering: a window reduced to 0×0 is refused, without computing placement", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const RenderRequest request{.pts_us = 2'500'000,
                              .target = {.width = 0, .height = 0, .video_width = 1920, .video_height = 1080}};
  const auto outcome = bench.renderer.render(bench.track, request, bench.pool);
  REQUIRE_FALSE(outcome);
  CHECK(outcome.error().code == kirari::RefusalCode::FieldOutOfRange);
}

TEST_CASE("Rendering: a screen without an event calls libass only once (P3.39)", "[render]") {
  Bench bench(kirari::subs::test::reference_script());  // nothing after 5 s
  CHECK(bench.render(6.0).rects.empty());
  const std::uint64_t calls = bench.renderer.libass_calls();
  for (int i = 1; i <= 24; ++i) CHECK(bench.render(6.0 + i / 144.0).rects.empty());
  CHECK(bench.renderer.libass_calls() == calls);
  CHECK_FALSE(bench.render(0.5).rects.empty());  // going back renders again
}

TEST_CASE("Rendering: the raise moves bottom dialogue above the bar, not the signs (A24-19)", "[render]") {
  Bench bench(kirari::subs::test::reference_script());
  const float lift = 0.25F;  // a quarter of the height: 90 px out of 360
  // The bottom dialogue rises whole, by about the requested share of the height.
  const Box low = draw(bench.render(0.5)).covered();
  const SubtitleFrame lifted =
      bench.render_on(0.5, {.width = kScriptWidth, .height = kScriptHeight, .line_lift = lift});
  CHECK(lifted.line_lift == lift);
  const Box high = draw(lifted).covered();
  REQUIRE_FALSE(low.empty());
  REQUIRE_FALSE(high.empty());
  CHECK(high.y1 <= kScriptHeight - static_cast<int>(lift * kScriptHeight) + 4);  // above the bar
  CHECK(low.y1 - high.y1 > 60);
  CHECK(low.y1 - low.y0 == high.y1 - high.y0);  // same line, moved as a block
  // The top style, the \pos sign and the \move do not move.
  for (const double at : {1.5, 2.5, 4.5}) {
    const Box plain = draw(bench.render(at)).covered();
    const Box with_lift =
        draw(bench.render_on(at, {.width = kScriptWidth, .height = kScriptHeight, .line_lift = lift}))
            .covered();
    CHECK(plain.y0 == with_lift.y0);
    CHECK(plain.y1 == with_lift.y1);
    CHECK(plain.x0 == with_lift.x0);
  }
  // Out of range: refused, like the font scale.
  bench.recycle();
  const auto refused = bench.renderer.render(
      bench.track,
      RenderRequest{.pts_us = 500'000,
                    .target = {.width = kScriptWidth, .height = kScriptHeight, .line_lift = 0.75F}},
      bench.pool);
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == kirari::RefusalCode::FieldOutOfRange);
}

// Two code points no version of Unicode assigns (Windows carries a font even for cuneiform), on screen for
// two seconds: libass says so for each one at each image.
TEST_CASE("libass: a missing glyph is said once, then counted", "[render][log]") {
  kirari::app::play::test::CapturedLog log;
  {
    Bench bench(
        "[Script Info]\n"
        "PlayResX: 640\n"
        "PlayResY: 360\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, Alignment\n"
        "Style: Default,sans-serif,40,&H00FFFFFF,2\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:00.00,0:00:02.00,Default,,0,0,0,,\U00050000 \U00050001\n");
    for (int image = 0; image < 48; ++image) std::ignore = bench.render(image / 24.0);
  }
  const auto missing = std::ranges::count_if(
      log.lines, [](const std::string& line) { return line.contains("find any fallback with glyph"); });
  CHECK(missing >= 1);
  CHECK(missing <= 2);  // the line, then how many times it came back
  CHECK(log.lines.size() <= 4);
}
