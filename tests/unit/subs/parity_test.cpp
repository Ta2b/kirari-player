// Parity with libass: the SubtitleFrame (atlas, rectangles, colors) drawn as render will draw it must give
// exactly the image that libass's ASS_Image list gives when composed directly, on a second renderer set the
// same way.
#include <cstdint>
#include <memory>
#include <variant>
#include <vector>

#include <ass/ass.h>
#include <catch2/catch_test_macros.hpp>

#include "subs/ass_library.h"
#include "subs/atlas_pool.h"
#include "subs/subtitle_renderer.h"
#include "subs/subtitle_track.h"
#include "subs/timebase.h"
#include "support.h"

using kirari::subs::RenderRequest;
using kirari::subs::RenderTarget;
using kirari::subs::SubtitleAtlas;
using kirari::subs::SubtitleFrame;
using kirari::subs::test::Canvas;

namespace {

struct RendererFree {
  void operator()(ASS_Renderer* renderer) const { ass_renderer_done(renderer); }
};

// Reference libass renderer, set like SubtitleRenderer with its default options.
std::unique_ptr<ASS_Renderer, RendererFree> reference_renderer(ASS_Library* library,
                                                               const RenderTarget& target) {
  std::unique_ptr<ASS_Renderer, RendererFree> renderer(ass_renderer_init(library));
  REQUIRE(renderer != nullptr);
  ass_set_fonts(renderer.get(), nullptr, "sans-serif", ASS_FONTPROVIDER_AUTODETECT, nullptr, 1);
  ass_set_frame_size(renderer.get(), target.width, target.height);
  const bool video_known = target.video_width != 0;
  ass_set_storage_size(renderer.get(), video_known ? target.video_width : target.width,
                       video_known ? target.video_height : target.height);
  return renderer;
}

// libass's list composed on a black background, with the same operations as test::draw.
Canvas compose(const ASS_Image* images, int width, int height) {
  Canvas canvas{.width = width, .height = height, .opacity = {}, .rgb = {}};
  const auto pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  canvas.opacity.assign(pixels, 0.0F);
  canvas.rgb.assign(pixels, {0.0F, 0.0F, 0.0F});
  for (const ASS_Image* image = images; image != nullptr; image = image->next) {
    const std::array<float, 3> color{static_cast<float>(image->color >> 24) / 255.0F,
                                     static_cast<float>((image->color >> 16) & 0xFFU) / 255.0F,
                                     static_cast<float>((image->color >> 8) & 0xFFU) / 255.0F};
    const auto alpha = static_cast<float>(255U - (image->color & 0xFFU));
    for (int y = 0; y < image->h; ++y) {
      for (int x = 0; x < image->w; ++x) {
        const auto at = static_cast<std::size_t>(image->dst_y + y) * static_cast<std::size_t>(width) +
                        static_cast<std::size_t>(image->dst_x + x);
        const auto source = static_cast<std::size_t>(y) * static_cast<std::size_t>(image->stride) +
                            static_cast<std::size_t>(x);
        const float o = (static_cast<float>(image->bitmap[source]) / 255.0F) * (alpha / 255.0F);
        canvas.opacity[at] += o * (1.0F - canvas.opacity[at]);
        for (std::size_t c = 0; c < 3; ++c) canvas.rgb[at][c] = canvas.rgb[at][c] * (1.0F - o) + color[c] * o;
      }
    }
  }
  return canvas;
}

void check_same(const Canvas& ours, const Canvas& reference) {
  REQUIRE(ours.width == reference.width);
  REQUIRE(ours.height == reference.height);
  std::size_t differing = 0;
  for (std::size_t i = 0; i < ours.opacity.size(); ++i) {
    if (ours.opacity[i] != reference.opacity[i] || ours.rgb[i] != reference.rgb[i]) ++differing;
  }
  CHECK(differing == 0);
}

struct Parity {
  kirari::subs::AssLibrary library = kirari::subs::AssLibrary::create().value();
  kirari::subs::SubtitleTrack track =
      kirari::subs::SubtitleTrack::from_ass(library, kirari::subs::test::reference_script()).value();
  std::vector<std::unique_ptr<SubtitleAtlas>> returned;
  kirari::subs::AtlasPool pool{
      [this](std::unique_ptr<SubtitleAtlas> atlas) { returned.push_back(std::move(atlas)); }};
  kirari::subs::SubtitleRenderer renderer = kirari::subs::SubtitleRenderer::create(library, {}).value();

  // Compares our image and libass's at this pts; returns our image.
  SubtitleFrame check(double seconds, const RenderTarget& target) {
    for (auto& atlas : returned) pool.give_back(std::move(atlas));
    returned.clear();
    const RenderRequest request{
        .pts_us = static_cast<std::int64_t>(seconds * 1e6), .epoch = 0, .target = target};
    auto outcome = renderer.render(track, request, pool);
    REQUIRE(outcome);
    REQUIRE(std::holds_alternative<SubtitleFrame>(*outcome));
    SubtitleFrame frame = std::get<SubtitleFrame>(std::move(*outcome));

    auto reference = reference_renderer(library.get(), target);
    const ASS_Image* images =
        ass_render_frame(reference.get(), track.get(), kirari::subs::to_ms(request.pts_us), nullptr);
    check_same(kirari::subs::test::draw(frame), compose(images, target.width, target.height));
    return frame;
  }
};

}  // namespace

TEST_CASE("libass parity: each event of the reference script, pixel for pixel", "[parity]") {
  Parity parity;
  const RenderTarget target{.width = kirari::subs::test::kScriptWidth,
                            .height = kirari::subs::test::kScriptHeight};
  for (const double seconds : {0.5, 1.5, 2.5, 3.5, 4.1, 4.5, 4.9}) {
    INFO("pts " << seconds << " s");
    const SubtitleFrame frame = parity.check(seconds, target);
    kirari::subs::test::check_atlas(frame);
  }
}

TEST_CASE("libass parity: enlarged output, smaller source video, change of target", "[parity]") {
  Parity parity;
  const RenderTarget small{.width = 640, .height = 360, .video_width = 640, .video_height = 360};
  const RenderTarget large{.width = 1920, .height = 1080, .video_width = 640, .video_height = 360};
  const SubtitleFrame before = parity.check(0.5, small);
  const SubtitleFrame after = parity.check(0.5, large);  // same pts, same renderer, another target
  REQUIRE(before.atlas != nullptr);
  REQUIRE(after.atlas != nullptr);
  CHECK(after.atlas->generation > before.atlas->generation);
  CHECK(after.width == 1920);
  parity.check(4.5, large);  // \move at the new scale
}

namespace {

// The canvases of one script rendered at these instants by a renderer with `threads` libass threads.
std::vector<Canvas> rendered(kirari::subs::AssLibrary& library, const kirari::subs::SubtitleTrack& track,
                             int threads, const RenderTarget& target, const std::vector<double>& instants) {
  std::vector<std::unique_ptr<SubtitleAtlas>> returned;
  kirari::subs::AtlasPool pool{
      [&](std::unique_ptr<SubtitleAtlas> atlas) { returned.push_back(std::move(atlas)); }};
  auto renderer = kirari::subs::SubtitleRenderer::create(library, {.render_threads = threads});
  REQUIRE(renderer);
  std::vector<Canvas> out;
  for (const double seconds : instants) {
    for (auto& atlas : returned) pool.give_back(std::move(atlas));
    returned.clear();
    const RenderRequest request{
        .pts_us = static_cast<std::int64_t>(seconds * 1e6), .epoch = 0, .target = target};
    auto outcome = renderer->render(track, request, pool);
    REQUIRE(outcome);
    REQUIRE(std::holds_alternative<SubtitleFrame>(*outcome));
    out.push_back(kirari::subs::test::draw(std::get<SubtitleFrame>(*outcome)));
  }
  return out;
}

}  // namespace

// The player renders with four libass threads (pipeline.h), through the multithreaded-rendering patch
// (ports/libass): its output must be the single thread's, bit for bit, on the reference script and on a
// script of 200 simultaneous lines (blur, edge blur, drawings, karaoke) that spreads over the threads.
TEST_CASE("libass parity: four render threads give the single thread's image, bit for bit", "[parity]") {
  auto library = kirari::subs::AssLibrary::create().value();
  const RenderTarget target{.width = 1280, .height = 720, .video_width = 640, .video_height = 360};
  const auto reference =
      kirari::subs::SubtitleTrack::from_ass(library, kirari::subs::test::reference_script()).value();
  const std::vector<double> lines{0.5, 1.5, 2.5, 3.5, 4.5};
  const auto one = rendered(library, reference, 1, target, lines);
  const auto four = rendered(library, reference, 4, target, lines);
  REQUIRE(one.size() == four.size());
  for (std::size_t i = 0; i < one.size(); ++i) {
    INFO("reference script, pts " << lines[i] << " s");
    check_same(four[i], one[i]);
  }

  const auto busy =
      kirari::subs::SubtitleTrack::from_ass(library, kirari::subs::test::busy_script(200)).value();
  const std::vector<double> instants{0.0, 0.25, 0.6, 1.0, 1.4, 1.9};
  const auto busy_one = rendered(library, busy, 1, target, instants);
  // Twice with four threads: a race shows as a difference from one run to the next as well.
  for (int run = 0; run < 2; ++run) {
    const auto busy_four = rendered(library, busy, 4, target, instants);
    REQUIRE(busy_four.size() == busy_one.size());
    for (std::size_t i = 0; i < busy_one.size(); ++i) {
      INFO("busy script, run " << run << ", pts " << instants[i] << " s");
      CHECK(busy_one[i].covered().x1 > 0);  // something is drawn
      check_same(busy_four[i], busy_one[i]);
    }
  }
}
