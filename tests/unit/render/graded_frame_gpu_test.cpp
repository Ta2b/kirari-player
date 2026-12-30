// A frame graded before the warp (chain/run/source_grade.h) reaches the screen in PQ: the flash limiter and
// sharpening, which the other path runs before the grade (the screen's own grade, the export), must leave the
// same image on it, and so must its enlargement. Both paths rendered by libplacebo with the shipped LUTs, on
// uniform images and steps.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libplacebo/renderer.h>

#include "grade_chain_support.h"
#include "render/fit_picture.h"
#include "render/flash_dim.h"
#include "render/grade_curve.h"
#include "render/graded_scale.h"
#include "render/sharpen.h"

namespace kirari::render {
namespace {

using namespace gpu_test;
using Pixels = std::vector<std::uint16_t>;
using Hooks = std::vector<const pl_hook*>;

pl_color_space source_space() {
  pl_color_space space{};
  space.primaries = PL_COLOR_PRIM_BT_709;
  space.transfer = PL_COLOR_TRC_BT_1886;
  return space;
}

pl_color_space output_space(double peak) {
  pl_color_space space = pl_color_space_hdr10;
  space.hdr.max_luma = static_cast<float>(peak);
  space.hdr.max_cll = static_cast<float>(peak);
  return space;
}

Pixels pass(Gpu& gpu, const Pixels& pixels, const pl_color_space& from, const pl_color_space& to,
            const Hooks& hooks, int side = kSide) {
  const pl_gpu g = gpu.vk->gpu;
  pl_tex_params tex{};
  tex.w = kSide;
  tex.h = kSide;
  tex.format = pl_find_named_fmt(g, "rgba16");
  tex.sampleable = true;
  tex.host_writable = true;
  tex.initial_data = pixels.data();
  pl_tex in = pl_tex_create(g, &tex);
  tex.w = side;
  tex.h = side;
  tex.initial_data = nullptr;
  tex.sampleable = false;
  tex.host_writable = false;
  tex.renderable = true;
  tex.host_readable = true;
  pl_tex out = pl_tex_create(g, &tex);
  REQUIRE(in != nullptr);
  REQUIRE(out != nullptr);
  pl_render_params render = pl_render_default_params;
  render.dither_params = nullptr;
  render.peak_detect_params = nullptr;
  render.hooks = hooks.data();
  render.num_hooks = static_cast<int>(hooks.size());
  pl_frame image = frame_of(in, true);
  image.color = from;
  pl_frame target = frame_of(out, true);
  target.color = to;
  target.crop = {0, 0, static_cast<float>(side), static_cast<float>(side)};
  REQUIRE(pl_render_image(gpu.renderer, &image, &target, &render));
  CHECK(pl_renderer_get_errors(gpu.renderer).errors == PL_RENDER_ERR_NONE);
  Pixels result(static_cast<std::size_t>(side) * static_cast<std::size_t>(side) * 4);
  pl_tex_transfer_params download{};
  download.tex = out;
  download.ptr = result.data();
  REQUIRE(pl_tex_download(g, &download));
  pl_tex_destroy(g, &in);
  pl_tex_destroy(g, &out);
  return result;
}

// `left` then `right`, 8-bit codes, split in the middle of each row.
Pixels step(const Rgb& left, const Rgb& right) {
  Pixels pixels(static_cast<std::size_t>(kSide) * kSide * 4, 65535);
  for (std::size_t i = 0; i < pixels.size(); ++i) {
    if (i % 4 == 3) continue;
    const Rgb& side = (i / 4) % kSide < kSide / 2 ? left : right;
    pixels[i] = static_cast<std::uint16_t>(std::lround(side.at(i % 4) / 255.0 * 65535.0));
  }
  return pixels;
}
Pixels flat(const Rgb& color) {
  return step(color, color);
}
Rgb gray(double code) {
  return {code, code, code};
}
// The 8-bit code of a gray of `nits`, the source's white at 203.
Rgb gray_of(double nits) {
  return gray(255.0 * std::pow(nits / 203.0, 1.0 / 2.4));
}

// The nits of the pixel `x` of the middle row, in an image of `side` pixels.
Rgb nits_at(const Pixels& pixels, int x, int side = kSide) {
  const std::size_t at = (static_cast<std::size_t>(side / 2 * side) + static_cast<std::size_t>(x)) * 4;
  return {pq_to_nits(pixels[at] / 65535.0), pq_to_nits(pixels[at + 1] / 65535.0),
          pq_to_nits(pixels[at + 2] / 65535.0)};
}
double light(const Rgb& nits) {
  return 0.2627 * nits[0] + 0.6780 * nits[1] + 0.0593 * nits[2];
}

// The grade as the player sets it on an HDR10 output, "Surface white" at `white` % of the peak.
struct Output {
  Gpu& gpu;
  Pile pile{0, 0, true};
  pl_color_space space;
  GradeParams params;
  Output(Gpu& on, double peak, double white, double reference = 203.0) : gpu(on), space(output_space(peak)) {
    REQUIRE(gpu.grade->set_looks(pile.luts));
    gpu.grade->set_kwin_match(Grade::KwinMatch{.reference = reference, .peak = peak});
    params = player_params(peak);
    params.look_mixes = pile.mixes;
    params.white_level = white / 100.0;
    params.an_gamut = 1.0;
    params.an_vivid = true;
    gpu.grade->set_params(params);
  }
  // The screen's own order: the hook on the source, then the grade.
  Pixels before_grade(const Pixels& source, const pl_hook* hook, int side = kSide) const {
    Hooks hooks;
    if (hook != nullptr) hooks.push_back(hook);
    const auto grade = gpu.grade->hooks();
    hooks.insert(hooks.end(), grade.begin(), grade.end());
    return pass(gpu, source, source_space(), space, hooks, side);
  }
  // The frame graded before the warp, then the screen's hook.
  Pixels after_grade(const Pixels& source, const pl_hook* hook, int side = kSide) const {
    return pass(gpu, before_grade(source, nullptr), space, space, {hook}, side);
  }
};

}  // namespace

// The CPU model of the grade on grays (grade_neutral) that the curve samples, against the shaders.
TEST_CASE("grade curve: the PQ codes the grade gives grays, whatever its settings", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const auto check = [&](const Output& output, const GradeParams& params) {
    gpu.grade->set_params(params);
    const std::optional<GradeCurve>& curve = gpu.grade->curve();
    REQUIRE(curve);
    for (std::size_t point = 0; point < 11; ++point) {  // up to the source's white
      const double code = 255.0 * std::pow(static_cast<double>(point) * GradeCurve::kStep, 2.2 / 2.4);
      const double shown = nits_to_pq(nits_at(output.before_grade(flat(gray(code)), nullptr), kSide / 2)[1]);
      CAPTURE(point, params.white_level, params.shadows, params.an_punch, params.black_hi);
      CHECK(curve->codes.at(point) == Catch::Approx(shown).margin(0.006));
    }
    CHECK(std::ranges::is_sorted(curve->codes, std::ranges::less_equal{}));  // strictly increasing
    CHECK(curve->codes.back() == 1.0F);
  };
  const Output plain(gpu, kPeak, 40.0);
  check(plain, plain.params);
  GradeParams params = plain.params;
  params.shadows = 0.7;
  params.fs_series = 60.0;
  params.an_punch = 0.6;
  params.black_lo = 0.05;
  params.black_hi = 0.6;
  check(plain, params);
  params = plain.params;
  params.adapt = 0.0;
  params.paper = 203.0;
  params.an_punch = -0.5;
  check(plain, params);
  const Output dim(gpu, 400.0, 100.0, 300.0);  // KDE's white at 300 nits, whites clipped at the peak
  check(dim, dim.params);
  gpu.grade->set_kwin_match(std::nullopt);  // the compression skipped
  check(dim, dim.params);
  // An SDR output: no curve.
  params = plain.params;
  sdr_tonemap(params);
  gpu.grade->set_params(params);
  CHECK_FALSE(gpu.grade->curve());
}

// The limiter leaves 10 nits of the source between the frames of a flash, which the grade stretches.
TEST_CASE("flashes: what the limiter leaves is not stretched over FlashGuard's step by the grade",
          "[render][flash]") {
  const Pile pile(0, 0, true);
  for (const double peak : {400.0, 1000.0, 2500.0}) {
    for (const double white : {0.2, 0.4, 1.0}) {
      GradeParams params = player_params(peak);
      params.look_mixes = pile.mixes;
      params.white_level = white;
      params.an_vivid = true;
      const GradeCurve curve = grade_curve(params, pile.luts, output_tune(params, pile.luts, 203.0, peak));
      CAPTURE(peak, white);
      CHECK(graded_flash_gain(1.0F, curve, {}) == 1.0F);
      // A dark frame under 160 nits and a bright one 10 nits above once dimmed, by the gain of the scene.
      for (const double low : {0.0, 40.0, 100.0, 160.0}) {
        const double high_gain = (0.2 * low + 10.0) / 203.0;
        const double low_shown =
            graded_nits(curve, low * static_cast<double>(graded_flash_gain(0.2F, curve, {})));
        const double high_shown = graded_nits(
            curve, 203.0 * static_cast<double>(graded_flash_gain(static_cast<float>(high_gain), curve, {})));
        CAPTURE(low, low_shown, high_shown);
        CHECK(high_shown - low_shown < 14.1);
      }
      float before = 0.0F;
      for (float gain = 0.02F; gain < 1.0F; gain += 0.02F) {
        const float now = graded_flash_gain(gain, curve, {});
        CAPTURE(gain, now);
        CHECK(now > before);
        CHECK(now <= gain);
        before = now;
      }
    }
  }
}

TEST_CASE("frame graded before the warp: what is left of a flash is what the limiter leaves of its source",
          "[render][gpu][flash]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  FlashDimHook dim;
  // The gains FlashDimmer gives these flashes (media/flash_dimmer.h): the scene's, then the frame's cap.
  struct Flash {
    Rgb low;
    Rgb high;
    float low_gain;
    float high_gain;
    bool colored = false;
  };
  const std::array flashes{Flash{gray(0.0), gray(255.0), 0.2F, 0.0493F},
                           Flash{gray_of(10.0), gray_of(120.0), 0.2F, 0.1F},
                           Flash{gray_of(40.0), gray_of(160.0), 0.2F, 0.1125F},
                           Flash{gray(0.0), Rgb{255.0, 32.0, 32.0}, 0.2F, 0.2F, true},
                           Flash{gray(0.0), Rgb{120.0, 180.0, 255.0}, 0.2F, 0.1181F, true}};
  for (const double peak : {600.0, 1000.0, 2500.0}) {
    for (const double white : {40.0, 70.0}) {
      const Output output(gpu, peak, white);
      const std::optional<GradeCurve>& curve = gpu.grade->curve();
      REQUIRE(curve);
      for (const Flash& flash : flashes) {
        std::array<double, 2> source_first{};
        std::array<double, 2> graded_first{};
        for (std::size_t i = 0; i < 2; ++i) {
          const Pixels source = flat(i == 0 ? flash.low : flash.high);
          const float gain = graded_flash_gain(i == 0 ? flash.low_gain : flash.high_gain, *curve, {});
          source_first.at(i) = light(nits_at(output.before_grade(source, dim.hook_for(gain)), kSide / 2));
          graded_first.at(i) =
              light(nits_at(output.after_grade(source, dim.hook_for(gain, curve)), kSide / 2));
        }
        CAPTURE(peak, white, flash.high, source_first, graded_first);
        CHECK(graded_first[0] == Catch::Approx(source_first[0]).margin(1.5));
        // The grade lifts a vivid color above the grays of its curve: 14.0 nits for 12.3 at most.
        CHECK(graded_first[1] <= source_first[1] + (flash.colored ? 2.0 : 1.5));
        if (flash.colored) continue;
        CHECK(graded_first[1] == Catch::Approx(source_first[1]).margin(1.5));
        CHECK(graded_first[1] - graded_first[0] <= 14.0);  // FlashGuard's step (media/flash_guard.h)
      }
    }
  }
}

TEST_CASE("frame graded before the warp: sharpened with the fringe its source gets",
          "[render][gpu][sharpen]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  auto sharpen = Sharpen::create(gpu.vk->gpu);
  REQUIRE(sharpen);
  const Output output(gpu, kPeak, 40.0);
  constexpr int kEdge = kSide / 2;
  struct Edge {
    Rgb dark;
    Rgb bright;
    bool vivid = false;
  };
  const std::array edges{Edge{gray(40.0), gray(235.0)},
                         Edge{gray(40.0), gray(200.0)},
                         Edge{gray(20.0), gray(128.0)},
                         Edge{gray(128.0), gray(180.0)},
                         Edge{gray(180.0), gray(235.0)},
                         Edge{gray(24.0), Rgb{235.0, 190.0, 160.0}},
                         Edge{gray(24.0), Rgb{70.0, 120.0, 220.0}, true}};
  for (const Edge& edge : edges) {
    const Pixels source = step(edge.dark, edge.bright);
    const double plain = light(nits_at(output.before_grade(source, nullptr), kEdge + 40));
    for (const double strength : {0.25, 0.5, 1.0}) {
      sharpen->set_strength(strength);
      const Pixels wanted = output.before_grade(source, sharpen->hook_for(true));
      const Pixels shown = output.after_grade(source, sharpen->hook_for_graded(*gpu.grade->curve()));
      const double wanted_fringe = light(nits_at(wanted, kEdge)) / plain - 1.0;
      const double fringe = light(nits_at(shown, kEdge)) / plain - 1.0;
      CAPTURE(edge.dark, edge.bright, strength, plain, wanted_fringe, fringe);
      CHECK(fringe <= wanted_fringe + (edge.vivid ? 0.12 : 0.10));
      // A vivid color, whose channels the stack mixes, only gets a part of it.
      CHECK(fringe >= (edge.vivid ? 0.5 * wanted_fringe : wanted_fringe - 0.10));
      // The dark side: as deep, in nits.
      CHECK(light(nits_at(shown, kEdge - 1)) ==
            Catch::Approx(light(nits_at(wanted, kEdge - 1))).margin(0.05 * plain));
      // Flat areas do not move.
      CHECK(light(nits_at(shown, kEdge + 40)) == Catch::Approx(plain).epsilon(0.01));
    }
  }
}

namespace {

struct Range {
  double darkest = 1e9;
  double brightest = 0.0;
};
// The light on either side of the middle of an image of `side` pixels, where the filter's ringing is.
Range around_middle(const Pixels& pixels, int side) {
  Range range;
  for (int x = side / 2 - 12; x < side / 2 + 12; ++x) {
    const double nits = light(nits_at(pixels, x, side));
    range.darkest = std::min(range.darkest, nits);
    range.brightest = std::max(range.brightest, nits);
  }
  return range;
}

}  // namespace

TEST_CASE("frame graded before the warp: enlarged with the edges its source gets", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  GradedScaleHook scale;
  const Output output(gpu, kPeak, 40.0);
  struct Edge {
    Rgb dark;
    Rgb bright;
    bool vivid = false;
  };
  const std::array edges{Edge{gray(40.0), gray(235.0)},
                         Edge{gray(16.0), gray(200.0)},
                         Edge{gray(128.0), gray(180.0)},
                         Edge{gray(200.0), gray(255.0)},
                         Edge{gray(24.0), Rgb{235.0, 190.0, 160.0}},
                         Edge{gray(24.0), Rgb{70.0, 120.0, 220.0}, true}};
  for (const int side : {kSide * 4 / 3, kSide * 3 / 2, kSide * 2}) {
    for (const Edge& edge : edges) {
      const Pixels source = step(edge.dark, edge.bright);
      const Pixels wanted = output.before_grade(source, nullptr, side);
      const Pixels shown = output.after_grade(source, scale.hook_for(*gpu.grade->curve()), side);
      const Range want = around_middle(wanted, side);
      const Range got = around_middle(shown, side);
      const double flat_nits = light(nits_at(wanted, side - side / 8, side));
      CAPTURE(side, edge.dark, edge.bright, flat_nits, want.darkest, want.brightest, got.darkest,
              got.brightest);
      // A vivid color, whose channels the stack mixes, comes out a little under.
      CHECK(got.brightest == Catch::Approx(want.brightest).epsilon(edge.vivid ? 0.07 : 0.04));
      CHECK(got.darkest == Catch::Approx(want.darkest).margin(0.02 * flat_nits));
      // As sharp: the pixels of the edge itself, in PQ codes. The hollow before a vivid color is a tinted
      // night on one side and a gray one on the other, under 0.05 nit.
      for (int x = side / 2 - 3; x < side / 2 + 3; ++x) {
        CHECK(nits_to_pq(light(nits_at(shown, x, side))) ==
              Catch::Approx(nits_to_pq(light(nits_at(wanted, x, side)))).margin(edge.vivid ? 0.035 : 0.03));
      }
      // Flat areas do not move.
      CHECK(light(nits_at(shown, side - side / 8, side)) == Catch::Approx(flat_nits).epsilon(0.01));
    }
  }
}

// Emitters are graded above the source's white, where the curve of grays rises to the end of PQ in one
// segment: read through it, the ringing of a 900-nit lamp went up to 6,100 nits.
TEST_CASE("frame graded before the warp: an emitter enlarged keeps to its light", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  GradedScaleHook scale;
  const Output output(gpu, kPeak, 40.0);
  constexpr int kLarge = kSide * 3 / 2;
  const auto pq_gray = [](double nits) { return gray(255.0 * nits_to_pq(nits)); };
  for (const double around : {2.0, 100.0, 400.0}) {
    const Pixels graded = step(pq_gray(around), pq_gray(900.0));
    const Pixels shown =
        pass(gpu, graded, output.space, output.space, {scale.hook_for(*gpu.grade->curve())}, kLarge);
    CAPTURE(around);
    CHECK(around_middle(shown, kLarge).brightest <= 1.15 * 900.0);
    CHECK(nits_at(shown, kLarge - 40, kLarge)[1] == Catch::Approx(900.0).epsilon(0.01));
    CHECK(nits_at(shown, 40, kLarge)[1] == Catch::Approx(around).epsilon(0.02));
  }
}

TEST_CASE("A picture shown at its own size is put on whole points", "[render]") {
  using kirari::render::fit_picture;
  const auto same = [](const pl_rect2df& a, const pl_rect2df& b) { return pl_rect2d_eq(a, b); };
  const pl_rect2df output{0.0F, 0.0F, 1280.0F, 720.0F};
  // Its black bars trimmed, whatever the ratio of 1280 to 532 rounds to; an odd rest, half a point.
  CHECK(same(fit_picture({0.0F, 94.0F, 1280.0F, 626.0F}, output, 1.0F), {0.0F, 94.0F, 1280.0F, 626.0F}));
  CHECK(same(fit_picture({0.0F, 0.0F, 1280.0F, 533.0F}, output, 1.0F), {0.0F, 94.0F, 1280.0F, 627.0F}));
  // Enlarged: libplacebo's own place.
  pl_rect2df large{0.0F, 0.0F, 1720.0F, 720.0F};
  const pl_rect2df image{0.0F, 94.0F, 1280.0F, 626.0F};
  const pl_rect2df placed = fit_picture(image, large, 1.0F);
  pl_rect2df_aspect_set(&large, pl_rect2df_aspect(&image), 0.0F);
  CHECK(same(placed, large));
}

TEST_CASE("graded frame: enlarged only when neither side is reduced", "[render]") {
  const pl_rect2df image{0.0F, 0.0F, 1920.0F, 1080.0F};
  CHECK(enlarged(image, {0.0F, 0.0F, 2560.0F, 1440.0F}));
  CHECK(enlarged(image, {320.0F, 0.0F, 2240.0F, 1440.0F}));  // one side alone: anamorphic
  CHECK_FALSE(enlarged(image, {0.0F, 0.0F, 1920.0F, 1080.0F}));
  CHECK_FALSE(enlarged(image, {0.0F, 0.2F, 1920.0F, 1080.4F}));  // drawn on whole points
  CHECK_FALSE(enlarged(image, {0.0F, 0.0F, 1280.0F, 720.0F}));
  CHECK_FALSE(enlarged(image, {0.0F, 0.0F, 2560.0F, 720.0F}));
}

}  // namespace kirari::render
