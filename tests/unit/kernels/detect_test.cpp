#include "kernels/ref/detect.h"

#include <cmath>
#include <cstdint>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "kernels/ref/color.h"
#include "kernels/spec.h"

using namespace kirari::kernels;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

namespace {

constexpr Coefficients bt709 = coefficients(Matrix::Bt709);

}  // namespace

TEST_CASE("scene cut: normalization by the format's peak", "[detect]") {
  CHECK(scene_norm(Format::Nv12) == 1.0F / 255.0F);
  CHECK(scene_norm(Format::P010) == 1.0F / 65472.0F);
  CHECK(scene_norm(Format::Yuv444p16) == 1.0F / 65535.0F);
  CHECK(scene_norm(Format::Yuv420p10) == 1.0F / 1023.0F);
}

TEST_CASE("held drawings: a far-off blink is not a held drawing (P3.23)", "[detect]") {
  // A 3 × 2 pixel eye that closes (40 levels): 240 / 1024 = 0.23 level at 32 × 32, wrongly held; 240 / 256 =
  // 0.94 at 16 × 16, above the threshold.
  const int w = 1920;
  const int h = 1080;
  const RgbImage a(w, h, 120.0F / 255.0F);
  RgbImage b = a;
  for (PlaneF& plane : b.planes) {
    for (int y = 500; y < 502; ++y)
      for (int x = 900; x < 903; ++x) plane.at(x, y) = 160.0F / 255.0F;
  }
  const auto m = ref::pair_scores(a, b, 255.0F, rife_geometry(w, h), bt709.kr, bt709.kb);
  REQUIRE(m);
  CHECK_FALSE(is_held(m->worst_block));
}

TEST_CASE("pair measurement: the source's range sets the levels (C50-01)", "[detect]") {
  // Two gray flat areas that jump, like a cut: the YUV contract and the player's measurement on
  // the ingested RGB must agree in both ranges. With 219 in full range, the score came out 14.1 % too low.
  const int w = 256;
  const int h = 128;
  const RifeGeometry g = rife_geometry(w, h);
  const YuvImage a(Format::Nv12, w, h, 60, 128, 128);
  const YuvImage b(Format::Nv12, w, h, 110, 128, 128);
  // The YUV contract of spec/detect.h on these lumas: |110 − 60| × scene_norm(NV12), over every pixel.
  const double contract = 50.0 * double{scene_norm(Format::Nv12)};
  for (const Range range : {Range::Limited, Range::Full}) {
    INFO("range " << (range == Range::Full ? "full" : "limited"));
    const ref::ColorSpec color{.matrix = Matrix::Bt709, .range = range, .siting = Siting::Left};
    const auto ra = ref::yuv_to_rgb(a, color);
    const auto rb = ref::yuv_to_rgb(b, color);
    REQUIRE(ra);
    REQUIRE(rb);
    // The ingested RGB keeps the range's scale: in limited, 1.0 = 219 steps; in full, 255.
    const auto measure = ref::pair_scores(*ra, *rb, pair_levels(range), g, bt709.kr, bt709.kb);
    REQUIRE(measure);
    CHECK_THAT(measure->scene_score, WithinRel(contract, tolerance::kSceneScoreRelative));
    CHECK(is_scene_cut(measure->scene_score) == is_scene_cut(contract));
  }
  // The former measurement (219 everywhere) deviated in full range: the test above would see it.
  const ref::ColorSpec full{.matrix = Matrix::Bt709, .range = Range::Full, .siting = Siting::Left};
  const auto fa = ref::yuv_to_rgb(a, full);
  const auto fb = ref::yuv_to_rgb(b, full);
  REQUIRE(fa);
  REQUIRE(fb);
  const auto wrong = ref::pair_scores(*fa, *fb, 219.0F, g, bt709.kr, bt709.kb);
  REQUIRE(wrong);
  CHECK(std::fabs(wrong->scene_score - contract) > 0.1 * contract);
}

TEST_CASE("pair measurement: blocks, worst block and refusals", "[detect]") {
  const int w = 100;
  const int h = 70;
  const RifeGeometry g = rife_geometry(w, h);
  RgbImage a(w, h, 0.25F);
  RgbImage b = a;
  for (int y = 64; y < h; ++y) b.planes[1].at(w - 1, y) += 0.5F;  // an edge block, truncated to 4 × 6
  const auto m = ref::pair_scores(a, b, 255.0F, g, bt709.kr, bt709.kb);
  REQUIRE(m);
  REQUIRE(m->block_sums.size() == 7U * 5U);
  CHECK(m->block_sums.back() > 0.0);
  const float want_mean = 0.7152F * 0.5F * 6.0F / 24.0F;  // 6 pixels out of the 24 of the truncated block
  CHECK(m->worst_block == static_cast<std::uint32_t>(want_mean * 255.0F * 256.0F));
  CHECK(ref::pair_scores(a, a, 255.0F, g, bt709.kr, bt709.kb)->total == 0.0);
  CHECK(ref::pair_scores(a, RgbImage(w - 2, h, 0.0F), 255.0F, g, bt709.kr, bt709.kb).error().code ==
        ErrorCode::SizeMismatch);
  CHECK(ref::pair_scores(a, b, 0.0F, g, bt709.kr, bt709.kb).error().code == ErrorCode::ParameterOutOfRange);
}
