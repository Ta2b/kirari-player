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

// The first n pixels of block (bx, by) of b differ from a by delta.
void touch_block(PlaneU16& b, int bx, int by, int n, int delta) {
  for (int i = 0; i < n; ++i) {
    const int x = bx * kHeldBlock + i % kHeldBlock;
    const int y = by * kHeldBlock + i / kHeldBlock;
    b.at(x, y) = static_cast<std::uint16_t>(b.at(x, y) + delta);
  }
}

}  // namespace

TEST_CASE("scene cut: normalization by the format's peak", "[detect]") {
  CHECK(scene_norm(Format::Nv12) == 1.0F / 255.0F);
  CHECK(scene_norm(Format::P010) == 1.0F / 65472.0F);
  CHECK(scene_norm(Format::Yuv444p16) == 1.0F / 65535.0F);
  CHECK(scene_norm(Format::Yuv420p10) == 1.0F / 1023.0F);
}

TEST_CASE("scene cut: sum computed by hand", "[detect][parity]") {
  // 4 × 2: six identical pixels, two that differ by 51 and 102 8-bit levels.
  PlaneU16 a(4, 2, 100);
  PlaneU16 b(4, 2, 100);
  b.at(1, 0) = 151;
  b.at(3, 1) = 202;
  const auto sum = ref::scene_diff_sum(a, b, Format::Nv12);
  REQUIRE(sum);
  CHECK_THAT(*sum, WithinAbs(51.0 / 255.0 + 102.0 / 255.0, 1e-7));
  // P010: same deviations in shifted 10 bits, peak 65472.
  PlaneU16 pa(4, 2, 100 * 64);
  PlaneU16 pb(4, 2, 100 * 64);
  pb.at(0, 0) = 300 * 64;
  const auto psum = ref::scene_diff_sum(pa, pb, Format::P010);
  REQUIRE(psum);
  CHECK_THAT(*psum, WithinRel(200.0 * 64.0 / 65472.0, 1e-6));
}

TEST_CASE("scene cut: the score divides by the source's area (Q6)", "[detect]") {
  // 1280 × 720: a uniform deviation of 30 levels gives 30 / 255 = 0.1176, under the threshold; 31 levels give
  // 0.1216, above. The padded area (1280 × 768) no longer enters the score.
  const RifeGeometry g = rife_geometry(1280, 720);
  const PlaneU16 a(1280, 720, 16);
  const auto score30 = ref::scene_score(a, PlaneU16(1280, 720, 46), Format::Nv12, g);
  const auto score31 = ref::scene_score(a, PlaneU16(1280, 720, 47), Format::Nv12, g);
  REQUIRE(score30);
  REQUIRE(score31);
  CHECK_THAT(*score30, WithinRel(30.0 / 255.0, tolerance::kSceneScoreRelative));
  CHECK_FALSE(is_scene_cut(*score30));
  CHECK(is_scene_cut(*score31));
  CHECK_FALSE(is_scene_cut(kSceneCutThreshold));  // strictly above
  CHECK(is_scene_cut(0.1191001));
  // 1080p keeps the former cut: 0.120 over the padded area 1920 × 1088.
  CHECK_THAT(kSceneCutThreshold, WithinRel(0.120 * 1080.0 / 1088.0, 1e-3));
  const PlaneU16 small(640, 360, 0);
  CHECK(ref::scene_score(small, small, Format::Nv12, g).error().code == ErrorCode::SizeMismatch);
}

TEST_CASE("held drawings: worst 16 × 16 block computed by hand", "[detect][parity]") {
  PlaneU16 a(64, 64, 80);
  PlaneU16 b = a;
  // Block (1, 0): 175 pixels out of 256 at one level → 175 × 256 / 256 = 175 (0.68 level).
  touch_block(b, 1, 0, 175, 1);
  // Block (0, 1): 25 pixels at 3 levels → 75 × 256 / 256 = 75.
  touch_block(b, 0, 1, 25, 3);
  const auto worst = ref::block_diff_max(a, b, Format::Nv12);
  REQUIRE(worst);
  CHECK(*worst == 175);
  CHECK(is_held(*worst));                         // 17500 ≤ 70 × 256 = 17920
  CHECK_FALSE(is_held(*worst, kHeldNoiseFloor));  // the 0.40 threshold would take it for motion
  // 180 pixels: 180, just above 0.70 level.
  touch_block(b, 1, 1, 180, 1);
  const auto moved = ref::block_diff_max(a, b, Format::Nv12);
  REQUIRE(moved);
  CHECK(*moved == 180);
  CHECK_FALSE(is_held(*moved));
}

TEST_CASE("held drawings: same scale in 8, 10 and 16 bits", "[detect]") {
  // One 8-bit level everywhere in a block gives 256 in every format.
  const auto one_level = [](Format f) {
    const auto unit = static_cast<int>(level_unit(f));
    PlaneU16 a(32, 32, static_cast<std::uint16_t>(64 * unit));
    PlaneU16 b(32, 32, static_cast<std::uint16_t>(65 * unit));
    const auto worst = ref::block_diff_max(a, b, f);
    REQUIRE(worst);
    return *worst;
  };
  CHECK(one_level(Format::Nv12) == 256);
  CHECK(one_level(Format::P010) == 256);
  CHECK(one_level(Format::Yuv420p10) == 256);
  CHECK(one_level(Format::Yuv444p16) == 256);
  CHECK(held_scale(Format::Nv12) == 256);
  CHECK(held_scale(Format::P010) == 1);
  CHECK(held_scale(Format::Yuv420p10) == 64);
}

TEST_CASE("held drawings: blocks truncated at the edge, integer division", "[detect]") {
  PlaneU16 a(40, 40, 50);
  PlaneU16 b = a;
  b.at(39, 39) = 52;  // 8 × 8 corner: 2 × 256 / 64 = 8
  const auto corner = ref::block_diff_max(a, b, Format::Nv12);
  REQUIRE(corner);
  CHECK(*corner == 8);
  PlaneU16 c(32, 32, 50);
  PlaneU16 d = c;
  const PlaneU16 e(19, 16, 50);
  PlaneU16 f = e;
  f.at(18, 0) = 51;  // 3 × 16 block: 256 / 48 = 5.33, truncated to 5
  const auto tiny = ref::block_diff_max(e, f, Format::Nv12);
  REQUIRE(tiny);
  CHECK(*tiny == 5);
  CHECK(ref::block_diff_max(c, PlaneU16(32, 16), Format::Nv12).error().code == ErrorCode::SizeMismatch);
  CHECK(ref::block_diff_max(c, PlaneU16(32, 32, 300), Format::Nv12).error().code ==
        ErrorCode::SampleOutOfRange);
}

TEST_CASE("detection: a luma outside its container is refused", "[detect]") {
  // P010: the 6 low bits are zero; 4097 is not a P010 code, as for the conversion.
  const PlaneU16 a(32, 32, 4096);
  const PlaneU16 b(32, 32, 4097);
  CHECK(ref::block_diff_max(a, b, Format::P010).error().code == ErrorCode::SampleOutOfRange);
  CHECK(ref::scene_diff_sum(b, a, Format::P010).error().code == ErrorCode::SampleOutOfRange);
  CHECK(ref::scene_diff_sum(a, PlaneU16(32, 32, 1024), Format::Yuv420p10).error().code ==
        ErrorCode::SampleOutOfRange);
  // A plane whose data does not cover the announced dimensions.
  PlaneU16 hollow = a;
  hollow.data.resize(10);
  CHECK(ref::block_diff_max(a, hollow, Format::P010).error().code == ErrorCode::SizeMismatch);
}

TEST_CASE("held drawings: a far-off blink is not a held drawing (P3.23)", "[detect]") {
  // A 3 × 2 pixel eye that closes (40 levels): 240 / 1024 = 0.23 level at 32 × 32, wrongly held; 240 / 256 =
  // 0.94 at 16 × 16, above the threshold.
  const PlaneU16 a(1920, 1080, 120);
  PlaneU16 b = a;
  for (int y = 500; y < 502; ++y)
    for (int x = 900; x < 903; ++x) b.at(x, y) = 160;
  const auto worst = ref::block_diff_max(a, b, Format::Nv12);
  REQUIRE(worst);
  CHECK_FALSE(is_held(*worst));
}

TEST_CASE("pair measurement: the source's range sets the levels (C50-01)", "[detect]") {
  // Two gray flat areas that jump, like a cut: the YUV contract (scene_score) and the player's measurement on
  // the ingested RGB must agree in both ranges. With 219 in full range, the score came out 14.1 % too low.
  const int w = 256;
  const int h = 128;
  const RifeGeometry g = rife_geometry(w, h);
  const YuvImage a(Format::Nv12, w, h, 60, 128, 128);
  const YuvImage b(Format::Nv12, w, h, 110, 128, 128);
  const auto contract = ref::scene_score(a.y, b.y, Format::Nv12, g);
  REQUIRE(contract);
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
    CHECK_THAT(measure->scene_score, WithinRel(*contract, tolerance::kSceneScoreRelative));
    CHECK(is_scene_cut(measure->scene_score) == is_scene_cut(*contract));
  }
  // The former measurement (219 everywhere) deviated in full range: the test above would see it.
  const ref::ColorSpec full{.matrix = Matrix::Bt709, .range = Range::Full, .siting = Siting::Left};
  const auto fa = ref::yuv_to_rgb(a, full);
  const auto fb = ref::yuv_to_rgb(b, full);
  REQUIRE(fa);
  REQUIRE(fb);
  const auto wrong = ref::pair_scores(*fa, *fb, 219.0F, g, bt709.kr, bt709.kb);
  REQUIRE(wrong);
  CHECK(std::fabs(wrong->scene_score - *contract) > 0.1 * *contract);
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
