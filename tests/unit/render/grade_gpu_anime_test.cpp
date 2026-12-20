// The HDR grade ("anime HDR" method) on the GPU: per pixel, surfaces keep their level from one shot to the
// next and their grain, and nothing depends on the neighborhood or on previous frames. Same conditions as
// grade_gpu_test.cpp.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "grade_gpu_support.h"

namespace kirari::render {

using namespace gpu_test;

namespace {

// An image whose every column x is a gray of `nits(x)` (the rows are identical).
template <typename F>
std::vector<std::uint16_t> columns(F nits) {
  std::vector<std::uint16_t> pixels(static_cast<std::size_t>(kSide) * kSide * 4);
  for (std::size_t y = 0; y < static_cast<std::size_t>(kSide); ++y) {
    for (std::size_t x = 0; x < static_cast<std::size_t>(kSide); ++x) {
      const double e = std::clamp(nits_to_pq(nits(static_cast<int>(x))), 0.0, 1.0);
      const auto code = static_cast<std::uint16_t>(std::lround(e * 65535.0));
      std::uint16_t* px = &pixels[(y * static_cast<std::size_t>(kSide) + x) * 4];
      px[0] = px[1] = px[2] = code;
      px[3] = 65535;
    }
  }
  return pixels;
}

GradeParams anime_params() {
  GradeParams p;
  p.peak = kPeak;
  p.shadows = 0.0;
  return p;
}

double luma(const Rgb& px) {
  return 0.2627 * px[0] + 0.6780 * px[1] + 0.0593 * px[2];
}

// The Oklab hue (in degrees) of a linear BT.2020 pixel.
double oklab_hue(const Rgb& px) {
  constexpr std::array<std::array<double, 3>, 3> kLms{{{0.6166884418, 0.3601590705, 0.0230432935},
                                                       {0.2651401962, 0.6358564847, 0.0990302336},
                                                       {0.1001506451, 0.2040043234, 0.6963246774}}};
  std::array<double, 3> q{};
  for (std::size_t i = 0; i < 3; ++i)
    q[i] = std::cbrt(kLms[i][0] * px[0] + kLms[i][1] * px[1] + kLms[i][2] * px[2]);
  const double a = 1.9779984951 * q[0] - 2.4285922050 * q[1] + 0.4505937099 * q[2];
  const double b = 0.0259040371 * q[0] + 0.7827717662 * q[1] - 0.8086757660 * q[2];
  return std::atan2(b, a) * 180.0 / 3.14159265358979;
}

}  // namespace

TEST_CASE("anime HDR: a surface keeps its level and its grain", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  for (const double level : {60.0, 160.0, 190.0}) {
    // A checkerboard grain of ±3% luminance on a uniform surface (pale skin, wall, shirt).
    const auto line =
        graded_rgb(gpu, columns([&](int x) { return level * (x % 2 == 0 ? 1.03 : 0.97); }), anime_params());
    double mean_in = 0.0, mean_out = 0.0, dev_out = 0.0;
    for (int x = 32; x < kSide - 32; ++x) {
      mean_in += level * (x % 2 == 0 ? 1.03 : 0.97);
      mean_out += luma(line[static_cast<std::size_t>(x)]);
    }
    const double n = kSide - 64;
    mean_in /= n;
    mean_out /= n;
    for (int x = 32; x < kSide - 32; ++x)
      dev_out += std::abs(luma(line[static_cast<std::size_t>(x)]) - mean_out);
    dev_out /= n;
    INFO("level " << level << ": output " << mean_out << " nits");
    // The fixed lift (1.15), without a rise toward highlights or a per-pixel decision.
    CHECK(mean_out == Catch::Approx(1.15 * mean_in).epsilon(0.03));
    // The grain keeps its relative contrast (3% of the luminance, to within 10%).
    CHECK(dev_out / mean_out == Catch::Approx(0.03).epsilon(0.10));
  }
}

// Emitter detection is removed. It took bright flat areas (teeth, pale skin, sets) and grain for lights, and
// put patches and white dots on them. These tests all failed on the old grade.
TEST_CASE("anime HDR: an isolated bright flat comes out like the same flat everywhere", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  // A 195-nit flat area (teeth, a pale face) of 48 columns on a dark 3-nit background: the old grade raised
  // it toward highlights (brighter than its area and near white). It comes out as 195 nits over the whole
  // image.
  const double alone = luma(
      graded_rgb(gpu, columns([](int x) { return x >= 104 && x < 152 ? 195.0 : 3.0; }), anime_params())[128]);
  const double everywhere = luma(graded_rgb(gpu, columns([](int) { return 195.0; }), anime_params())[128]);
  INFO("isolated flat " << alone << " nits, whole frame " << everywhere << " nits");
  CHECK(alone == Catch::Approx(everywhere).epsilon(0.005));
  CHECK(alone == Catch::Approx(1.15 * 195.0).epsilon(0.03));
}

TEST_CASE("anime HDR: the grain of a white makes neither dot nor patch", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  // A white at 190 nits with ±12% grain (pseudo-random, a few isolated pixels at +25%): the old grade turned
  // it into sparks. Each pixel comes out at the same ratio as its input, whatever its neighborhood.
  std::vector<std::uint16_t> image(static_cast<std::size_t>(kSide) * kSide * 4);
  std::vector<double> in_nits(static_cast<std::size_t>(kSide));
  std::uint32_t seed = 12345U;
  for (std::size_t y = 0; y < static_cast<std::size_t>(kSide); ++y) {
    for (std::size_t x = 0; x < static_cast<std::size_t>(kSide); ++x) {
      seed = seed * 1664525U + 1013904223U;
      const double u = static_cast<double>(seed >> 8U) / 16777216.0;
      const double nits = 190.0 * (x % 37 == 5 && y % 29 == 7 ? 1.25 : 0.88 + 0.24 * u);
      if (y == static_cast<std::size_t>(kSide / 2)) in_nits[x] = nits;
      const auto code =
          static_cast<std::uint16_t>(std::lround(std::clamp(nits_to_pq(nits), 0.0, 1.0) * 65535.0));
      std::uint16_t* px = &image[(y * static_cast<std::size_t>(kSide) + x) * 4];
      px[0] = px[1] = px[2] = code;
      px[3] = 65535;
    }
  }
  const std::vector<Rgb> line = graded_rgb(gpu, image, anime_params());
  double lo = 1e9, hi = 0.0;
  for (std::size_t x = 0; x < line.size(); ++x) {
    const double ratio = luma(line[x]) / in_nits[x];
    lo = std::min(lo, ratio);
    hi = std::max(hi, ratio);
  }
  // To within 2%: the output is quantized to 10-bit PQ (one code is about 1% at 200 nits).
  INFO("output / input ratio from " << lo << " to " << hi);
  CHECK(lo > 1.15 * 0.98);
  CHECK(hi < 1.15 * 1.02);
}

TEST_CASE("anime HDR: a frame does not depend on the ones before", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  // The grade has no memory anymore: the same image comes out the same after a dark sequence or a bright one
  // (the old block memory kept a light on from one frame to the next).
  const auto frame = columns([](int x) { return x >= 104 && x < 152 ? 170.0 : 20.0; });
  for (int i = 0; i < 4; ++i) graded_codes(gpu, uniform(1.0), anime_params());
  const std::vector<Rgb> after_dark = graded_codes(gpu, frame, anime_params());
  for (int i = 0; i < 4; ++i) graded_codes(gpu, columns([](int) { return 200.0; }), anime_params());
  const std::vector<Rgb> after_bright = graded_codes(gpu, frame, anime_params());
  CHECK(after_dark == after_bright);
}

TEST_CASE("anime HDR to an SDR display: the PQ rendering goes back to SDR, identical below the knee",
          "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  // Without surface lift or highlights, the SDR → PQ → SDR round trip returns the image; above the knee (90%
  // of surface white) the curve compresses, never exceeding white or going back down; surface white comes out
  // at 95% at least, not as light gray.
  GradeParams p = anime_params();
  p.an_lift = 1.0;
  sdr_tonemap(p);
  p.sdr_gamma = 2.2;
  const std::vector<Rgb> out = graded_codes(gpu, sdr_ramp(1.0, 1.0, 1.0), p);
  double last = 0.0;
  for (std::size_t x = 0; x < out.size(); ++x) {
    const double in = (static_cast<double>(x) + 1.0) / kSide;
    INFO("x " << x);
    if (std::pow(in, 2.2) < 0.85) CHECK(out[x][0] == Catch::Approx(in).margin(0.02));
    CHECK(out[x][0] <= 1.0);
    CHECK(out[x][0] >= last - 0.01);
    last = out[x][0];
  }
  CHECK(out.back()[0] >= std::pow(0.95, 1.0 / 2.2) - 0.01);
}

TEST_CASE("anime HDR: the pep (contrast, saturation) is adjustable, identity at 100%", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  // A dark surface (30 nits) and a bright one (150 nits): contrast spreads the two around the pivot.
  const auto grays = columns([](int x) { return x < kSide / 2 ? 30.0 : 150.0; });
  const auto plain = graded_rgb(gpu, grays, anime_params());
  GradeParams punchy = anime_params();
  punchy.an_punch = 0.5;
  const auto lifted = graded_rgb(gpu, grays, punchy);
  const auto dark = static_cast<std::size_t>(kSide / 4);
  const auto bright = static_cast<std::size_t>(3 * kSide / 4);
  CHECK(luma(lifted[dark]) < luma(plain[dark]));
  CHECK(luma(lifted[bright]) > luma(plain[bright]));

  // A colored surface: saturation spreads the channels from the luminance, without a negative channel.
  std::vector<std::uint16_t> tinted = columns([](int) { return 80.0; });
  for (std::size_t i = 0; i < tinted.size(); i += 4)
    tinted[i + 2] = static_cast<std::uint16_t>(std::lround(nits_to_pq(40.0) * 65535.0));
  const auto base = graded_rgb(gpu, tinted, anime_params());
  GradeParams vivid = anime_params();
  vivid.an_chroma = 1.5;
  const auto more = graded_rgb(gpu, tinted, vivid);
  const auto mid = static_cast<std::size_t>(kSide / 2);
  CHECK(more[mid][0] - more[mid][2] > 1.2 * (base[mid][0] - base[mid][2]));
  CHECK(more[mid][2] >= 0.0);
  // Luminance does not move: only the color changes.
  CHECK(luma(more[mid]) == Catch::Approx(luma(base[mid])).epsilon(0.02));
}

TEST_CASE("anime HDR: saturation keeps the hue of a blue (Oklab)", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  // An anime blue (sky, uniform): in linear RGB, the gap to the luminance turned it toward violet.
  std::vector<std::uint16_t> blue = columns([](int) { return 30.0; });
  const auto code = [](double nits) {
    return static_cast<std::uint16_t>(std::lround(nits_to_pq(nits) * 65535.0));
  };
  for (std::size_t i = 0; i < blue.size(); i += 4) {
    blue[i] = code(20.0);
    blue[i + 2] = code(120.0);
  }
  const auto mid = static_cast<std::size_t>(kSide / 2);
  const double hue = oklab_hue(graded_rgb(gpu, blue, anime_params())[mid]);
  for (const double k : {0.5, 1.5, 2.0}) {
    GradeParams p = anime_params();
    p.an_chroma = k;
    const Rgb out = graded_rgb(gpu, blue, p)[mid];
    INFO("saturation " << k);
    CHECK(std::abs(oklab_hue(out) - hue) < 1.0);
    CHECK(std::min({out[0], out[1], out[2]}) >= 0.0);
  }
}

TEST_CASE("anime HDR: deep blacks follow the series, not the shot (P3.52)", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const auto dim = columns([](int) { return 2.0; });  // a dark gray, below the black knee
  GradeParams night = anime_params();
  night.shadows = 1.0;
  night.fs_series = 1.0;  // very dark series
  GradeParams none = night;
  none.shadows = 0.0;
  GradeParams day = night;
  day.fs_series = 150.0;  // very bright series
  GradeParams bright_shot = day;
  bright_shot.fs_apl = 150.0;  // a bright shot then a dark shot of the same series
  GradeParams dark_shot = day;
  dark_shot.fs_apl = 5.0;
  const auto mid = static_cast<std::size_t>(kSide / 2);
  const double plain = luma(graded_rgb(gpu, dim, none)[mid]);
  CHECK(luma(graded_rgb(gpu, dim, night)[mid]) == Catch::Approx(plain).epsilon(0.01));
  CHECK(luma(graded_rgb(gpu, dim, day)[mid]) < 0.9 * plain);
  CHECK(luma(graded_rgb(gpu, dim, bright_shot)[mid]) ==
        Catch::Approx(luma(graded_rgb(gpu, dim, dark_shot)[mid])).epsilon(0.01));
}

TEST_CASE("anime HDR: the output stays opaque when the last pass is skipped (D23-04)", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  // PQ output without metadata, true black off: the end-of-grade pass is skipped (//!WHEN), and the anime
  // pass's alpha reaches the target. It used to carry the emitter mask, 0 with the detector off.
  const std::vector<std::uint16_t> pixels = graded_image(gpu, ramp(1000.0, 1.0, 1.0), anime_params());
  const std::size_t row = static_cast<std::size_t>(kSide / 2) * kSide;
  for (std::size_t x = 0; x < static_cast<std::size_t>(kSide); x += 37) {
    INFO("x " << x);
    CHECK(pixels[(row + x) * 4 + 3] == 65535);
  }
}

TEST_CASE("anime HDR: a saturated colour above the display's peak keeps its hue (D23-05)", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  // An orange ramp, toward a 1000-nit display under a KDE SDR brightness of 406 (k = 2), without a stack: the
  // curve compresses nothing, and the top of the ramp passes the panel's peak once multiplied by k. A
  // per-channel clip there made G/R rise (toward yellow).
  constexpr double kK = 2.0;
  gpu.grade->set_kwin_match(Grade::KwinMatch{.reference = 203.0 * kK, .peak = 1000.0});
  const std::vector<Rgb> out = graded_rgb(gpu, ramp(10000.0, 0.45, 0.08), anime_params());
  gpu.grade->set_kwin_match(std::nullopt);
  // The output's signal is displayed nits / k. The brightest pixel whose red stays clearly under the peak,
  // and the top of the ramp.
  std::size_t below = 0;
  for (std::size_t x = 0; x < out.size(); ++x)
    if (out[x][0] * kK < 0.8 * kPeak) below = x;
  const Rgb& top = out.back();
  REQUIRE(out[below][0] > 1.0);
  INFO("below the peak: R " << out[below][0] * kK << " G " << out[below][1] * kK << "; top: R " << top[0] * kK
                            << " G " << top[1] * kK << " (displayed nits)");
  REQUIRE(top[0] * kK >= 0.99 * kPeak);  // the top does reach the peak: the case is exercised
  CHECK(std::max({top[0], top[1], top[2]}) * kK <= kPeak * 1.01);
  CHECK(top[1] / top[0] <= out[below][1] / out[below][0] + 0.03);
}

// D23-02, awaiting the maintainer's decision on the grade's default levels: kept as a known gap
// ([!shouldfail] runs it and reports it), not a goal the defaults meet today.
TEST_CASE("anime SDR output: source white 255 stays 255 with default settings (known gap, D23-02)",
          "[render][gpu][!shouldfail]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const auto decision = decide_grade(GradeSettings{}, GradeContext{.route = core::HdrMode::Native,
                                                                   .source_hdr = false,
                                                                   .output_pq = true,
                                                                   .enabled = true,
                                                                   .peak_nits = kPeak});
  REQUIRE(decision);
  GradeParams p = decision->params;
  sdr_tonemap(p);
  p.sdr_gamma = 2.2;
  const std::vector<Rgb> out = graded_codes(gpu, sdr_ramp(1.0, 1.0, 1.0), p);
  INFO("source white comes out at code " << out.back()[0] * 255.0);
  CHECK(out.back()[0] >= 254.0 / 255.0);
}

}  // namespace kirari::render
