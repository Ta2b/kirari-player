// The complete HDR grade chain on the GPU: the anime pass, the shipped LUT stack and the last pass. The
// levels written here are those of docs/anime-hdr.md: the white from before 0.11, and the black-level
// decision.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "grade_chain_support.h"
#include "render/display_model.h"

namespace kirari::render {

using namespace gpu_test;

namespace {

// A gray image, its 8-bit SDR code at each pixel.
template <typename Code>
std::vector<std::uint16_t> gray_codes(Code&& code_at) {
  std::vector<std::uint16_t> pixels(static_cast<std::size_t>(kSide) * kSide * 4, 65535);
  for (int y = 0; y < kSide; ++y) {
    for (int x = 0; x < kSide; ++x) {
      std::uint16_t* px = &pixels[((static_cast<std::size_t>(y) * kSide) + static_cast<std::size_t>(x)) * 4];
      px[0] = px[1] = px[2] =
          static_cast<std::uint16_t>(std::lround(nits_to_pq(sdr_code_nits(code_at(x, y))) * 65535.0));
    }
  }
  return pixels;
}

// A 48-column light flat area (195 nits by default) on a dark background (3 nits): what the old anime pass
// took for an emitter.
std::vector<std::uint16_t> halo(double lit = 195.0) {
  std::vector<std::uint16_t> pixels(static_cast<std::size_t>(kSide) * kSide * 4);
  for (std::size_t y = 0; y < static_cast<std::size_t>(kSide); ++y) {
    for (std::size_t x = 0; x < static_cast<std::size_t>(kSide); ++x) {
      const double nits = x >= 104 && x < 152 ? lit : 3.0;
      const auto code = static_cast<std::uint16_t>(std::lround(nits_to_pq(nits) * 65535.0));
      std::uint16_t* px = &pixels[(y * static_cast<std::size_t>(kSide) + x) * 4];
      px[0] = px[1] = px[2] = code;
      px[3] = 65535;
    }
  }
  return pixels;
}

}  // namespace

// The measurement, before and after: `kirari_render_tests "[.measure]"` writes the chain's neutral curve, to
// read in displayed nits.
TEST_CASE("measure: neutral curve of the HDR chain", "[.measure][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile stack;
  for (const double peak : {400.0, 1000.0, 2000.0}) {
    set_player_output(gpu, stack, peak);
    const GradeParams params = player_params(peak);
    std::printf("peak %.0f nits\n  RGB code | before the grade | on screen\n", peak);
    for (const double code : {0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0, 160.0,
                              192.0, 224.0, 255.0})
      std::printf("  %8.0f | %14.3f | %9.3f\n", code, sdr_code_nits(code),
                  chain_level(gpu, sdr_code_nits(code), params));
  }
}

}  // namespace kirari::render

namespace kirari::render {

using namespace gpu_test;
using Catch::Approx;

TEST_CASE("HDR chain: surface white near 70% of the peak, mid gray unchanged", "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile stack;
  for (const auto& [peak, expected] : {std::pair{400.0, 320.0}, {1000.0, 690.0}, {2000.0, 1304.0}}) {
    set_player_output(gpu, stack, peak);
    const GradeParams params = player_params(peak);
    const double white = chain_level(gpu, sdr_code_nits(255.0), params);
    const double grey = chain_level(gpu, sdr_code_nits(128.0), params);
    INFO("peak " << peak << ": white " << white << " nits, RGB 128 at " << grey << " nits");
    // 0.11.0-rc.1 put it at half the peak (278, 496 and 992 nits).
    CHECK(white == Approx(expected).epsilon(0.03));
    CHECK(grey > 41.0);
    CHECK(grey < 47.0);
    // What the last pass announces is what it renders (MaxFALL).
    REQUIRE(gpu.grade->output());
    CHECK(gpu.grade->output()->white == Approx(white).epsilon(0.02));
    // The "Surface white" slider, as a share of the peak: lower and higher than the stack, on the display
    // too.
    if (peak < 1000.0) continue;
    for (const double level : {0.5, 0.9}) {
      GradeParams moved = params;
      moved.white_level = level;
      const double reached = chain_level(gpu, sdr_code_nits(255.0), moved);
      INFO("surface white at " << level << " of the peak: " << reached << " nits");
      CHECK(reached == Approx(level * peak).epsilon(0.03));
      CHECK(gpu.grade->output()->white == Approx(reached).epsilon(0.02));
    }
  }
  gpu.grade->set_kwin_match(std::nullopt);
}

// The "LUT contrast intensity" and "LUT highlight intensity" sliders change the number of LUTs in the stack:
// the player sets a new stack (set_looks, a new hook) then its strengths. Under 0.11.0-rc.1, the last pass
// brought white to the same target whatever the stack: the sliders no longer changed anything on bright
// surfaces.
TEST_CASE("HDR chain: the stack sliders act live, even when the number of LUTs changes",
          "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const auto white_with = [&](int contrast, int highlight) {
    const Pile pile(contrast, highlight);
    set_player_output(gpu, pile, 1000.0);
    GradeParams params = player_params(1000.0);
    params.look_mixes = pile.mixes;
    return chain_level(gpu, sdr_code_nits(255.0), params);
  };
  const double base = white_with(0, 0);
  const double more_contrast = white_with(100, 0);  // 18 LUT
  const double no_contrast = white_with(-100, 0);   // 4 LUT
  const double more_highlight = white_with(0, 100);
  const double no_highlight = white_with(0, -100);
  const double again = white_with(0, 0);  // back to the 11 LUTs
  INFO("white " << base << "; contrast 100 " << more_contrast << ", -100 " << no_contrast
                << "; highlights 100 " << more_highlight << ", -100 " << no_highlight);
  CHECK(more_contrast > 1.1 * base);
  CHECK(no_contrast < 0.85 * base);
  CHECK(more_highlight > 1.1 * base);
  CHECK(no_highlight < 0.85 * base);
  CHECK(again == Approx(base).epsilon(0.005));
  gpu.grade->set_kwin_match(std::nullopt);
}

TEST_CASE("HDR chain: the 19-slot stack renders the image of the packed stack, byte for byte",
          "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const auto image = [&](const Pile& pile, const std::vector<std::uint16_t>& source) {
    set_player_output(gpu, pile, 1000.0);
    GradeParams params = player_params(1000.0);
    params.look_mixes = pile.mixes;
    return graded_image(gpu, source, params);
  };
  for (const auto& [contrast, highlight] : {std::pair{0, 0}, std::pair{45, -30}, std::pair{-100, 100}}) {
    CAPTURE(contrast, highlight);
    for (const auto& source : {ramp(400.0, 0.6, 0.3), ramp(250.0, 0.9, 1.1)}) {
      const Pile tight(contrast, highlight);
      const Pile fixed(contrast, highlight, true);
      CHECK(image(tight, source) == image(fixed, source));
    }
  }
  gpu.grade->set_kwin_match(std::nullopt);
}

TEST_CASE("HDR chain: the shader and its C++ double render the same neutral curve", "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile stack;
  set_player_output(gpu, stack, 1000.0);
  const GradeParams params = player_params(1000.0);
  gpu.grade->set_params(params);  // the last pass adjusts to the parameters set
  REQUIRE(gpu.grade->output());
  const OutputTune tune = *gpu.grade->output();
  const LookToe toe = look_toe(203.0 * kAnimeLift);
  for (const double code : {8.0, 16.0, 24.0, 32.0, 40.0, 64.0, 128.0, 192.0, 255.0}) {
    const double lifted = sdr_code_nits(code) * kAnimeLift;
    const double model = compress_neutral(look_neutral(stack.chain(), toe, lifted), 203.0, tune.curve_peak);
    const double shader = chain_level(gpu, sdr_code_nits(code), params);
    INFO("code " << code << ": shader " << shader << " nits, model " << model << " nits");
    CHECK(shader == Approx(model).epsilon(0.03).margin(0.005));
  }
  gpu.grade->set_kwin_match(std::nullopt);
}

TEST_CASE("HDR chain: true black under RGB 4, nights kept above (decision 17)", "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile stack;
  set_player_output(gpu, stack, 1000.0);
  const GradeParams params = player_params(1000.0);
  CHECK(chain_level(gpu, sdr_code_nits(0.0), params) == 0.0);
  CHECK(chain_level(gpu, sdr_code_nits(4.0), params) < 1e-3);
  // RGB 16 came out at 0.02 nit, RGB 32 at 0.74 nit.
  const double night16 = chain_level(gpu, sdr_code_nits(16.0), params);
  const double night32 = chain_level(gpu, sdr_code_nits(32.0), params);
  INFO("RGB 16: " << night16 << " nit, RGB 32: " << night32 << " nit");
  CHECK(night16 > 0.10);
  CHECK(night16 < sdr_code_nits(16.0) * kAnimeLift);
  CHECK(night32 > 1.0);
  CHECK(night32 < sdr_code_nits(32.0) * kAnimeLift);
  double before = 0.0;
  for (double code = 6.0; code <= 64.0; code += 2.0) {
    const double now = chain_level(gpu, sdr_code_nits(code), params);
    INFO("code " << code << ": " << now << " nit");
    CHECK(now > before);
    before = now;
  }
  // "Deep blacks" at its default, the series not known yet (start of playback): the night keeps its detail.
  GradeParams factory = params;
  factory.shadows = 0.5;
  const double unknown16 = chain_level(gpu, sdr_code_nits(16.0), factory);
  const double unknown32 = chain_level(gpu, sdr_code_nits(32.0), factory);
  INFO("series unknown, RGB 16: " << unknown16 << " nit, RGB 32: " << unknown32 << " nit");
  CHECK(unknown16 > 0.10);
  CHECK(unknown32 > 0.8 * night32);
  gpu.grade->set_kwin_match(std::nullopt);
}

// The look keeps the relief of a neighborhood 13 pixels wide as it is (look_clean), so that the stack does
// not stretch grain. An edge is not relief: a flat keeps its level up to it.
TEST_CASE("HDR chain: an edge between two flats makes no band", "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile stack;
  set_player_output(gpu, stack, 1000.0);
  const GradeParams params = player_params(1000.0);
  for (const auto& [dark, light] : {std::pair{170, 185}, {100, 110}, {150, 200}, {210, 240}}) {
    const std::vector<double> row =
        graded(gpu, gray_codes([&](int x, int /*y*/) { return x < kSide / 2 ? dark : light; }), params);
    double worst = 0.0;
    for (int x = 8; x < kSide - 8; ++x) {
      const double flat = row[x < kSide / 2 ? 32 : kSide - 32];
      worst = std::max(worst, std::abs((row[static_cast<std::size_t>(x)] / flat) - 1.0));
    }
    INFO("RGB " << dark << " and " << light << ": worst deviation from the flat " << 100.0 * worst << " %");
    CHECK(worst < 0.02);
  }
  // A blurred edge stays an edge: no pixel darker than the ones before it.
  const std::vector<double> row = graded(
      gpu, gray_codes([](int x, int /*y*/) { return 170 + std::clamp(x - (kSide / 2), 0, 15); }), params);
  for (std::size_t x = 9; x < row.size() - 8; ++x) {
    INFO("column " << x << ": " << row[x - 1] << " then " << row[x] << " nits");
    CHECK(row[x] > 0.99 * row[x - 1]);
  }
  gpu.grade->set_kwin_match(std::nullopt);
}

TEST_CASE("HDR chain: a small dark dot leaves no ghost around it", "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile stack;
  set_player_output(gpu, stack, 1000.0);
  constexpr int kDot = kSide / 2;  // the row graded() reads crosses it
  for (const int dot : {60, 150}) {
    const std::vector<double> row = graded(gpu, gray_codes([&](int x, int y) {
                                             const bool inside =
                                                 x >= kDot && x < kDot + 4 && y >= kDot - 2 && y < kDot + 2;
                                             return inside ? dot : 170;
                                           }),
                                           player_params(1000.0));
    double worst = 0.0;
    for (int x = 8; x < kSide - 8; ++x) {
      if (x >= kDot && x < kDot + 4) continue;
      worst = std::max(worst, std::abs((row[static_cast<std::size_t>(x)] / row[32]) - 1.0));
    }
    INFO("dot at RGB " << dot << ": worst deviation of the flat " << 100.0 * worst << " %");
    CHECK(worst < 0.02);
  }
  gpu.grade->set_kwin_match(std::nullopt);
}

TEST_CASE("HDR chain: grain and 8-bit steps keep their contrast", "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile stack;
  set_player_output(gpu, stack, 1000.0);
  // The contrast between neighboring pixels of a row (mean difference of logarithms), the display's over the
  // source's.
  const auto gain = [&](const std::vector<std::uint16_t>& source, double clean) {
    GradeParams params = player_params(1000.0);
    params.look_clean = clean;
    const auto contrast = [](const std::vector<double>& row) {
      double sum = 0.0;
      for (std::size_t x = 17; x < row.size() - 16; ++x) sum += std::abs(std::log(row[x] / row[x - 1]));
      return sum;
    };
    std::vector<double> before;
    for (std::size_t x = 0; x < kSide; ++x)
      before.push_back(pq_to_nits(source[(((kSide / 2) * std::size_t{kSide}) + x) * 4] / 65535.0));
    return contrast(graded(gpu, source, params)) / contrast(before);
  };
  std::minstd_rand random(7);
  std::normal_distribution<double> grain(0.0, 1.5);
  const auto noisy =
      gray_codes([&](int /*x*/, int /*y*/) { return 170 + static_cast<int>(std::lround(grain(random))); });
  const double grain_kept = gain(noisy, 1.0);
  const double grain_stretched = gain(noisy, 0.0);
  INFO("grain: " << grain_kept << " times the source's contrast, " << grain_stretched
                 << " by the stack alone");
  CHECK(grain_stretched > 1.5);
  CHECK(grain_kept < 1.05);
  // Each side of a step takes its own level a few pixels away; at the step itself, the jump is the source's.
  const auto step = gray_codes([](int x, int /*y*/) { return x < kSide / 2 ? 170 : 171; });
  const auto jump = [&](double clean) {
    GradeParams params = player_params(1000.0);
    params.look_clean = clean;
    const std::vector<double> row = graded(gpu, step, params);
    return std::log(row[kSide / 2] / row[(kSide / 2) - 1]) / (2.4 * std::log(171.0 / 170.0));
  };
  const double step_kept = jump(1.0);
  const double step_stretched = jump(0.0);
  INFO("step: " << step_kept << " times the source's, " << step_stretched << " by the stack alone");
  CHECK(step_stretched > 1.5);
  CHECK(step_kept < 1.05);
  gpu.grade->set_kwin_match(std::nullopt);
}

// Anime gamut expansion (anime-hdr-black.hook, ajk_gamut): a vivid color goes out of BT.709 toward P3, at
// equal luminance; a gray and a skin tone do not move.
TEST_CASE("HDR chain: extended colors, vivid toward P3, gray and skin kept, luminance kept",
          "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile stack;
  set_player_output(gpu, stack, 1000.0);
  const GradeParams plain = player_params(1000.0);
  GradeParams wide = plain;
  wide.an_gamut = 1.0;
  const auto luma = [](const Rgb& px) { return (0.2627 * px[0]) + (0.6780 * px[1]) + (0.0593 * px[2]); };
  // The smallest channel in BT.709: negative outside BT.709.
  const auto low709 = [](const Rgb& px) {
    return std::min({(1.6604910 * px[0]) - (0.5876411 * px[1]) - (0.0728499 * px[2]),
                     (-0.1245505 * px[0]) + (1.1328999 * px[1]) - (0.0083494 * px[2]),
                     (-0.0181508 * px[0]) - (0.1005789 * px[1]) + (1.1187297 * px[2])});
  };
  struct Ramp {
    const char* name;
    double green, blue;
    bool moves;
  };
  for (const Ramp& ramp : {Ramp{"vivid red", 0.15, 0.10, true}, Ramp{"gray", 1.0, 1.0, false},
                           Ramp{"skin", 0.78, 0.62, false}}) {
    const std::vector<std::uint16_t> source = pq_of_sdr_ramp(0.9, ramp.green, ramp.blue);
    const std::vector<Rgb> before = graded_rgb(gpu, source, plain);
    const std::vector<Rgb> after = graded_rgb(gpu, source, wide);
    const std::size_t x = (kSide * 3) / 4;
    INFO(ramp.name << ": rgb " << before[x][0] << " " << before[x][1] << " " << before[x][2] << "; "
                   << luma(before[x]) << " -> " << luma(after[x]) << " nits, low BT.709 " << low709(before[x])
                   << " -> " << low709(after[x]));
    CHECK(luma(after[x]) == Approx(luma(before[x])).epsilon(0.02));
    if (ramp.moves) {
      CHECK(low709(after[x]) < low709(before[x]) - 1.0);
    } else {
      for (std::size_t c = 0; c < 3; ++c)
        CHECK(after[x][c] == Approx(before[x][c]).epsilon(0.02).margin(0.5));
    }
  }
}

// A blue flat area on the BT.709 boundary (the stack pushes blues there): on both sides, the expansion is the
// same. It used to skip colors already outside BT.709, and the grain of a blue flat area made patches.
TEST_CASE("HDR chain: extended colors, continuous at the BT.709 boundary", "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  REQUIRE(gpu.grade->set_looks(std::array<const CubeLut*, kLookSlots>{}));
  gpu.grade->set_kwin_match(Grade::KwinMatch{.reference = 203.0, .peak = 1000.0});
  GradeParams wide = player_params(1000.0);
  wide.look_mixes.fill(0.0);
  wide.an_gamut = 1.0;
  // A BT.709 blue (R, G, B) in nits, converted to BT.2020 then to PQ: R from -0.4 to +0.4 nit around 0.
  const auto sky = [](double red) {
    const std::array<double, 3> lin{red, 60.0, 200.0};
    std::vector<std::uint16_t> pixels(static_cast<std::size_t>(kSide) * kSide * 4);
    const std::array<double, 4> rgba{
        nits_to_pq((0.6274040 * lin[0]) + (0.3292820 * lin[1]) + (0.0433136 * lin[2])),
        nits_to_pq((0.0690970 * lin[0]) + (0.9195400 * lin[1]) + (0.0113612 * lin[2])),
        nits_to_pq((0.0163916 * lin[0]) + (0.0880132 * lin[1]) + (0.8955950 * lin[2])), 1.0};
    for (std::size_t i = 0; i < pixels.size(); i += 4)
      for (std::size_t c = 0; c < 4; ++c)
        pixels[i + c] = static_cast<std::uint16_t>(std::lround(rgba[c] * 65535.0));
    return pixels;
  };
  const std::vector<Rgb> inside = graded_rgb(gpu, sky(0.4), wide);
  const std::vector<Rgb> outside = graded_rgb(gpu, sky(-0.4), wide);
  const std::vector<Rgb> plain = graded_rgb(gpu, sky(0.4), player_params(1000.0));
  const std::size_t x = kSide / 2;
  INFO("B inside " << inside[x][2] << ", outside " << outside[x][2] << ", without expansion " << plain[x][2]);
  for (std::size_t c = 0; c < 3; ++c) CHECK(outside[x][c] == Approx(inside[x][c]).epsilon(0.03).margin(0.5));
  CHECK(std::abs(inside[x][2] - plain[x][2]) > 1.0);  // the expansion does act
}

TEST_CASE("HDR chain: without a stack, the last pass no longer compresses the frame (A41-04)",
          "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  REQUIRE(gpu.grade->set_looks(std::array<const CubeLut*, kLookSlots>{}));
  gpu.grade->set_kwin_match(Grade::KwinMatch{.reference = 203.0, .peak = 1000.0});
  GradeParams params = player_params(1000.0);
  params.look_mixes.fill(0.0);
  // White came out at 119 nits: it stays at the surface lift (233 nits).
  CHECK(chain_level(gpu, 203.0, params) == Approx(203.0 * kAnimeLift).epsilon(0.03));
  CHECK(chain_level(gpu, 40.0, params) == Approx(40.0 * kAnimeLift).epsilon(0.03));
  // The pass turned off: an isolated light flat area stays a surface, at the fixed lift (no emitter).
  gpu.grade->set_kwin_match(std::nullopt);
  CHECK_FALSE(gpu.grade->output());
  CHECK(graded(gpu, halo(), params)[128] == Approx(195.0 * kAnimeLift).epsilon(0.03));
}

TEST_CASE("HDR chain: an out-of-bounds display is bounded once, shader and last pass together",
          "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  gpu.grade->set_kwin_match(Grade::KwinMatch{.reference = 1000.0, .peak = 10000.0});
  const auto bounded = gpu.grade->output();
  // An SDR brightness of 1,200 nits and a peak of 12,000: the same curve as at the bounds.
  gpu.grade->set_kwin_match(Grade::KwinMatch{.reference = 1200.0, .peak = 12000.0});
  REQUIRE(bounded);
  CHECK(gpu.grade->output() == bounded);
  CHECK(gpu.grade->param("kwin_ref") == 1000.0F);
  gpu.grade->set_kwin_match(std::nullopt);
}

// KDE's slider near the bottom: a white of 24.5 nits, where the screen reads a panel that shows 4,000 nits of
// content. The signal announces that maximum, and the highlights must reach it as at a bright white.
TEST_CASE("HDR chain: a dark KDE white keeps the highlights up to the announced maximum",
          "[render][gpu][chain]") {
  constexpr double kContent = 4000.0;
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile pile;
  set_player_output(gpu, pile, kContent);
  GradeParams params = player_params(kContent);
  params.white_level = 1.0;
  const auto levels = [&] {
    return std::array{chain_level(gpu, 203.0, params), chain_level(gpu, 100.0, params),
                      chain_level(gpu, 10.0, params)};
  };
  const std::array bright = levels();
  for (const double white : {24.5, 5.0}) {
    CAPTURE(white, bright);
    gpu.grade->set_kwin_match(
        Grade::KwinMatch{.reference = white, .peak = kwin_hint(kContent, white).panel_peak_nits});
    const std::array dark = levels();
    CAPTURE(dark);
    for (std::size_t i = 0; i < dark.size(); ++i) CHECK(dark.at(i) == Approx(bright.at(i)).epsilon(0.01));
    // The white it announces (MaxFALL), in content nits.
    const std::optional<OutputTune> tune = gpu.grade->output();
    REQUIRE(tune);
    CHECK(tune->white * kContentReferenceNits / tune->reference == Approx(kContent).epsilon(0.01));
  }
  gpu.grade->set_kwin_match(std::nullopt);
}

TEST_CASE("anime SDR output: OLED true black applies (A41-07)", "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  REQUIRE(gpu.grade->set_looks(std::array<const CubeLut*, kLookSlots>{}));
  GradeParams params = player_params(1000.0);
  sdr_tonemap(params);
  params.sdr_gamma = 2.2;
  const std::vector<std::uint16_t> source = sdr_ramp(0.25, 1.0, 1.0);  // codes from 0 to 0.25
  const std::vector<Rgb> plain = graded_codes(gpu, source, params);
  // The thresholds, in nits of the PQ image that the last pass brings back to SDR: codes 0.02 and 0.06.
  params.black_lo = params.tm_white * std::pow(0.02, 2.2);
  params.black_hi = params.tm_white * std::pow(0.06, 2.2);
  const std::vector<Rgb> black = graded_codes(gpu, source, params);
  const auto code = [](std::size_t x) { return 0.25 * static_cast<double>(x + 1) / kSide; };
  for (std::size_t x = 0; x < black.size(); ++x) {
    if (code(x) < 0.015) CHECK(black[x][0] < 1e-3);
    if (code(x) > 0.09) CHECK(std::abs(black[x][0] - plain[x][0]) < 4e-3);
  }
}

// The stack reduced to a table deviated from the stack walked LUT by LUT. The measurement gives the old
// table's gap in 10-bit PQ codes, on the colors the player presents to it: an SDR BT.709 image (grid of 48³
// codes, gamma 2.4) lifted to 233 nits of white and put into PQ BT.2020.
TEST_CASE("measure: deviation of the composed table from the exact stack", "[.measure]") {
  const Pile pile;
  constexpr std::array<std::array<double, 3>, 3> kTo2020{{{0.6274040, 0.3292820, 0.0433136},
                                                          {0.0690970, 0.9195400, 0.0113612},
                                                          {0.0163916, 0.0880132, 0.8955950}}};
  for (const int size : {65, 129}) {
    const CubeLut table = compose_luts(pile.luts, pile.mixes, size);
    std::vector<double> gaps;
    constexpr int kSteps = 48;
    for (int b = 0; b < kSteps; ++b)
      for (int g = 0; g < kSteps; ++g)
        for (int r = 0; r < kSteps; ++r) {
          std::array<double, 3> lin{};
          const std::array<int, 3> rgb{r, g, b};
          for (std::size_t ch = 0; ch < 3; ++ch)
            lin[ch] = std::pow((rgb[ch] + 0.5) / kSteps, 2.4) * 203.0 * kAnimeLift;
          std::array<float, 3> c{};
          for (std::size_t ch = 0; ch < 3; ++ch)
            c[ch] = static_cast<float>(
                pq::from_nits(kTo2020[ch][0] * lin[0] + kTo2020[ch][1] * lin[1] + kTo2020[ch][2] * lin[2]));
          const std::array<float, 3> exact = sample_chain(pile.chain(), c);
          const std::array<float, 3> approx = sample_lut(table, c);
          for (std::size_t ch = 0; ch < 3; ++ch)
            gaps.push_back(1023.0 * std::abs(static_cast<double>(exact[ch]) - approx[ch]));
        }
    std::ranges::sort(gaps);
    double sum = 0.0;
    for (const double gap : gaps) sum += gap;
    std::printf(
        "table of %3d points: maximal deviation %5.1f 10-bit PQ codes, 99.9%% under %.1f, mean %.2f\n", size,
        gaps.back(), gaps[gaps.size() * 999 / 1000], sum / static_cast<double>(gaps.size()));
  }
}

TEST_CASE("look: the shader walks the stack LUT by LUT, without a composed table (A41-01)",
          "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile pile;
  REQUIRE(gpu.grade->set_looks(pile.luts));
  const CubeLut table = compose_luts(pile.luts, pile.mixes);  // what the hook read before
  // The look alone on a PQ image of SDR colors, stack read as an SDR LUT (look_pq at 0): all colors go
  // through it.
  GradeParams params = look_neutral();
  params.look_mixes = pile.mixes;
  for (const auto& [green, blue] : {std::pair{0.8, 0.6}, std::pair{0.35, 0.9}, std::pair{1.0, 1.0}}) {
    const std::vector<std::uint16_t> source = pq_of_sdr_ramp(1.0, green, blue);
    const std::vector<Rgb> out = graded_codes(gpu, source, params, true);
    const std::size_t row = static_cast<std::size_t>(kSide / 2) * kSide;
    double from_chain = 0.0;  // mean gap of the render to the walked stack, then to the old table
    double from_table = 0.0;
    for (std::size_t x = 8; x < out.size(); ++x) {
      // The path of an SDR LUT in the hook: the image in linear BT.709 nits (LUT white at 1, what exceeds set
      // aside), encoded at gamma 2.4, passed through the stack, then brought back to PQ BT.2020.
      std::array<double, 3> n2020{};
      for (std::size_t c = 0; c < 3; ++c) n2020[c] = pq_to_nits(source[(row + x) * 4 + c] / 65535.0);
      const std::array<double, 3> lin{
          ((1.6604910 * n2020[0]) - (0.5876411 * n2020[1]) - (0.0728499 * n2020[2])) / params.look_white,
          ((-0.1245505 * n2020[0]) + (1.1328999 * n2020[1]) - (0.0083494 * n2020[2])) / params.look_white,
          ((-0.0181508 * n2020[0]) - (0.1005789 * n2020[1]) + (1.1187297 * n2020[2])) / params.look_white};
      const double over = std::max({lin[0], lin[1], lin[2], 1.0});
      std::array<float, 3> in{};
      for (std::size_t c = 0; c < 3; ++c)
        in[c] = static_cast<float>(std::pow(std::max(lin[c], 0.0) / over, 1.0 / 2.4));
      const auto codes = [&](const std::array<float, 3>& looked) {
        std::array<double, 3> n709{};
        for (std::size_t c = 0; c < 3; ++c)
          n709[c] = std::pow(std::max(static_cast<double>(looked[c]), 0.0), 2.4) * over * params.look_white;
        return std::array<double, 3>{
            nits_to_pq((0.6274040 * n709[0]) + (0.3292820 * n709[1]) + (0.0433136 * n709[2])),
            nits_to_pq((0.0690970 * n709[0]) + (0.9195400 * n709[1]) + (0.0113612 * n709[2])),
            nits_to_pq((0.0163916 * n709[0]) + (0.0880132 * n709[1]) + (0.8955950 * n709[2]))};
      };
      const std::array<double, 3> exact = codes(sample_chain(pile.chain(), in));
      const std::array<double, 3> approx = codes(sample_lut(table, in));
      for (std::size_t c = 0; c < 3; ++c) {
        from_chain += std::abs(out[x][c] - exact[c]);
        from_table += std::abs(out[x][c] - approx[c]);
      }
    }
    const double count = 3.0 * static_cast<double>(out.size() - 8);
    INFO("green " << green << ", blue " << blue << ": mean deviation from the stack " << from_chain / count
                  << ", from the 65-point table " << from_table / count);
    // Four codes out of 1,023 on average: eleven GPU trilinear lookups, with 8-bit weights, on a test stack
    // that folds highlights toward black (slope up to 10 in PQ codes, where the gap happens).
    CHECK(from_chain / count < 4e-3);
    CHECK(from_chain < from_table);
  }
  // A strength changes without re-reading the hook: the //!PARAM follows, the image too.
  const pl_hook* before = gpu.grade->hooks()[1];
  params.look_mixes[1] = 0.25;
  gpu.grade->set_params(params);
  CHECK(gpu.grade->hooks()[1] == before);
}

}  // namespace kirari::render
