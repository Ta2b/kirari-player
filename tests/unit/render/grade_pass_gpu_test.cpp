// The grade's pass and its table (render/grade_pass.h) on the GPU: against the whole grade computed in double
// precision (grade_reference.h), and its way straight from a source against the renderer's.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <utility>
#include <vector>

#include "grade_chain_support.h"
#include "grade_reference.h"
#include "render/grade_params.h"

namespace {

using namespace kirari::render;
using namespace kirari::render::gpu_test;

// --- Images ---

std::uint16_t code16(double v) {
  return static_cast<std::uint16_t>(std::lround(std::clamp(v, 0.0, 1.0) * 65535.0));
}

// The nits of BT.2020 of BT.709 codes at gamma 2.4, white at 203 nits: the light the pass finds in them.
std::vector<Color> light_of(const std::vector<std::uint16_t>& pixels) {
  std::vector<Color> out(pixels.size() / 4);
  for (std::size_t i = 0; i < out.size(); ++i) {
    Color c{};
    for (std::size_t k = 0; k < 3; ++k) c[k] = 203.0 * std::pow(pixels[4 * i + k] / 65535.0, 2.4);
    out[i] = times(kTo2020, c);
  }
  return out;
}

// All the colors of an SDR image: a grid of 48³ codes, as images of kSide² pixels, the last one completed
// with the last color.
constexpr int kSteps = 48;
constexpr std::size_t kColors = static_cast<std::size_t>(kSteps) * kSteps * kSteps;
constexpr std::size_t kPixels = static_cast<std::size_t>(kSide) * kSide;

std::vector<std::uint16_t> color_grid(std::size_t first) {
  std::vector<std::uint16_t> px(kPixels * 4, 65535);
  for (std::size_t i = 0; i < kPixels; ++i) {
    std::size_t n = std::min(first + i, kColors - 1);
    for (std::size_t c = 0; c < 3; ++c, n /= kSteps)
      px[4 * i + c] = code16((static_cast<double>(n % kSteps) + 0.5) / kSteps);
  }
  return px;
}

// A drawing, with all that the grade treats apart: skins, skies, whites and nights side by side, slopes down
// to black, 8-bit steps, grain, thin lines. The flats do not follow the tiles of the pass.
std::vector<std::uint16_t> drawing(int width, int height) {
  constexpr std::array<std::array<double, 3>, 12> kTones{{{255, 199, 158},
                                                          {120, 180, 250},
                                                          {12, 14, 24},
                                                          {250, 250, 245},
                                                          {220, 30, 40},
                                                          {40, 160, 60},
                                                          {40, 30, 50},
                                                          {128, 128, 128},
                                                          {20, 60, 200},
                                                          {255, 170, 40},
                                                          {4, 4, 6},
                                                          {190, 150, 130}}};
  std::minstd_rand random(5);
  std::normal_distribution<double> grain(0.0, 1.5);
  std::vector<std::uint16_t> px(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4,
                                65535);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int cell = (x + 13) / 37 + 7 * ((y + 5) / 29);
      const std::array<double, 3>& tone = kTones.at(static_cast<std::size_t>(cell * 5) % kTones.size());
      const double share = cell % 4 == 1 ? ((x + 13) % 37) / 36.0 : 1.0;  // a slope from black
      const double noise = cell % 3 == 0 ? grain(random) : 0.0;
      const bool line = cell % 5 == 2 && (x + 2 * y) % 11 == 0;
      const std::size_t at =
          (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x)) * 4;
      for (std::size_t c = 0; c < 3; ++c)
        px[at + c] = code16(line ? 0.03 : std::round(tone[c] * share + noise) / 255.0);
    }
  }
  return px;
}

// --- Gaps ---

struct Gaps {
  double max = 0.0;
  double p999 = 0.0;
  double p99 = 0.0;
  double mean = 0.0;
};

Gaps gaps_of(std::vector<double> gaps) {
  std::ranges::sort(gaps);
  Gaps out{.max = gaps.back(), .p999 = gaps[gaps.size() * 999 / 1000], .p99 = gaps[gaps.size() * 99 / 100]};
  for (const double gap : gaps) out.mean += gap / static_cast<double>(gaps.size());
  return out;
}

Color color_at(const std::vector<std::uint16_t>& pixels, std::size_t i) {
  return {pixels[4 * i] / 65535.0, pixels[4 * i + 1] / 65535.0, pixels[4 * i + 2] / 65535.0};
}

void add_gaps(std::vector<double>& gaps, const std::vector<std::uint16_t>& image,
              const std::vector<Color>& exact, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) gaps.push_back(itp_gap(color_at(image, i), exact[i]));
}

void print(const char* what, const Gaps& g) {
  std::printf("%s: dE ITP %.2f at most, 99.9%% under %.2f, 99%% under %.2f, %.3f on average\n", what, g.max,
              g.p999, g.p99, g.mean);
}

// The player's settings on a 1,000-nit display.
GradeParams shipped_params(const Pile& pile) {
  GradeParams params = player_params(1000.0);
  params.look_mixes = pile.mixes;
  params.shadows = 0.5;
  params.white_level = 0.40;
  params.an_gamut = 1.0;
  params.an_vivid = true;
  return params;
}

ReferenceGrade reference_of(Gpu& gpu, const Pile& pile, const GradeParams& params) {
  gpu.grade->set_params(params);
  return {params, pile.luts, gpu.grade->output()};
}

// --- Against the double precision ---

TEST_CASE("grade pass: its table against the LUTs one after the other", "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile pile(0, 0, true);  // the player's 19 slots
  set_player_output(gpu, pile, 1000.0);
  GradeParams params = shipped_params(pile);
  params.look_clean = 0.0;  // each pixel on its own: the colors of the grid are not neighbors
  const ReferenceGrade reference = reference_of(gpu, pile, params);
  std::vector<double> gaps;
  for (std::size_t first = 0; first < kColors; first += kPixels) {
    const std::vector<std::uint16_t> source = color_grid(first);
    const std::vector<std::uint16_t> image =
        drawn_image(gpu, source, params, bt709_space(PL_COLOR_TRC_BT_1886), hdr_space());
    add_gaps(gaps, image, reference(light_of(source), kSide), std::min(kPixels, kColors - first));
  }
  const Gaps gap = gaps_of(std::move(gaps));
  print("every color", gap);
  // The worst is a night blue, where the edges of BT.709 and P3 meet in a corner between two nodes.
  CHECK(gap.max < 3.8);
  CHECK(gap.p999 < 2.2);
  CHECK(gap.p99 < 0.8);
  CHECK(gap.mean < 0.10);
  CHECK(gpu.grade->table_fills() == 1);  // one table for all these images
}

TEST_CASE("grade pass: a drawing, its grain and its edges", "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile pile(0, 0, true);
  set_player_output(gpu, pile, 1000.0);
  const auto against = [&](const char* what, const GradeParams& params, int width, int height) {
    const std::vector<std::uint16_t> source = drawing(width, height);
    const std::vector<std::uint16_t> image =
        drawn_image(gpu, source, params, bt709_space(PL_COLOR_TRC_BT_1886), hdr_space(), width, height);
    std::vector<double> gaps;
    add_gaps(gaps, image, reference_of(gpu, pile, params)(light_of(source), width), source.size() / 4);
    const Gaps gap = gaps_of(std::move(gaps));
    print(what, gap);
    INFO(what);
    CHECK(gap.max < 4.0);
    // With more saturation, a flat of that blue at 1.06.
    CHECK(gap.p99 < 1.2);
    CHECK(gap.mean < 0.17);
  };
  const GradeParams shipped = shipped_params(pile);
  against("shipped settings", shipped, kSide, kSide);
  against("an image under a tile", shipped, 21, 13);
  GradeParams vivid = shipped;
  vivid.an_punch = 0.3;
  vivid.an_chroma = 1.3;
  against("more contrast and saturation", vivid, kSide, 96);
  GradeParams oled = shipped;
  oled.black_lo = 0.002;
  oled.black_hi = 0.05;
  against("OLED true black", oled, kSide, kSide);
  GradeParams bright = shipped;
  bright.white_level = 0.8;
  against("surface white at 80 % of the peak", bright, kSide, 96);
  // The sliders of the LUTs: the table reads the stack at both strengths.
  GradeParams moved = shipped;
  moved.look_rest = pile.mixes;
  moved.look_mixes = Pile(60, -40, true).mixes;
  against("LUT contrast at 60, highlights at -40", moved, kSide, 96);
}

// --- The two ways in ---

TEST_CASE("grade pass: a source goes straight through as it does through the renderer", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile pile(0, 0, true);
  const std::vector<std::uint16_t> source = drawing(kSide, kSide);
  const auto same = [&](const char* what, const GradeParams& params, const pl_color_space& from,
                        const pl_color_space& to) {
    const std::vector<std::uint16_t> direct = drawn_image(gpu, source, params, from, to);
    const std::vector<std::uint16_t> renderer = hooked_image(gpu, source, params, from, to);
    double worst = 0.0;
    double sum = 0.0;
    for (std::size_t i = 0; i < kPixels; ++i) {
      const double gap = itp_gap(color_at(direct, i), color_at(renderer, i));
      worst = std::max(worst, gap);
      sum += gap;
    }
    std::printf("%s: straight and through the renderer, dE ITP %.2f at most, %.3f on average\n", what, worst,
                sum / kPixels);
    INFO(what);
    // The renderer's half floats and the powers of a CPU driver: the straight way is the closer to the
    // reference.
    CHECK(worst < 1.5);
    CHECK(sum / kPixels < 0.35);
  };
  set_player_output(gpu, pile, 1000.0);
  const GradeParams hdr = shipped_params(pile);
  for (const auto& [what, transfer] :
       {std::pair{"BT.1886 to HDR10", PL_COLOR_TRC_BT_1886}, std::pair{"sRGB to HDR10", PL_COLOR_TRC_SRGB},
        std::pair{"gamma 2.2 to HDR10", PL_COLOR_TRC_GAMMA22}})
    same(what, hdr, bt709_space(transfer), hdr_space());
  pl_color_space pal = bt709_space(PL_COLOR_TRC_BT_1886);
  pal.primaries = PL_COLOR_PRIM_BT_601_625;
  same("PAL primaries to HDR10", hdr, pal, hdr_space());
  // A display that says its black: a BT.1886 source without one takes it.
  pl_color_space lifted = hdr_space();
  lifted.hdr.min_luma = 0.05F;
  same("BT.1886 to an HDR10 display with a black of 0.05 nit", hdr, bt709_space(PL_COLOR_TRC_BT_1886),
       lifted);
  gpu.grade->set_kwin_match(std::nullopt);
  GradeParams sdr = hdr;
  sdr_tonemap(sdr);
  same("BT.1886 to an SDR display", sdr, bt709_space(PL_COLOR_TRC_BT_1886), sdr_space());
  same("gamma 2.2 to an SDR display", sdr, bt709_space(PL_COLOR_TRC_GAMMA22), sdr_space());
}

TEST_CASE("grade pass: what it leaves to the renderer", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  gpu.grade->set_params(player_params(1000.0));
  const pl_color_space film = bt709_space(PL_COLOR_TRC_BT_1886);
  CHECK(gpu.grade->takes(film, hdr_space()));
  CHECK_FALSE(gpu.grade->takes(pl_color_space_hdr10, hdr_space()));  // tones to map
  pl_color_space log = film;
  log.transfer = PL_COLOR_TRC_V_LOG;
  CHECK_FALSE(gpu.grade->takes(log, hdr_space()));
  // A wide gamut toward a BT.709 display: a gamut to map.
  pl_color_space wide = film;
  wide.primaries = PL_COLOR_PRIM_BT_2020;
  CHECK_FALSE(gpu.grade->takes(wide, sdr_space()));
  // The emitter detector is a hook of the renderer.
  set_player_output(gpu, Pile(), 1000.0);
  GradeParams emitters = player_params(1000.0);
  emitters.emit_strength = 1.0;
  gpu.grade->set_params(emitters);
  CHECK_FALSE(gpu.grade->takes(film, hdr_space()));
}

// --- The table's life ---

TEST_CASE("grade pass: its table is filled again when what it holds changes", "[render][gpu][chain]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const Pile pile(0, 0, true);
  // Without LUT nor compression, nothing to hold.
  GradeParams params = shipped_params(pile);
  const std::vector<std::uint16_t> source = drawing(64, 64);
  const auto image = [&] {
    return drawn_image(gpu, source, params, bt709_space(PL_COLOR_TRC_BT_1886), hdr_space(), 64, 64);
  };
  (void)image();
  CHECK(gpu.grade->table_fills() == 0);
  // An SDR output cuts the stack.
  set_player_output(gpu, pile, 1000.0);
  GradeParams sdr = params;
  sdr_tonemap(sdr);
  (void)drawn_image(gpu, source, sdr, bt709_space(PL_COLOR_TRC_BT_1886), sdr_space(), 64, 64);
  CHECK_FALSE(gpu.grade->look_active());
  CHECK(gpu.grade->table_fills() == 0);
  const std::vector<std::uint16_t> first = image();
  CHECK(gpu.grade->table_fills() == 1);
  // Its steps outside the table: deep blacks and true black.
  params.shadows = 0.2;
  params.black_lo = 0.002;
  params.black_hi = 0.05;
  (void)image();
  CHECK(gpu.grade->table_fills() == 1);
  // A strength of the stack, then the surfaces' white.
  params = shipped_params(pile);
  params.look_mixes[12] = 0.5;
  CHECK(image() != first);
  CHECK(gpu.grade->table_fills() == 2);
  params.white_level = 0.8;
  (void)image();
  CHECK(gpu.grade->table_fills() == 3);
  params = shipped_params(pile);
  CHECK(image() == first);
  CHECK(gpu.grade->table_fills() == 4);
}

}  // namespace
