// The light, the hue and the saturation of colors in the HDR10 grade (kg_vivid, shaders/grade-table.glsl), on
// the shipped stack and settings of a 1,000-nit display: what the eye is meant to see, color by color. Their
// accuracy is checked with the rest of the table (grade_pass_gpu_test.cpp).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <span>
#include <vector>

#include <catch2/catch_approx.hpp>

#include "grade_chain_support.h"
#include "grade_reference.h"
#include "render/grade_params.h"

namespace {

using namespace kirari::render;
using namespace kirari::render::gpu_test;
using Catch::Approx;

// 8-bit SDR codes to displayed nits of BT.2020, each color a flat of kCell pixels.
struct Look {
  static constexpr int kCell = 16;
  static constexpr std::size_t kCells = static_cast<std::size_t>(kSide / kCell) * (kSide / kCell);
  Gpu gpu;
  Pile pile;
  GradeParams params = player_params(1000.0);

  explicit Look(int contrast = 0) : pile(contrast, 0, true) {
    require_device(gpu);
    REQUIRE(gpu.grade);
    set_player_output(gpu, pile, 1000.0);
    params.look_mixes = pile.mixes;
    params.look_rest = Pile(0, 0, true).mixes;
    params.white_level = 0.40;
    params.an_gamut = 1.0;
    params.an_vivid = true;
  }

  std::vector<Color> operator()(std::span<const Color> codes, const GradeParams& p) {
    REQUIRE(codes.size() <= kCells);
    pl_color_space sdr{};
    sdr.primaries = PL_COLOR_PRIM_BT_709;
    sdr.transfer = PL_COLOR_TRC_BT_1886;
    const auto cell = [](std::size_t x, std::size_t y) { return y / kCell * (kSide / kCell) + x / kCell; };
    std::vector<std::uint16_t> source(static_cast<std::size_t>(kSide) * kSide * 4, 65535);
    for (std::size_t y = 0; y < kSide; ++y)
      for (std::size_t x = 0; x < kSide; ++x)
        for (std::size_t c = 0; c < 3; ++c)
          source[(y * kSide + x) * 4 + c] = static_cast<std::uint16_t>(
              std::lround(codes[std::min(cell(x, y), codes.size() - 1)][c] / 255.0 * 65535.0));
    const std::vector<std::uint16_t> image = drawn_image(gpu, source, p, sdr, hdr_space());
    std::vector<Color> out(codes.size());
    for (std::size_t i = 0; i < out.size(); ++i) {
      const std::size_t x = i % (kSide / kCell) * kCell + kCell / 2;
      const std::size_t y = i / (kSide / kCell) * kCell + kCell / 2;
      for (std::size_t c = 0; c < 3; ++c) out[i][c] = pq::to_nits(image[(y * kSide + x) * 4 + c] / 65535.0);
    }
    return out;
  }
};

// Oklab hue (degrees) and chroma over lightness.
struct Tint {
  double hue = 0.0;
  double chroma = 0.0;
};
Tint tint(const Color& nits) {
  const Color q = each(times(kToOklabLms, nits), [](double v) { return std::cbrt(std::max(v, 0.0)); });
  const double l = 0.2104542553 * q[0] + 0.7936177850 * q[1] - 0.0040720468 * q[2];
  const double a = 1.9779984951 * q[0] - 2.4285922050 * q[1] + 0.4505937099 * q[2];
  const double b = 0.0259040371 * q[0] + 0.7827717662 * q[1] - 0.8086757660 * q[2];
  return {.hue = std::atan2(b, a) * 180.0 / std::numbers::pi, .chroma = std::hypot(a, b) / l};
}
// The same color, `share` times its chroma.
Color chroma_scaled(const Color& nits, double share) {
  const Color q = each(times(kToOklabLms, nits), [](double v) { return std::cbrt(std::max(v, 0.0)); });
  const double l = 0.2104542553 * q[0] + 0.7936177850 * q[1] - 0.0040720468 * q[2];
  return times(kFromOklabLms, each(q, [&](double v) {
                 const double root = l + (v - l) * share;
                 return root * root * root;
               }));
}
Color source_light(const Color& code) {
  return times(kTo2020, each(code, [](double v) { return 203.0 * std::pow(v / 255.0, 2.4); }));
}

TEST_CASE("HDR grade: every color gets the light of its level", "[render][gpu][chain]") {
  Look look;
  struct Tone {
    const char* name;
    Color code;
    double least, most;  // displayed nits
  };
  // Behind each range, what the stack and the compression alone made of the color.
  const std::array<Tone, 14> tones{{{"violet of magic", {170, 80, 255}, 100.0, 140.0},     // 45
                                    {"blue of magic", {60, 120, 255}, 100.0, 140.0},       // 45
                                    {"orange of a fire", {255, 140, 0}, 205.0, 250.0},     // 129
                                    {"red of a flame", {255, 60, 20}, 115.0, 170.0},       // 81
                                    {"blue sky", {90, 180, 245}, 200.0, 260.0},            // 155
                                    {"white light", {255, 255, 255}, 594.0, 606.0},        // 400
                                    {"white shirt", {243, 242, 236}, 470.0, 520.0},        // 375
                                    {"mid gray", {128, 128, 128}, 57.0, 63.0},             // 42
                                    {"skin in the shade", {224, 170, 150}, 190.0, 225.0},  // 184
                                    {"skin at dusk", {209, 136, 136}, 115.0, 140.0},       // 83
                                    {"tanned skin", {180, 120, 90}, 70.0, 90.0},           // 50
                                    {"pink hair", {200, 130, 165}, 115.0, 140.0},          // 78
                                    {"blue hair", {130, 147, 200}, 110.0, 135.0},          // 74
                                    {"green hair", {130, 200, 130}, 185.0, 235.0}}};       // 204
  std::vector<Color> codes;
  for (const Tone& tone : tones) codes.push_back(tone.code);
  const std::vector<Color> shown = look(codes, look.params);
  for (std::size_t i = 0; i < tones.size(); ++i) {
    CAPTURE(tones[i].name, luminance(shown[i]));
    CHECK(luminance(shown[i]) > tones[i].least);
    CHECK(luminance(shown[i]) < tones[i].most);
    CHECK(highest(shown[i]) < 1000.0);
  }
}

// Blood or night: equal gains for all took a third of its light from a red scene.
TEST_CASE("HDR grade: a dark vivid color shines more than a gray of its level", "[render][gpu][chain]") {
  Look look;
  std::vector<Color> codes;
  for (const double level : {60.0, 90.0, 130.0}) {
    codes.push_back({level, level, level});
    for (const Color& hue : {Color{1.0, 0.1, 0.1}, {0.1, 0.1, 1.0}, {0.6, 0.1, 1.0}})
      codes.push_back(scaled(hue, level));
  }
  const std::vector<Color> shown = look(codes, look.params);
  const auto gain = [&](std::size_t i) { return luminance(shown[i]) / luminance(source_light(codes[i])); };
  for (std::size_t i = 0; i < codes.size(); ++i) {
    CAPTURE(codes[i], gain(i), gain(i / 4 * 4));
    if (i % 4 != 0) CHECK(gain(i) > 1.2 * gain(i / 4 * 4));
  }
}

// The light the stack gave a pure red or blue stood still while the source rose by half, then jumped.
TEST_CASE("HDR grade: a dark red or blue brightens with the source", "[render][gpu][chain]") {
  Look look;
  constexpr std::size_t kSteps = 5;
  std::vector<Color> codes;
  for (const std::size_t channel : {std::size_t{0}, std::size_t{2}}) {
    for (const double level : {70.0, 140.0}) {
      for (std::size_t i = 0; i < kSteps; ++i) {
        Color code{};
        code[channel] = level;
        code[1] = level / 14.0 * static_cast<double>(i);
        codes.push_back(code);
      }
    }
  }
  const std::vector<Color> shown = look(codes, look.params);
  for (std::size_t first = 0; first < codes.size(); first += kSteps) {
    const auto rise = [&](const std::vector<Color>& light, std::size_t i) {
      return luminance(light[first + i]) / luminance(light[first]);
    };
    std::vector<Color> source;
    for (const Color& code : codes) source.push_back(source_light(code));
    for (std::size_t i = 1; i < kSteps; ++i) {
      CAPTURE(codes[first + i], rise(source, i), rise(shown, i));
      CHECK(rise(shown, i) > 1.0 + 0.5 * (rise(source, i) - 1.0));
      CHECK(rise(shown, i) < 1.0 + 1.5 * (rise(source, i) - 1.0) + 0.01);
    }
  }
}

// The stack turned a flame, a violet and a neon pink toward red or blue, by 8 to 13 degrees.
TEST_CASE("HDR grade: hues stay close to the source's", "[render][gpu][chain]") {
  Look look;
  const std::array<Color, 7> codes{{{255, 140, 0},
                                    {127, 0, 255},
                                    {92, 92, 230},
                                    {255, 60, 180},
                                    {230, 92, 161},
                                    {60, 200, 90},
                                    {110, 40, 40}}};
  const std::vector<Color> shown = look(codes, look.params);
  for (std::size_t i = 0; i < codes.size(); ++i) {
    const double turn = std::remainder(tint(shown[i]).hue - tint(source_light(codes[i])).hue, 360.0);
    CAPTURE(codes[i], turn);
    CHECK(std::abs(turn) < 1.0);
  }
}

// Stone and wood in the dark took 2.2 to 3 times their chroma, when the rest of the image took 1.5, a brown
// leather still 1.9 a little higher up: a wall and a chair turned blood red.
TEST_CASE("HDR grade: a dark dull color is not tinted more than the others", "[render][gpu][chain]") {
  Look look;
  const std::array<Color, 7> codes{
      {{48, 40, 36}, {36, 42, 46}, {50, 34, 28}, {42, 40, 48}, {44, 38, 30}, {66, 39, 39}, {64, 39, 31}}};
  const std::vector<Color> shown = look(codes, look.params);
  for (std::size_t i = 0; i < codes.size(); ++i) {
    const double gain = tint(shown[i]).chroma / tint(source_light(codes[i])).chroma;
    CAPTURE(codes[i], gain);
    CHECK(gain < 1.6);
    if (codes[i][0] > codes[i][2]) CHECK(gain < 1.4);  // the warm ones
  }
}

// The stack and the gamut expansion carried a sky or a night of neons past P3: the display cut them there,
// and their shades with them.
TEST_CASE("HDR grade: vivid colors stay within P3 and keep room for their shades", "[render][gpu][chain]") {
  Look look;
  constexpr std::size_t kSide3 = 6;
  std::vector<Color> codes{{72, 168, 232}, {88, 184, 232}, {24, 72, 88}, {24, 56, 88}, {40, 88, 104}};
  const std::size_t shades = codes.size();
  for (std::size_t i = 0; i < kSide3 * kSide3 * kSide3; ++i)
    codes.push_back(scaled({static_cast<double>(i % kSide3), static_cast<double>(i / kSide3 % kSide3),
                            static_cast<double>(i / kSide3 / kSide3)},
                           51.0));
  const std::vector<Color> shown = look(codes, look.params);
  for (std::size_t i = 0; i < codes.size(); ++i) {
    // The room for the shades: 2 % more chroma, still within P3.
    const Color color = i < shades ? chroma_scaled(shown[i], 1.02) : shown[i];
    CAPTURE(codes[i], color);
    CHECK(lowest(times(kToP3, color)) >= -0.006 * luminance(color));
  }
}

// "LUT contrast" removed or doubled: soft colors follow it, as they followed the stack.
TEST_CASE("HDR grade: the sliders of the LUTs move the saturation of soft colors", "[render][gpu][chain]") {
  const std::array<Color, 3> codes{{{134, 102, 90}, {120, 78, 99}, {78, 88, 120}}};
  const auto chromas = [&](int contrast) {
    Look look(contrast);
    std::vector<double> out;
    for (const Color& color : look(codes, look.params)) out.push_back(tint(color).chroma);
    return out;
  };
  const std::vector<double> rest = chromas(0);
  const std::vector<double> less = chromas(-100);
  const std::vector<double> more = chromas(100);
  for (std::size_t i = 0; i < codes.size(); ++i) {
    CAPTURE(codes[i], less[i] / rest[i], more[i] / rest[i]);
    CHECK(less[i] < 0.90 * rest[i]);
    CHECK(less[i] > 0.65 * rest[i]);
    CHECK(more[i] > 1.12 * rest[i]);
    CHECK(more[i] < 1.50 * rest[i]);
  }
}

// A color loses its saturation toward the core of a flame or of a beam: it may not lose light on the way.
TEST_CASE("HDR grade: a paler color of the same level is never clearly darker", "[render][gpu][chain]") {
  Look look;
  const std::array<Color, 8> hues{{{255, 26, 13},
                                   {255, 140, 0},
                                   {255, 217, 13},
                                   {26, 255, 77},
                                   {26, 230, 255},
                                   {26, 64, 255},
                                   {170, 80, 255},
                                   {255, 51, 178}}};
  constexpr int kSteps = 32;
  for (const double level : {1.0, 0.7}) {
    std::vector<Color> codes;
    for (const Color& hue : hues) {
      for (int i = 0; i < kSteps; ++i) {
        const double pale = static_cast<double>(i) / (kSteps - 1);
        codes.push_back(each(hue, [&](double v) { return level * std::lerp(v, 255.0, pale); }));
      }
    }
    const std::vector<Color> shown = look(codes, look.params);
    for (std::size_t h = 0; h < hues.size(); ++h) {
      double most = 0.0;
      for (std::size_t i = 0; i < kSteps; ++i) {
        const double y = luminance(shown[h * kSteps + i]);
        CAPTURE(level, h, i, y, most);
        CHECK(y > 0.97 * most);
        most = std::max(most, y);
      }
    }
  }
}

// A skin at dusk used to turn brick red: its chroma rose by 1.7, that of the lit skin beside it by 1.3.
TEST_CASE("HDR grade: a skin in the shade does not redden more than a lit one", "[render][gpu][chain]") {
  Look look;
  const std::array<Color, 4> codes{{{209, 136, 136}, {133, 81, 84}, {200, 150, 132}, {190, 30, 45}}};
  const std::vector<Color> shown = look(codes, look.params);
  const auto gain = [&](std::size_t i) {
    return tint(shown[i]).chroma / tint(source_light(codes[i])).chroma;
  };
  CAPTURE(gain(0), gain(1), gain(2), gain(3));
  CHECK(gain(2) < 1.45);
  CHECK(gain(0) < 1.55);
  CHECK(gain(1) < 1.55);
  CHECK(highest(shown[3]) > 3.0 * luminance(shown[3]));  // a red cloth stays a vivid red
}

}  // namespace
