#include "render/cube_lut.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <format>
#include <string>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

using Catch::Approx;

namespace kirari::render {
namespace {

std::string cube_text(int size, const std::string& header = "") {
  std::string text = header + std::format("LUT_3D_SIZE {}\n", size);
  const CubeLut identity = identity_lut(size);
  for (std::size_t i = 0; i < identity.rgb.size(); i += 3)
    text += std::format("{} {} {}\n", identity.rgb[i], identity.rgb[i + 1], identity.rgb[i + 2]);
  return text;
}

}  // namespace

TEST_CASE("an identity .cube is read back as is, R varying fastest", "[render][lut]") {
  const auto lut = parse_cube(cube_text(17, "# comment\nTITLE \"Neutral\"\n\n"));
  REQUIRE(lut);
  CHECK(lut->size == 17);
  CHECK(lut->title == "Neutral");
  CHECK(lut->rgb.size() == 17U * 17U * 17U * 3U);
  CHECK(lut->rgb[3] == Approx(1.0F / 16.0F));           // the second point: R advances one step
  CHECK(lut->rgb[3 * 17 + 1] == Approx(1.0F / 16.0F));  // G after 17 points
  CHECK(lut->rgb.size() == identity_lut(17).rgb.size());
}

TEST_CASE("DOMAIN_MIN and DOMAIN_MAX bound the input, not the output (P3.69)", "[render][lut]") {
  // The identity over the domain [0, 2] (OpenColorIO's reference: an input of 0.5 reads a quarter of the grid
  // and returns 0.5); the outputs stay the file's.
  std::string text = "DOMAIN_MIN 0 0 0\nDOMAIN_MAX 2 2 2\nLUT_3D_SIZE 17\n";
  for (int b = 0; b < 17; ++b)
    for (int g = 0; g < 17; ++g)
      for (int r = 0; r < 17; ++r) text += std::format("{} {} {}\n", r / 8.0, g / 8.0, b / 8.0);
  const auto lut = parse_cube(text);
  REQUIRE(lut);
  CHECK(lut->rgb[3 * 16] == Approx(2.0F));  // the last value of R, not brought back to 1
  const std::array<float, 3> out = sample_lut(*lut, {0.5F, 0.25F, 1.5F});
  CHECK(out[0] == Approx(0.5F));
  CHECK(out[1] == Approx(0.25F));
  CHECK(out[2] == Approx(1.5F));
}

TEST_CASE("named refusals: size, lines, numbers, 1D LUT, file size", "[render][lut]") {
  CHECK_FALSE(parse_cube(cube_text(16)));
  CHECK_FALSE(parse_cube(cube_text(66)));
  CHECK_FALSE(parse_cube("LUT_1D_SIZE 256\n0 0 0\n"));
  CHECK_FALSE(parse_cube("0 0 0\n"));  // data without LUT_3D_SIZE
  CHECK_FALSE(parse_cube(""));
  std::string short_text = cube_text(17);
  short_text.resize(short_text.size() - 40);
  CHECK_FALSE(parse_cube(short_text));                 // one line too few
  CHECK_FALSE(parse_cube(cube_text(17) + "0 0 0\n"));  // one line too many
  CHECK_FALSE(parse_cube(cube_text(17, "LUT_BOGUS 1\n")));
  std::string bad = cube_text(17);
  bad.replace(bad.rfind('\n', bad.size() - 2), 1, "\nx y z\n");
  CHECK_FALSE(parse_cube(bad));
  std::string nan = "LUT_3D_SIZE 17\n" + std::string(1, 'n') + "an 0 0\n";
  CHECK_FALSE(parse_cube(nan));
  CHECK_FALSE(parse_cube(std::string(kLutMaxBytes + 1, ' ')));
  CHECK_FALSE(parse_cube("DOMAIN_MIN 1 1 1\nDOMAIN_MAX 0 0 0\nLUT_3D_SIZE 17\n0 0 0\n"));
  // An infinite range ("inf" in the shader) or a near-zero one (0/0 at black).
  CHECK_FALSE(parse_cube("DOMAIN_MIN -3e38 -3e38 -3e38\nDOMAIN_MAX 3e38 3e38 3e38\nLUT_3D_SIZE 17\n0 0 0\n"));
  CHECK_FALSE(parse_cube("DOMAIN_MIN 0 0 0\nDOMAIN_MAX 1e-40 1e-40 1e-40\nLUT_3D_SIZE 17\n0 0 0\n"));
}

TEST_CASE("the texture block announces its size and carries 16 bytes per point", "[render][lut]") {
  const CubeLut lut = identity_lut(17);
  const std::string block = lut_texture_block(lut, "AJG_LUT");
  CHECK(block.starts_with("//!TEXTURE AJG_LUT\n//!SIZE 17 17 17\n//!FORMAT rgba32f\n"));
  std::size_t hex = 0;
  const std::size_t data = block.find("CLAMP\n") + 6;
  for (std::size_t i = data; i < block.size(); ++i)
    if (block[i] != '\n') ++hex;
  CHECK(hex == 17U * 17U * 17U * 32U);  // 4 components × 4 bytes × 2 digits
}

// The texture carries the nodes as they are. In half floats, a PQ LUT node rounded by up to 0.25 10-bit code
// (the four shipped LUTs), up to 2 codes over the 19-slot stack.
TEST_CASE("the texture block keeps each node to the bit (C41-02)", "[render][lut]") {
  CubeLut lut = identity_lut(2);
  lut.rgb.at(0) = 0.5126953F;  // a PQ code that half float rounds by 0.25 10-bit code
  lut.rgb.at(1) = 0.123456789F;
  lut.rgb.at(2) = 0.987654321F;
  const std::string block = lut_texture_block(lut, "AJG_LUT");
  const std::size_t data = block.find("CLAMP\n") + 6;
  const auto read = [&](std::size_t component) {
    std::uint32_t bits = 0;
    for (unsigned byte = 0; byte < 4U; ++byte) {
      const std::string pair = block.substr(data + (component * 8) + (byte * 2), 2);
      bits |= static_cast<std::uint32_t>(std::stoul(pair, nullptr, 16)) << (8U * byte);
    }
    return std::bit_cast<float>(bits);
  };
  for (std::size_t c = 0; c < 3; ++c) {
    INFO("component " << c);
    CHECK(read(c) == lut.rgb.at(c));
  }
  CHECK(read(3) == 1.0F);
}

}  // namespace kirari::render

namespace kirari::render {

TEST_CASE("an HDR LUT is recognized by its name or its title", "[render][lut][looks]") {
  CHECK(look_is_pq("HDR_grading_LUT_ver9.1.cube", ""));
  CHECK(look_is_pq("look.cube", "PQ Rec2020"));
  CHECK(look_is_pq("rec2020-warm.cube", ""));
  CHECK_FALSE(look_is_pq("teal-orange.cube", "Teal Orange"));
  CHECK_FALSE(look_is_pq("summer_2020.cube", ""));  // a date, not BT.2020
  CHECK(look_is_pq("Resolve_ST2084_look.cube", ""));
  CHECK_FALSE(look_is_pq("graphql.cube", ""));  // "pq" in the middle of a word
}

}  // namespace kirari::render

namespace kirari::render {

TEST_CASE("the black entries of a useless input gamut are copied from the valid neighbour", "[render][lut]") {
  CubeLut lut = identity_lut(17);
  const auto index = [&](std::size_t r, std::size_t g, std::size_t b) {
    return (b * 17U * 17U + g * 17U + r) * 3U;
  };
  // An invalid area: black output while the input is not (corner of the cube).
  for (std::size_t b = 12; b < 17; ++b)
    for (std::size_t g = 12; g < 17; ++g)
      for (std::size_t r = 12; r < 17; ++r)
        lut.rgb[index(r, g, b)] = lut.rgb[index(r, g, b) + 1] = lut.rgb[index(r, g, b) + 2] = 0.0F;
  const std::size_t filled = fill_unreachable(lut);
  CHECK(filled == 5U * 5U * 5U);
  CHECK(lut.rgb[index(16, 16, 16)] > 0.6F);  // copied from the valid periphery, no longer black
  CHECK(lut.rgb[index(14, 14, 14) + 1] > 0.6F);
  // Real black (the origin) and a LUT without an invalid area stay intact.
  CubeLut neutral = identity_lut(17);
  CHECK(fill_unreachable(neutral) == 0);
  CHECK(neutral.rgb == identity_lut(17).rgb);
}

}  // namespace kirari::render

namespace kirari::render {
namespace {

// A LUT of `size` points of a color function f.
template <typename F>
CubeLut lut_of(int size, F f) {
  CubeLut lut;
  lut.size = size;
  const float step = 1.0F / static_cast<float>(size - 1);
  for (int b = 0; b < size; ++b)
    for (int g = 0; g < size; ++g)
      for (int r = 0; r < size; ++r) {
        const std::array<float, 3> c =
            f(static_cast<float>(r) * step, static_cast<float>(g) * step, static_cast<float>(b) * step);
        lut.rgb.insert(lut.rgb.end(), c.begin(), c.end());
      }
  return lut;
}

float at(const CubeLut& lut, int r, int g, int b, int ch) {
  const auto un = [](int v) { return static_cast<std::size_t>(v); };
  return lut.rgb[((((un(b) * un(lut.size)) + un(g)) * un(lut.size) + un(r)) * 3) + un(ch)];
}

TEST_CASE("compose_luts: a 33-point LUT is rebuilt at 65 without deviation, blend included",
          "[render][lut]") {
  const CubeLut warm = lut_of(33, [](float r, float g, float b) {
    return std::array<float, 3>{std::sqrt(r), g * g, (b * 0.5F) + 0.25F};
  });
  const std::array<const CubeLut*, 2> luts{&warm, nullptr};
  const std::array<double, 2> mixes{0.5, 1.0};
  const CubeLut stack = compose_luts(luts, mixes);
  REQUIRE(stack.size == 65);
  // The even points of the 65 grid are those of the 33 grid.
  for (const int i : {0, 7, 19, 32}) {
    CHECK(at(stack, 2 * i, 2 * i, 2 * i, 0) ==
          Catch::Approx((at(warm, i, i, i, 0) + (static_cast<float>(i) / 32.0F)) * 0.5F).margin(1e-5));
  }
  // An odd point: the middle of two points of the coarse grid, like the trilinear lookup.
  CHECK(at(stack, 3, 0, 0, 0) ==
        Catch::Approx(((at(warm, 1, 0, 0, 0) + at(warm, 2, 0, 0, 0)) * 0.25F) + (3.0F / 64.0F * 0.5F))
            .margin(1e-5));
}

TEST_CASE("compose_luts: two LUTs chain in order, a zero intensity is skipped", "[render][lut]") {
  const CubeLut half = lut_of(
      17, [](float r, float g, float b) { return std::array<float, 3>{r * 0.5F, g * 0.5F, b * 0.5F}; });
  const CubeLut lift = lut_of(
      17, [](float r, float g, float b) { return std::array<float, 3>{std::min(r + 0.25F, 1.0F), g, b}; });
  const std::array<const CubeLut*, 3> luts{&half, &lift, &half};
  const CubeLut stack = compose_luts(luts, std::array<double, 3>{1.0, 1.0, 0.0});
  // White: halved, then raised by 0.25 in red; the third LUT, at 0, does not play.
  CHECK(at(stack, 64, 64, 64, 0) == Catch::Approx(0.75F));
  CHECK(at(stack, 64, 64, 64, 1) == Catch::Approx(0.5F));
  // Order matters: raising then halving would give 0.5 instead of 0.25 on a zero red.
  CHECK(at(stack, 0, 0, 0, 0) == Catch::Approx(0.25F));
  const CubeLut none = compose_luts(luts, std::array<double, 3>{0.0, 0.0, 0.0});
  CHECK(at(none, 32, 16, 48, 0) == Catch::Approx(0.5F));
  CHECK(at(none, 32, 16, 48, 2) == Catch::Approx(0.75F));
}

TEST_CASE("write_cube: the written LUT is read back within 1e-6, title and size included", "[render][lut]") {
  CubeLut lut;
  lut.size = 17;
  lut.title = "kirari anime HDR (composed stack)";
  lut.rgb.resize(17 * 17 * 17 * 3);
  for (std::size_t i = 0; i < lut.rgb.size(); ++i) lut.rgb[i] = static_cast<float>((i * 37) % 1000) / 999.0F;
  const auto back = parse_cube(write_cube(lut));
  REQUIRE(back);
  CHECK(back->size == 17);
  CHECK(back->title == lut.title);
  REQUIRE(back->rgb.size() == lut.rgb.size());
  for (std::size_t i = 0; i < lut.rgb.size(); ++i) CHECK(back->rgb[i] == Approx(lut.rgb[i]).margin(1e-6));
}

}  // namespace
}  // namespace kirari::render

namespace kirari::render {

TEST_CASE("F23-15: a zero written with a large exponent is a zero", "[render][lut]") {
  std::string text = cube_text(17);
  const std::size_t first = text.find('\n') + 1;  // the first node, black: "0 0 0"
  text.replace(first, text.find('\n', first) - first, "0e999 0.0e400 -0e999");
  const auto lut = parse_cube(text);
  REQUIRE(lut);
  CHECK(lut->rgb[0] == 0.0F);
  CHECK(lut->rgb[1] == 0.0F);
  CHECK(lut->rgb[2] == 0.0F);
}

}  // namespace kirari::render
