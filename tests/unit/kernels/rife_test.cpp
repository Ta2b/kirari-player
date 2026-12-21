#include "kernels/ref/rife.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "kernels/spec.h"

using namespace kirari::kernels;
using Catch::Matchers::WithinAbs;

TEST_CASE("RIFE: centered mod-64 padding, even edges", "[rife]") {
  static_assert(rife_geometry(1280, 720).padded_height == 768);
  static_assert(rife_geometry(1280, 720).top == 24);
  const auto check = [](int w, int h, int pw, int ph, int left, int top) {
    const RifeGeometry g = rife_geometry(w, h);
    CHECK(g.padded_width == pw);
    CHECK(g.padded_height == ph);
    CHECK(g.left == left);
    CHECK(g.top == top);
  };
  check(1280, 720, 1280, 768, 0, 24);
  check(1920, 1080, 1920, 1088, 0, 4);
  check(3840, 2160, 3840, 2176, 0, 8);
  check(1440, 1080, 1472, 1088, 16, 4);
  check(720, 480, 768, 512, 24, 16);
  check(854, 480, 896, 512, 20, 16);  // (896 − 854) / 2 = 21, rounded down to even
  check(1366, 768, 1408, 768, 20, 0);
  check(64, 64, 64, 64, 0, 0);
}

TEST_CASE("RIFE: multiple of 128 (DistilDRBA at half flow), window read on the padded tensor", "[rife]") {
  constexpr int kAlign128 = 128;
  // 1080p: 1088 rows at the multiple of 64, 1152 at the multiple of 128.
  static_assert(rife_geometry(1920, 1080).padded_height == 1088);
  constexpr RifeGeometry wide = rife_geometry(1920, 1080, kAlign128);
  static_assert(wide.padded_width == 1920 && wide.padded_height == 1152 && wide.left == 0 && wide.top == 36);
  // 720p fits both multiples exactly.
  static_assert(rife_geometry(1280, 720, kAlign128).padded_height == 768);
  static_assert(rife_geometry(1280, 720, kAlign128).top == rife_geometry(1280, 720).top);
  // A backend reads the same window back from the tensor's size, without knowing the model.
  constexpr RifeGeometry read = rife_window(1920, 1080, 1920, 1152);
  static_assert(read.left == wide.left && read.top == wide.top && read.padded_height == wide.padded_height);
  const int w = GENERATE(1, 63, 640, 960, 1280, 1366, 1920, 3840);
  const int h = GENERATE(1, 64, 360, 540, 720, 1080, 2160);
  for (const int align : {kRifeAlign, kAlign128}) {
    const RifeGeometry g = rife_geometry(w, h, align);
    CHECK(g.padded_width % align == 0);
    CHECK(g.padded_height % align == 0);
    CHECK(rife_fits(w, h, g.padded_width, g.padded_height));
    const RifeGeometry again = rife_window(w, h, g.padded_width, g.padded_height);
    CHECK(again.left == g.left);
    CHECK(again.top == g.top);
  }
  // Too small, or not a multiple of 64: refused.
  CHECK_FALSE(rife_fits(1920, 1080, 1920, 1024));
  CHECK_FALSE(rife_fits(1920, 1080, 1920, 1100));
  CHECK_FALSE(rife_fits(0, 1080, 64, 1088));
}

TEST_CASE("RIFE: the crop takes the frame's window out of the padded output", "[rife]") {
  const RifeGeometry g = rife_geometry(100, 60);
  REQUIRE(g.left == 14);
  REQUIRE(g.top == 2);
  RgbImage padded(128, 64);
  for (PlaneF& plane : padded.planes) {
    for (int y = 0; y < 64; ++y) {
      for (int x = 0; x < 128; ++x) plane.at(x, y) = static_cast<float>(x + 128 * y);
    }
  }
  const auto back = ref::rife_crop(padded, g);
  REQUIRE(back);
  CHECK(back->width() == 100);
  CHECK(back->height() == 60);
  CHECK(back->planes[1].at(0, 0) == padded.planes[1].at(14, 2));
  CHECK(back->planes[2].at(99, 59) == padded.planes[2].at(113, 61));
}
TEST_CASE("RIFE: the 11 planes of the input", "[rife]") {
  const RgbImage a(128, 64, 0.25F);
  const RgbImage b(128, 64, 0.75F);
  const auto input = ref::rife_input(a, b, 0.5F);
  REQUIRE(input);
  REQUIRE(input->size() == kRifeInputChannels);
  const auto& planes = *input;
  CHECK(planes[kRifeChannelA].at(3, 3) == 0.25F);
  CHECK(planes[kRifeChannelB + 2].at(3, 3) == 0.75F);
  CHECK(planes[kRifeChannelTime].at(100, 50) == 0.5F);
  CHECK(planes[kRifeChannelMeshX].at(0, 7) == -1.0F);
  CHECK(planes[kRifeChannelMeshX].at(127, 7) == 1.0F);
  CHECK_THAT(planes[kRifeChannelMeshY].at(5, 32), WithinAbs(2.0 * 32 / 63 - 1, 1e-6));
  CHECK(planes[kRifeChannelStepX].at(9, 9) == 2.0F / 127.0F);
  CHECK(planes[kRifeChannelStepY].at(9, 9) == 2.0F / 63.0F);
}

TEST_CASE("RIFE: inputs outside the contract are refused", "[rife]") {
  CHECK(ref::rife_input(RgbImage(100, 64), RgbImage(100, 64), 0.5F).error().code ==
        ErrorCode::DimensionOutOfRange);
  CHECK(ref::rife_input(RgbImage(128, 64), RgbImage(64, 64), 0.5F).error().code == ErrorCode::SizeMismatch);
  CHECK(ref::rife_input(RgbImage(64, 64), RgbImage(64, 64), 1.5F).error().code ==
        ErrorCode::ParameterOutOfRange);
  RifeGeometry g = rife_geometry(100, 60);
  CHECK(ref::rife_crop(RgbImage(128, 128), g).error().code == ErrorCode::SizeMismatch);
  g.left = 30;
  CHECK(ref::rife_crop(RgbImage(128, 64), g).error().code == ErrorCode::ParameterOutOfRange);
}
