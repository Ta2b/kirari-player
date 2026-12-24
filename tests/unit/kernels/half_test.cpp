#include "kernels/ref/half.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>

using namespace kirari::kernels;

TEST_CASE("fp16: exact values and rounding to even", "[half]") {
  CHECK(ref::float_to_half(0.0F) == 0x0000);
  CHECK(ref::float_to_half(-0.0F) == 0x8000);
  CHECK(ref::float_to_half(1.0F) == 0x3C00);
  CHECK(ref::float_to_half(-2.0F) == 0xC000);
  CHECK(ref::float_to_half(0.5F) == 0x3800);
  CHECK(ref::float_to_half(65504.0F) == 0x7BFF);  // largest finite
  CHECK(ref::round_to_half(1.0F / 3.0F) == 0.333251953125F);
  // 1 + 2^−11: halfway between 1 and 1 + 2^−10, goes to even (1).
  CHECK(ref::round_to_half(1.0F + 0x1p-11F) == 1.0F);
  // 1 + 3 × 2^−11: halfway, goes to even (1 + 2^−9).
  CHECK(ref::round_to_half(1.0F + 3.0F * 0x1p-11F) == 1.0F + 0x1p-9F);
  CHECK(ref::round_to_half(1.0F + 0x1p-11F + 0x1p-20F) == 1.0F + 0x1p-10F);
  // A carry passes into the exponent: 2 − 2^−12 rounds to 2.
  CHECK(ref::round_to_half(2.0F - 0x1p-12F) == 2.0F);
}

TEST_CASE("fp16: overflow, NaN and subnormals", "[half]") {
  CHECK(ref::float_to_half(65519.0F) == 0x7BFF);
  CHECK(ref::float_to_half(65520.0F) == 0x7C00);  // tie: to even, infinity
  CHECK(ref::float_to_half(1e9F) == 0x7C00);
  CHECK(ref::float_to_half(-std::numeric_limits<float>::infinity()) == 0xFC00);
  CHECK(std::isnan(ref::round_to_half(std::numeric_limits<float>::quiet_NaN())));
  CHECK(ref::round_to_half(0x1p-14F) == 0x1p-14F);  // smallest normal
  CHECK(ref::float_to_half(0x1p-24F) == 0x0001);    // smallest subnormal
  CHECK(ref::float_to_half(0x1p-25F) == 0x0000);    // tie with 0: to even
  CHECK(ref::float_to_half(1.5F * 0x1p-25F) == 0x0001);
  CHECK(ref::float_to_half(3.0F * 0x1p-25F) == 0x0002);  // 1.5 units: to even, 2
  CHECK(ref::round_to_half(0x1p-20F) == 0x1p-20F);
  CHECK(ref::float_to_half(0x1p-30F) == 0x0000);
  CHECK(ref::half_to_float(0x7C00) == std::numeric_limits<float>::infinity());
  CHECK(ref::half_to_float(0x8001) == -0x1p-24F);
}

TEST_CASE("fp16: exact round trip of every finite code", "[half]") {
  for (std::uint32_t code = 0; code < 0x10000U; ++code) {
    const auto bits = static_cast<std::uint16_t>(code);
    if ((bits & 0x7C00U) == 0x7C00U) continue;  // infinities and NaN
    REQUIRE(ref::float_to_half(ref::half_to_float(bits)) == bits);
  }
}

// The processor's conversion against ours, over every code, and over the floats around each of them and
// halfway to the next one, where the rounding changes. The lengths leave a rest to the last group.
TEST_CASE("fp16: a plane converted at once like each of its values", "[half]") {
  std::vector<std::uint16_t> codes(0x10000U);
  std::ranges::iota(codes, std::uint16_t{0});
  codes.push_back(0x3C00);
  std::vector<float> wide(codes.size());
  ref::halves_to_floats(codes, wide);
  std::vector<float> values;
  for (std::size_t i = 0; i < codes.size(); ++i) {
    const float one = ref::half_to_float(codes[i]);
    if (std::isnan(one))
      REQUIRE(std::isnan(wide[i]));
    else
      REQUIRE(std::bit_cast<std::uint32_t>(wide[i]) == std::bit_cast<std::uint32_t>(one));
    const float next = ref::half_to_float(static_cast<std::uint16_t>(codes[i] + 1U));
    const float half_way = one + (next - one) / 2.0F;
    for (const float v : {one, half_way})
      values.insert(values.end(), {std::nextafter(v, -INFINITY), v, std::nextafter(v, INFINITY)});
  }
  std::vector<std::uint16_t> halves(values.size());
  ref::floats_to_halves(values, halves);
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (std::isnan(values[i]))
      REQUIRE(std::isnan(ref::half_to_float(halves[i])));
    else
      REQUIRE(halves[i] == ref::float_to_half(values[i]));
  }
}

TEST_CASE("fp16: a frame rounded plane by plane", "[half]") {
  RgbImage image(2, 2, 1.0F / 3.0F);
  image.planes[1].at(1, 1) = 70000.0F;
  const RgbImage rounded = ref::round_to_half(image);
  CHECK(rounded.planes[0].at(0, 0) == 0.333251953125F);
  CHECK(std::isinf(rounded.planes[1].at(1, 1)));
}

// Taken from the tests of lower's former copy, which now uses this one.
TEST_CASE("fp16: decoding of subnormals, signed zero and NaN", "[half]") {
  CHECK(ref::half_to_float(0x0400) == 0x1p-14F);  // smallest normal
  CHECK(ref::half_to_float(0x0001) == 0x1p-24F);  // smallest subnormal
  CHECK(ref::half_to_float(0x03FF) == 1023.0F * 0x1p-24F);
  CHECK(std::signbit(ref::half_to_float(0x8000)));
  CHECK(std::isnan(ref::half_to_float(0x7E00)));
  // A NaN with only the low mantissa bits set stays a NaN.
  CHECK(std::isnan(ref::round_to_half(std::bit_cast<float>(0x7F80'0001U))));
  // A rounded subnormal can go up to the smallest normal.
  CHECK(ref::float_to_half(1023.5F * 0x1p-24F) == 0x0400);
  CHECK(ref::float_to_half(std::numeric_limits<float>::denorm_min()) == 0x0000);
  for (std::uint32_t code = 0x7C01; code <= 0x7FFFU; ++code) {
    REQUIRE(std::isnan(ref::round_to_half(ref::half_to_float(static_cast<std::uint16_t>(code)))));
  }
}

// A property independent of the algorithm: no fp16 neighbor is closer than the result.
TEST_CASE("fp16: the result is the nearest fp16", "[half]") {
  std::mt19937 rng(1234);
  std::uniform_real_distribution<float> exponent(-26.0F, 16.5F);
  std::uniform_real_distribution<float> mantissa(1.0F, 2.0F);
  for (int k = 0; k < 20000; ++k) {
    const float f = std::ldexp(mantissa(rng), static_cast<int>(exponent(rng)));
    const std::uint16_t h = ref::float_to_half(f);
    if (h == 0x7C00) {
      CHECK(f >= 65520.0F);
      continue;
    }
    const double chosen = std::abs(static_cast<double>(ref::half_to_float(h)) - f);
    for (const int step : {-1, 1}) {
      const int neighbour = static_cast<int>(h) + step;
      if (neighbour < 0 || neighbour >= 0x7C00) continue;
      const double other =
          std::abs(static_cast<double>(ref::half_to_float(static_cast<std::uint16_t>(neighbour))) - f);
      if (other < chosen) FAIL("f = " << f << ": nearer neighbour than " << h);
    }
  }
}
