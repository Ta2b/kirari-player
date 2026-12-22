#include "kernels/ref/gmfss.h"

#include <cmath>
#include <limits>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "kernels/spec.h"

using namespace kirari::kernels;
using Catch::Matchers::WithinAbs;

namespace {

// A plane whose every sample is x + 10 y + offset.
PlaneF ramp(int w, int h, float offset) {
  PlaneF p(w, h);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) p.at(x, y) = static_cast<float>(x + 10 * y) + offset;
  }
  return p;
}

ref::SplatMotion uniform(int w, int h, float fx, float fy, float z) {
  return {.planes = {PlaneF(w, h, fx), PlaneF(w, h, fy), PlaneF(w, h, z)}};
}

}  // namespace

TEST_CASE("Without motion, the splat renders the source", "[kernels][gmfss]") {
  const std::vector<PlaneF> source{ramp(6, 4, 0.0F), ramp(6, 4, 0.5F)};
  for (const float s : {0.0F, 0.5F, 1.0F}) {
    auto out = ref::soft_splat(source, uniform(6, 4, 0.0F, 0.0F, 3.0F), s);
    REQUIRE(out);
    REQUIRE(out->size() == 2);
    for (std::size_t c = 0; c < 2; ++c) {
      for (std::size_t i = 0; i < source[c].data.size(); ++i)
        CHECK_THAT((*out)[c].data[i], WithinAbs(source[c].data[i], 1e-4));
    }
  }
}

TEST_CASE("A whole flow moves the source, the instant scales it", "[kernels][gmfss]") {
  const std::vector<PlaneF> source{ramp(8, 3, 1.0F)};
  // Flow of 4 pixels to the right, at s = 1/2: 2 pixels.
  auto out = ref::soft_splat(source, uniform(8, 3, 4.0F, 0.0F, 0.0F), 0.5F);
  REQUIRE(out);
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 8; ++x) {
      const float expected = x >= 2 ? source[0].at(x - 2, y) : 0.0F;  // nothing reaches the first two
      CHECK_THAT((*out)[0].at(x, y), WithinAbs(expected, 1e-4));
    }
  }
}

TEST_CASE("Two sources on one pixel mix by the softmax of their metric", "[kernels][gmfss]") {
  // Pixel 0 (value 2) stays; pixel 1 (value 6) moves back one pixel: both land on 0.
  PlaneF value(2, 1);
  value.at(0, 0) = 2.0F;
  value.at(1, 0) = 6.0F;
  ref::SplatMotion motion = uniform(2, 1, 0.0F, 0.0F, 0.0F);
  motion.planes[0].at(1, 0) = -1.0F;
  motion.planes[2].at(0, 0) = 1.0F;
  motion.planes[2].at(1, 0) = -1.0F;
  auto out = ref::soft_splat({value}, motion, 1.0F);
  REQUIRE(out);
  const double e1 = std::exp(1.0);
  const double em1 = std::exp(-1.0);
  CHECK_THAT((*out)[0].at(0, 0), WithinAbs((2.0 * e1 + 6.0 * em1) / (e1 + em1), 1e-5));
  CHECK_THAT((*out)[0].at(1, 0), WithinAbs(0.0, 1e-6));
}

TEST_CASE("Level 1 in two sources (frame, features) renders the splat of their concatenation",
          "[kernels][gmfss]") {
  // Version 2 export: the pair outputs the image (3 planes) and the features separately; each plane is
  // normalized by the weight of its own pixel, so two splats of the same motion in the slices of warped{k}_1
  // equal the splat of the 67 planes (here 3 + 4).
  const std::vector<PlaneF> image{ramp(9, 5, 0.0F), ramp(9, 5, 0.25F), ramp(9, 5, 0.5F)};
  const std::vector<PlaneF> features{ramp(9, 5, 1.0F), ramp(9, 5, -3.0F), ramp(9, 5, 7.5F), ramp(9, 5, 2.0F)};
  std::vector<PlaneF> joined = image;
  joined.insert(joined.end(), features.begin(), features.end());
  ref::SplatMotion motion = uniform(9, 5, 1.5F, -0.75F, 0.5F);
  motion.planes[2].at(3, 2) = -4.0F;
  motion.planes[0].at(4, 1) = 2.25F;
  for (const float s : {0.3F, 1.0F}) {
    const auto whole = ref::soft_splat(joined, motion, s);
    const auto first = ref::soft_splat(image, motion, s);
    const auto second = ref::soft_splat(features, motion, s);
    REQUIRE(whole);
    REQUIRE(first);
    REQUIRE(second);
    REQUIRE(whole->size() == first->size() + second->size());
    for (std::size_t c = 0; c < whole->size(); ++c) {
      const PlaneF& part = c < first->size() ? (*first)[c] : (*second)[c - first->size()];
      CHECK((*whole)[c].data == part.data);  // same addition order: bit for bit
    }
  }
}

TEST_CASE("Half a pixel shares the source between two neighbours", "[kernels][gmfss]") {
  PlaneF value(4, 1, 0.0F);
  value.at(1, 0) = 8.0F;
  ref::SplatMotion motion = uniform(4, 1, 0.0F, 0.0F, 0.0F);
  motion.planes[0].at(1, 0) = 0.5F;
  // Pixels 0, 2 and 3 stay in place, value 0: pixel 1 receives half of 8 alone (its weight is 1/2) and pixel
  // 2 half of 8 with all of pixel 2's 0.
  auto out = ref::soft_splat({value}, motion, 1.0F);
  REQUIRE(out);
  CHECK_THAT((*out)[0].at(1, 0), WithinAbs(8.0, 1e-5));
  CHECK_THAT((*out)[0].at(2, 0), WithinAbs(4.0 / 1.5, 1e-5));
}

TEST_CASE("A non-finite flow brings nothing", "[kernels][gmfss]") {
  const std::vector<PlaneF> source{PlaneF(3, 1, 5.0F)};
  ref::SplatMotion motion = uniform(3, 1, 0.0F, 0.0F, 0.0F);
  motion.planes[0].at(1, 0) = std::numeric_limits<float>::quiet_NaN();
  auto out = ref::soft_splat(source, motion, 1.0F);
  REQUIRE(out);
  CHECK_THAT((*out)[0].at(0, 0), WithinAbs(5.0, 1e-5));
  CHECK((*out)[0].at(1, 0) == 0.0F);
}

TEST_CASE("The splat refuses what is outside the contract", "[kernels][gmfss]") {
  const std::vector<PlaneF> source{PlaneF(4, 4)};
  CHECK(ref::soft_splat({}, uniform(4, 4, 0, 0, 0), 0.5F).error().code == ErrorCode::SizeMismatch);
  CHECK(ref::soft_splat(source, uniform(4, 3, 0, 0, 0), 0.5F).error().code == ErrorCode::SizeMismatch);
  CHECK(ref::soft_splat(source, uniform(4, 4, 0, 0, 0), 1.5F).error().code == ErrorCode::ParameterOutOfRange);
  CHECK(gmfss_side_time(0, 0.25F) == 0.25F);
  CHECK(gmfss_side_time(1, 0.25F) == 0.75F);
}

// The planes' fields are public: a second source plane or a motion plane that lies about its size is refused,
// not read beyond its samples.
TEST_CASE("The splat checks every plane's samples", "[kernels][gmfss]") {
  std::vector<PlaneF> source{PlaneF(4, 4), PlaneF(4, 4)};
  source[1].data.resize(3);
  CHECK(ref::soft_splat(source, uniform(4, 4, 0, 0, 0), 0.5F).error().code == ErrorCode::SizeMismatch);
  ref::SplatMotion motion = uniform(4, 4, 0, 0, 0);
  motion.planes[2].data.resize(5);
  CHECK(ref::soft_splat({PlaneF(4, 4)}, motion, 0.5F).error().code == ErrorCode::SizeMismatch);
}
