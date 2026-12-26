// Keep poses on GMFSS (kernels/spec/gmfss_poses.h): the instant that each scaled motion gives its points, the
// ratios of a pair on both grids, and the three levels.
#include "kernels/ref/gmfss_poses.h"

#include <array>
#include <cmath>
#include <limits>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "kernels/ref/gmfss.h"
#include "kernels/spec.h"

using namespace kirari::kernels;
using Catch::Matchers::WithinAbs;

namespace {

ref::SplatMotion uniform(int w, int h, float fx, float fy, float z) {
  return {.planes = {PlaneF(w, h, fx), PlaneF(w, h, fy), PlaneF(w, h, z)}};
}

}  // namespace

TEST_CASE("The scale of a side puts its points at the instant of their pose", "[kernels][gmfss][poses]") {
  for (const float t : {0.1F, 0.25F, 0.49F, 0.5F, 0.6F, 0.9F}) {
    for (const float r : {0.0F, 0.2F, 0.5F, 0.8F, 1.0F}) {
      CAPTURE(t, r);
      const GmfssPoseScale a = gmfss_pose_scale(0, t);
      const GmfssPoseScale b = gmfss_pose_scale(1, t);
      CHECK_THAT(gmfss_side_time(0, t) * (a.offset + a.gain * r), WithinAbs(pose_time(t, r), 1e-6));
      CHECK_THAT(gmfss_side_time(1, t) * (b.offset + b.gain * r), WithinAbs(1.0F - pose_time(t, r), 1e-6));
    }
  }
}

TEST_CASE("The same step as in the previous pair leaves the motions alone", "[kernels][gmfss][poses]") {
  // 3 pixels to the right in each pair; from b, back to the left.
  const ref::SplatMotion before = uniform(8, 8, -3.0F, 0.0F, 0.0F);
  const ref::SplatMotion from_a = uniform(8, 8, 3.0F, 0.0F, -2.0F);
  const ref::SplatMotion from_b = uniform(8, 8, -3.0F, 0.0F, 12.0F);
  const auto ratios = ref::gmfss_pose_ratios(&before, from_a, from_b);
  REQUIRE(ratios);
  for (const PlaneF& plane : *ratios)
    for (const float r : plane.data) CHECK_THAT(r, WithinAbs(0.5, 1e-6));
  for (const int side : {0, 1}) {
    const ref::SplatMotion& motion = side == 0 ? from_a : from_b;
    const auto posed = ref::gmfss_pose_motion(*ratios, motion, side, 0.3F);
    REQUIRE(posed);
    CHECK_THAT(posed->planes[0].at(4, 4), WithinAbs(motion.planes[0].at(4, 4), 1e-5));
    // The metric is clamped first.
    CHECK_THAT(posed->planes[2].at(4, 4), WithinAbs(side == 0 ? -2.0 : 10.0, 1e-5));
  }
}

TEST_CASE("After a held drawing, the point waits for the middle then lands", "[kernels][gmfss][poses]") {
  const ref::SplatMotion from_a = uniform(8, 8, 4.0F, 3.0F, 0.0F);
  const ref::SplatMotion from_b = uniform(8, 8, -4.0F, -3.0F, 0.0F);
  const auto ratios = ref::gmfss_pose_ratios(nullptr, from_a, from_b);
  REQUIRE(ratios);
  CHECK((*ratios)[0].at(2, 2) < 0.003F);
  for (const float t : {0.25F, 0.75F}) {
    CAPTURE(t);
    const auto a = ref::gmfss_pose_motion(*ratios, from_a, 0, t);
    const auto b = ref::gmfss_pose_motion(*ratios, from_b, 1, t);
    REQUIRE(a);
    REQUIRE(b);
    const float reached = t < 0.5F ? 0.0F : 1.0F;
    CHECK_THAT(gmfss_side_time(0, t) * a->planes[0].at(2, 2), WithinAbs(4.0F * reached, 0.02));
    CHECK_THAT(gmfss_side_time(1, t) * b->planes[0].at(2, 2), WithinAbs(-4.0F * (1.0F - reached), 0.02));
  }
}

TEST_CASE("A point of b takes the ratio of the point of a it comes from", "[kernels][gmfss][poses]") {
  // The left half of a was held, the right half moved as much; b's points come from two pixels to the left,
  // and from half a pixel more on the first row.
  ref::SplatMotion before = uniform(8, 4, 0.0F, 0.0F, 0.0F);
  for (int y = 0; y < 4; ++y)
    for (int x = 4; x < 8; ++x) before.planes[0].at(x, y) = -2.0F;
  ref::SplatMotion from_b = uniform(8, 4, -2.0F, 0.0F, 0.0F);
  from_b.planes[0].at(6, 0) = -2.5F;
  from_b.planes[1].at(1, 1) = std::numeric_limits<float>::quiet_NaN();  // read on the first row
  const auto ratios = ref::gmfss_pose_ratios(&before, uniform(8, 4, 2.0F, 0.0F, 0.0F), from_b);
  REQUIRE(ratios);
  const float held = pose_ratio(0.0F, 2.0F);
  CHECK_THAT((*ratios)[1].at(5, 1), WithinAbs(held, 1e-6));
  CHECK_THAT((*ratios)[1].at(6, 1), WithinAbs(0.5, 1e-6));
  CHECK_THAT((*ratios)[1].at(6, 0), WithinAbs((held + 0.5F) / 2.0F, 1e-6));
  CHECK_THAT((*ratios)[1].at(1, 1), WithinAbs(held, 1e-6));
}

TEST_CASE("A smaller level takes the mean of the ratios it covers", "[kernels][gmfss][poses]") {
  const int square = GENERATE(1, 2, 4);
  CAPTURE(square);
  ref::GmfssRatios ratios{PlaneF(8, 8), PlaneF(8, 8)};
  for (int y = 0; y < 8; ++y)
    for (int x = 0; x < 8; ++x) ratios[1].at(x, y) = static_cast<float>(x + 8 * y) / 64.0F;
  const auto posed = ref::gmfss_pose_motion(ratios, uniform(8 / square, 8 / square, 1.0F, -2.0F, 3.0F), 1,
                                            0.5F);  // twice the ratio
  REQUIRE(posed);
  // Second point of the second row.
  const float mean = (static_cast<float>(square) + static_cast<float>(square - 1) / 2.0F) * 9.0F / 64.0F;
  CHECK_THAT(posed->planes[0].at(1, 1), WithinAbs(2.0F * mean, 1e-6));
  CHECK_THAT(posed->planes[1].at(1, 1), WithinAbs(-4.0F * mean, 1e-6));
  CHECK_THAT(posed->planes[2].at(1, 1), WithinAbs(6.0F * mean, 1e-6));
}

TEST_CASE("The poses of GMFSS refuse what is outside the contract", "[kernels][gmfss][poses]") {
  const ref::SplatMotion motion = uniform(8, 8, 0.0F, 0.0F, 0.0F);
  const ref::SplatMotion other = uniform(8, 4, 0.0F, 0.0F, 0.0F);
  CHECK(ref::gmfss_pose_ratios(&other, motion, motion).error().code == ErrorCode::SizeMismatch);
  CHECK(ref::gmfss_pose_ratios(nullptr, motion, other).error().code == ErrorCode::SizeMismatch);
  const auto ratios = ref::gmfss_pose_ratios(nullptr, motion, motion);
  REQUIRE(ratios);
  CHECK(ref::gmfss_pose_motion(*ratios, other, 0, 0.5F).error().code == ErrorCode::SizeMismatch);
  CHECK(ref::gmfss_pose_motion(*ratios, motion, 2, 0.5F).error().code == ErrorCode::ParameterOutOfRange);
  CHECK(ref::gmfss_pose_motion(*ratios, motion, 0, 0.0F).error().code == ErrorCode::ParameterOutOfRange);
  CHECK(ref::gmfss_pose_motion(*ratios, motion, 0, 1.0F).error().code == ErrorCode::ParameterOutOfRange);
}
