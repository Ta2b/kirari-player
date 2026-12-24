// Split of fused DistilDRBA (spec/drba_fused.h): reductions, shapes and buffers of the graph at 1088 × 1920;
// and its CPU reference (ref/drba_fused.h).
#include "kernels/ref/drba_fused.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "kernels/spec/distil_drba.h"
#include "kernels/spec/drba_fused.h"

namespace kirari::kernels {
namespace {

constexpr DrbaFusedPlan kNormal{.tail = 4};
constexpr DrbaFusedPlan kHalfFlow{.tail = 8};

TEST_CASE("The splits of DistilDRBA v2 lite are valid, others are not", "[kernels][drba_fused]") {
  static_assert(drba_fused_plan_valid(kNormal));
  static_assert(drba_fused_plan_valid(kHalfFlow));
  CHECK_FALSE(drba_fused_plan_valid({.tail = 0}));
  CHECK_FALSE(drba_fused_plan_valid({.tail = 2}));
  CHECK_FALSE(drba_fused_plan_valid({.tail = 6}));
  CHECK_FALSE(drba_fused_plan_valid({.tail = 16}));
  // The blocks' reductions: 16, 8, 4 (normal) or 32, 16, 8 (flow at scale 0.5).
  CHECK(drba_fused_reduce(kNormal, 0) == 16);
  CHECK(drba_fused_reduce(kNormal, 1) == 8);
  CHECK(drba_fused_reduce(kNormal, 2) == 4);
  CHECK(drba_fused_reduce(kHalfFlow, 0) == 32);
  CHECK(drba_fused_reduce(kHalfFlow, 2) == 8);
}

TEST_CASE("Fused DRBA: a padded size is taken when the residual layers of each block are whole",
          "[kernels][drba_fused]") {
  CHECK(drba_fused_size_valid(kNormal, 1088, 1920));
  CHECK(drba_fused_size_valid(kNormal, 576, 960));
  CHECK(drba_fused_size_valid(kNormal, kDrbaAlign, kDrbaAlign));
  // RIFE's multiple is not enough: 736 rows would be 11.5 for the layers of block 0.
  CHECK_FALSE(drba_fused_size_valid(kNormal, 736, 1280));
  CHECK_FALSE(drba_fused_size_valid(kNormal, 32, 64));
  CHECK_FALSE(drba_fused_size_valid(kNormal, 100, 128));
  CHECK_FALSE(drba_fused_size_valid(kNormal, 0, 64));
  CHECK_FALSE(drba_fused_size_valid({.tail = 3}, 64, 64));
  // The flow at scale 0.5 pads to a multiple of 128.
  CHECK(drba_fused_size_valid(kHalfFlow, 2176, 3840));
  CHECK_FALSE(drba_fused_size_valid(kHalfFlow, 192, 128));
}

TEST_CASE("The shapes of the block inputs and outputs are those of the graph at 1088 × 1920",
          "[kernels][drba_fused]") {
  // X0 58 × 68 × 120, X1 109 × 136 × 240, X2 109 × 272 × 480 ; Y0 52 × 34 × 60, Y1 52 × 68 × 120, Y2 52 × 136
  // × 240.
  const auto x = [](int k) { return drba_fused_x(kNormal, k, 1088, 1920); };
  const auto y = [](int k) { return drba_fused_y(kNormal, k, 1088, 1920); };
  CHECK(x(0).channels == 58);
  CHECK(x(0).height == 68);
  CHECK(x(0).width == 120);
  CHECK(x(1).channels == 109);
  CHECK(x(1).height == 136);
  CHECK(x(2).channels == 109);
  CHECK(x(2).height == 272);
  CHECK(x(2).width == 480);
  CHECK(y(0).channels == 52);
  CHECK(y(0).height == 34);
  CHECK(y(0).width == 60);
  CHECK(y(1).height == 68);
  CHECK(y(2).height == 136);
  CHECK(y(2).width == 240);
  // In 4K at half flow (2176 × 3840), the blocks see the same sizes as at 1088 × 1920.
  CHECK(drba_fused_x(kHalfFlow, 2, 2176, 3840).height == 272);
  CHECK(drba_fused_x(kHalfFlow, 0, 2176, 3840).width == 120);
  CHECK(drba_fused_y(kHalfFlow, 2, 2176, 3840).width == 240);
}

TEST_CASE("Fused DRBA: the buffer layout, aligned, without overlap, in order", "[kernels][drba_fused]") {
  const DrbaFusedLayout layout = drba_fused_layout(kNormal, 1088, 1920);
  std::size_t end = 0;
  for (int k = 0; k < kDrbaFusedBlocks; ++k) {
    const auto i = static_cast<std::size_t>(k);
    CHECK(layout.x[i] == end);
    CHECK(layout.x[i] % 256 == 0);
    end += drba_fused_align(static_cast<std::size_t>(drba_fused_x(kNormal, k, 1088, 1920).elements()) * 2);
    CHECK(layout.y[i] == end);
    CHECK(layout.y[i] % 256 == 0);
    end += drba_fused_align(static_cast<std::size_t>(drba_fused_y(kNormal, k, 1088, 1920).elements()) * 2);
  }
  CHECK(layout.bytes == end);
  // About 41 MB at 1088 × 1920 (X2: 28.5 MB), no more.
  CHECK(layout.bytes < std::size_t{40} << 20U);
  CHECK(layout.bytes > std::size_t{30} << 20U);
  // The encoder reads and writes in X2: its 9 + 48 planes are multiples of 16 bytes.
  const std::size_t plane = std::size_t{272} * 480;
  CHECK((kDrbaFusedImagePlanes * plane * 2) % 16 == 0);
  CHECK((std::size_t{kDrbaFusedImagePlanes + kDrbaFusedEncodePlanes} <= std::size_t{kDrbaFusedNextChannels}));
}

// --- The reference ---

constexpr int kHeight = 64;
constexpr int kWidth = 128;

// Three images of values all different, their encodings, blocks whose outputs are zeros.
ref::DrbaFusedState still(const DrbaFusedPlan& plan, double instant) {
  ref::DrbaFusedState state{.plan = plan, .height = kHeight, .width = kWidth, .instant = instant};
  const auto fill = [](std::vector<double>& to, std::size_t count, double step) {
    for (std::size_t i = 0; i < count; ++i) to.push_back(std::fmod(static_cast<double>(i) * step, 1.0));
  };
  const auto area = static_cast<std::size_t>(kHeight * kWidth);
  fill(state.images, 9 * area, 0.37);
  fill(state.encode, 48 * area / static_cast<std::size_t>(plan.tail * plan.tail), 0.53);
  for (int k = 0; k < kDrbaFusedBlocks; ++k)
    state.y.emplace_back(static_cast<std::size_t>(drba_fused_y(plan, k, kHeight, kWidth).elements()), 0.0);
  return state;
}

// The plane of an input that has several.
std::vector<double> plane_of(const std::vector<double>& x, const DrbaFusedDims& dims, int plane) {
  const std::ptrdiff_t area = std::ptrdiff_t{dims.height} * dims.width;
  return {x.begin() + plane * area, x.begin() + (plane + 1) * area};
}

TEST_CASE("The reference of DistilDRBA reduces an image to the mean of the four pixels around each centre",
          "[kernels][drba_fused]") {
  const ref::DrbaFusedState state = still(kNormal, 0.25);
  for (int k = 0; k < kDrbaFusedBlocks; ++k) {
    const int s = drba_fused_reduce(kNormal, k), h = kHeight / s, w = kWidth / s;
    const std::vector<double> images = ref::drba_fused_images(state, s);
    REQUIRE(images.size() == static_cast<std::size_t>(9 * h * w));
    for (int c = 0; c < 9; ++c)
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
          double sum = 0.0;
          for (int i = 0; i < 4; ++i)
            sum += state.images[static_cast<std::size_t>((c * kHeight + s * y + s / 2 - i / 2) * kWidth +
                                                         s * x + s / 2 - i % 2)];
          CHECK(images[static_cast<std::size_t>((c * h + y) * w + x)] == Catch::Approx(sum / 4.0));
        }
  }
}

TEST_CASE("The reference of DistilDRBA: a zero flow leaves the images in place, on either side of ½",
          "[kernels][drba_fused]") {
  for (const DrbaFusedPlan& plan : {kNormal, kHalfFlow}) {
    for (const double instant : {0.375, 0.5, 0.75}) {
      const ref::DrbaFusedState state = still(plan, instant);
      const int side = instant < 0.5 ? 0 : 2;
      for (int k = 0; k < kDrbaFusedBlocks; ++k) {
        const DrbaFusedDims dims = drba_fused_x(plan, k, kHeight, kWidth);
        const std::vector<double> x = ref::drba_fused_block_input(state, k);
        REQUIRE(x.size() == static_cast<std::size_t>(dims.elements()));
        const auto constant = [&](int plane, double value) {
          return std::ranges::all_of(plane_of(x, dims, plane), [value](double v) { return v == value; });
        };
        CHECK(constant(k == 0 ? 57 : kDrbaFusedTimeChannel, 2.0 * instant));
        if (k == 0) continue;
        for (int c = 0; c < 3; ++c) {
          CHECK(plane_of(x, dims, 57 + c) == plane_of(x, dims, 3 + c));
          CHECK(plane_of(x, dims, 60 + c) == plane_of(x, dims, 3 * side + c));
        }
        for (int c = 0; c < 16; ++c) {
          CHECK(plane_of(x, dims, 63 + c) == plane_of(x, dims, 25 + c));
          CHECK(plane_of(x, dims, 79 + c) == plane_of(x, dims, 9 + 16 * side + c));
        }
        for (int c = 96; c < kDrbaFusedNextChannels; ++c) CHECK(constant(c, 0.0));
      }
      const ref::DrbaFusedMotion end = ref::drba_fused_motion(state);
      const std::vector<double> image = ref::drba_fused_image(state, end);
      const auto area = static_cast<std::size_t>(kHeight * kWidth);
      CHECK(std::ranges::all_of(end.flow, [](double v) { return v == 0.0; }));
      CHECK(std::ranges::all_of(end.mask, [](double v) { return v == 0.5; }));
      double worst = 0.0;
      for (std::size_t i = 0; i < 3 * area; ++i)
        worst = std::max(
            worst, std::abs(image[i] - 0.5 * (state.images[3 * area + i] +
                                              state.images[static_cast<std::size_t>(side) * 3 * area + i])));
      CHECK(worst < 1e-12);
    }
  }
}

TEST_CASE("The reference of DistilDRBA: a flow counts in pixels of its block, doubled for the next one",
          "[kernels][drba_fused]") {
  constexpr double kFlow[] = {1.5, -0.5, -1.0, 2.0};  // NOLINT(modernize-avoid-c-arrays)
  ref::DrbaFusedState state = still(kNormal, 0.75);
  // The first block, then the last one, give the same flow everywhere, and a mask that keeps the middle.
  for (const std::size_t k : {std::size_t{0}, std::size_t{2}}) {
    const DrbaFusedDims dims = drba_fused_y(kNormal, static_cast<int>(k), kHeight, kWidth);
    for (std::size_t i = 0; i < static_cast<std::size_t>(20 * dims.height * dims.width); ++i) {
      const std::size_t c = i / static_cast<std::size_t>(4 * dims.height * dims.width);
      state.y[k][i] = c < 4 ? kFlow[c] : 40.0;
    }
  }
  const DrbaFusedDims dims = drba_fused_x(kNormal, 1, kHeight, kWidth);
  const std::vector<double> x = ref::drba_fused_block_input(state, 1);
  const auto value = [&](int plane, int row, int column) {
    return x[static_cast<std::size_t>((plane * dims.height + row) * dims.width + column)];
  };
  for (int c = 0; c < 4; ++c) CHECK(value(105 + c, 3, 5) == Catch::Approx(2.0 * kFlow[c]));
  CHECK(value(96, 3, 5) == 40.0);
  // Three pixels to the right and one up; two to the left and four down.
  CHECK(value(57, 3, 5) == Catch::Approx(value(3, 2, 8)));
  CHECK(value(60, 3, 5) == Catch::Approx(value(6, 7, 3)));
  CHECK(value(63 + 9, 3, 5) == Catch::Approx(value(25 + 9, 2, 8)));
  // Beyond the border, its pixels are repeated.
  CHECK(value(57, 0, dims.width - 1) == Catch::Approx(value(3, 0, dims.width - 1)));
  // At the end, in pixels of the image: four times more.
  const ref::DrbaFusedMotion end = ref::drba_fused_motion(state);
  const auto area = static_cast<std::size_t>(kHeight * kWidth);
  const std::size_t at = std::size_t{20} * kWidth + 40;
  for (std::size_t c = 0; c < 4; ++c) CHECK(end.flow[c * area + at] == Catch::Approx(4.0 * kFlow[c]));
  CHECK(ref::drba_fused_image(state, end)[at] ==
        Catch::Approx(state.images[3 * area + std::size_t{18} * kWidth + 46]));
}

}  // namespace
}  // namespace kirari::kernels
