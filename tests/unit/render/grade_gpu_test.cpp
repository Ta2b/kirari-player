// The LUT stack of the grade on the GPU: made-up LUTs whose effect is known, on synthetic PQ BT.2020 ramps,
// target identical to the source (no conversion, no dithering). A software Vulkan (lavapipe) is enough, which
// makes them run in CI; without any Vulkan device, they are skipped. The instance carries the validation
// layer according to tests/support/vulkan_validation.h: its errors, which libplacebo logs as "vk …", are
// recorded and fail the executable.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "grade_gpu_support.h"
#include "render/cube_lut.h"
#include "render/grade.h"

namespace kirari::render {

using namespace gpu_test;

namespace {

// Where the softened toe leaves the stack alone (RGB 48), on the ramps of these tests.
constexpr std::size_t kAboveToe = 48;

// Colors under the source's white, the LUT stack alone on them.
std::vector<Rgb> looked(Gpu& gpu, const GradeParams& params) {
  return graded_codes(gpu, pq_of_sdr_ramp(1.0, 0.8, 0.6), params);
}

double worst_gap(const std::vector<Rgb>& a, const std::vector<Rgb>& b, std::size_t from) {
  double worst = 0.0;
  for (std::size_t x = from; x < a.size(); ++x)
    for (std::size_t c = 0; c < 3; ++c) worst = std::max(worst, std::abs(a[x][c] - b[x][c]));
  return worst;
}

CubeLut inverted_lut() {
  CubeLut lut = identity_lut(17);
  for (float& value : lut.rgb) value = 1.0F - value;
  return lut;
}

}  // namespace

TEST_CASE("look: a LUT reads and returns PQ codes, the identity moves nothing", "[render][gpu][lut]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  GradeParams params = look_alone();
  const std::vector<Rgb> base = looked(gpu, params);
  // Without a LUT, the image goes through as it is, but for the renderer's half floats and the powers of a
  // CPU driver (0.0015).
  const std::vector<std::uint16_t> source = pq_of_sdr_ramp(1.0, 0.8, 0.6);
  for (std::size_t x = 0; x < base.size(); ++x)
    for (std::size_t c = 0; c < 3; ++c) CHECK(std::abs(base[x][c] - source[4 * x + c] / 65535.0) < 2e-3);
  const CubeLut neutral = identity_lut(33);
  REQUIRE(gpu.grade->set_looks({&neutral, nullptr, nullptr}));
  params.look_mixes[0] = 1.0;
  CHECK(worst_gap(looked(gpu, params), base, kAboveToe) < 1e-3);
}

TEST_CASE("look: an inverted LUT inverts the frame, a zero intensity leaves it", "[render][gpu][lut]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  GradeParams params = look_alone();
  const std::vector<Rgb> base = looked(gpu, params);
  const CubeLut inverted = inverted_lut();
  REQUIRE(gpu.grade->set_looks({&inverted, nullptr, nullptr}));
  params.look_mixes[0] = 1.0;
  const std::vector<Rgb> flipped = looked(gpu, params);
  for (std::size_t x = kAboveToe; x < flipped.size(); ++x)
    for (std::size_t c = 0; c < 3; ++c) CHECK(std::abs(flipped[x][c] - (1.0 - base[x][c])) < 2e-3);
  params.look_mixes[0] = 0.0;
  CHECK(looked(gpu, params) == base);  // to the bit
  REQUIRE(gpu.grade->set_looks(std::array<const CubeLut*, kLookSlots>{}));
  params.look_mixes[0] = 1.0;  // a slot without a LUT
  CHECK(looked(gpu, params) == base);
}

TEST_CASE("look: the LUTs chain in order, each at its strength", "[render][gpu][lut]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const std::vector<Rgb> base = looked(gpu, look_alone());
  const CubeLut inverted = inverted_lut();
  CubeLut darker = identity_lut(17);
  for (float& value : darker.rgb) value *= 0.5F;
  // The first slot and the last count alike: two inversions cancel out, one alone inverts.
  std::array<const CubeLut*, kLookSlots> luts{};
  luts[3] = &inverted;
  luts[kLookSlots - 1] = &inverted;
  REQUIRE(gpu.grade->set_looks(luts));
  GradeParams params = look_alone();
  params.look_mixes[3] = 1.0;
  params.look_mixes[kLookSlots - 1] = 1.0;
  CHECK(worst_gap(looked(gpu, params), base, kAboveToe) < 2e-3);
  const auto expect = [&](const std::vector<Rgb>& image, auto&& of) {
    double worst = 0.0;
    for (std::size_t x = kAboveToe; x < image.size(); ++x)
      for (std::size_t c = 0; c < 3; ++c) worst = std::max(worst, std::abs(image[x][c] - of(base[x][c])));
    CHECK(worst < 2e-3);
  };
  params.look_mixes[3] = 0.0;
  expect(looked(gpu, params), [](double e) { return 1.0 - e; });
  // Half of the inversion, then all of the darkening, and the other way round.
  luts[kLookSlots - 1] = &darker;
  REQUIRE(gpu.grade->set_looks(luts));
  params.look_mixes[3] = 0.25;
  expect(looked(gpu, params), [](double e) { return 0.5 * (e + 0.25 * (1.0 - 2.0 * e)); });
  std::swap(luts[3], luts[kLookSlots - 1]);
  std::swap(params.look_mixes[3], params.look_mixes[kLookSlots - 1]);
  REQUIRE(gpu.grade->set_looks(luts));
  expect(looked(gpu, params), [](double e) { return 0.5 * e + 0.25 * (1.0 - e); });
}

}  // namespace kirari::render
