// The steps of GMFSS's splats (src/gpu/nvidia/nets/gmfss/splat_stage.h): within half the L2 when every job's
// pass fits there, otherwise one job per step, never the whole batch at once.
#include <algorithm>
#include <array>
#include <cstddef>
#include <span>

#include <catch2/catch_test_macros.hpp>

#include "gpu/nvidia/nets/gmfss/splat_stage.h"

namespace kirari::gpu::cuda::gmfss_splat {
namespace {

constexpr std::size_t kMiB = std::size_t{1024} * 1024;

// The eight jobs of a fusion of width × height, both sides: the frame (3 planes) and the features at full
// size (64), half (128) and quarter (192) size, each with its weight plane.
struct Fusion {
  std::array<std::size_t, 8> planes{};
  std::array<int, 8> channels{};
  Fusion(std::size_t width, std::size_t height) {
    constexpr std::array<int, 4> kChannels{3, 64, 128, 192};
    constexpr std::array<std::size_t, 4> kScale{1, 1, 2, 4};
    for (std::size_t side = 0; side < 2; ++side)
      for (std::size_t j = 0; j < 4; ++j) {
        planes[side * 4 + j] = (width / kScale[j]) * (height / kScale[j]);
        channels[side * 4 + j] = kChannels[j] + 1;
      }
  }
};

TEST_CASE("GMFSS splats: a 1920 × 1088 fusion on a 48 MB L2 goes job by job", "[gpu][gmfss_stage]") {
  // RTX 4070 Ti: 48 MB of L2, half of it for the sums. A full-size plane (8 MB) leaves no complete pass.
  const Fusion fusion(1920, 1088);
  std::array<int, 8> steps{};
  CHECK_FALSE(stage_jobs(fusion.planes, fusion.channels, 24 * kMiB, steps));
  std::size_t largest = 0;
  for (std::size_t i = 0; i < steps.size(); ++i) {
    CHECK(steps[i] == fusion.channels[i]);
    largest = std::max(largest, fusion.planes[i] * static_cast<std::size_t>(steps[i]) * sizeof(float));
  }
  // A buffer the size of the largest job, far from the 1.8 GiB of the whole batch.
  CHECK(largest < 600 * kMiB);
}

TEST_CASE("GMFSS splats: a 960 × 576 fusion stays in L2 by steps of whole passes", "[gpu][gmfss_stage]") {
  const Fusion fusion(960, 576);
  std::array<int, 8> steps{};
  REQUIRE(stage_jobs(fusion.planes, fusion.channels, 24 * kMiB, steps));
  for (std::size_t i = 0; i < steps.size(); ++i) {
    CHECK(steps[i] > 0);
    CHECK(steps[i] <= fusion.channels[i]);
    CHECK((steps[i] == fusion.channels[i] || steps[i] % static_cast<int>(kChannelsPerPass) == 0));
    CHECK(fusion.planes[i] * static_cast<std::size_t>(steps[i] + 1) * sizeof(float) <= 24 * kMiB);
  }
}

TEST_CASE("GMFSS splats: without an L2 budget, one job per step", "[gpu][gmfss_stage]") {
  const Fusion fusion(1280, 768);
  std::array<int, 8> steps{};
  CHECK_FALSE(stage_jobs(fusion.planes, fusion.channels, 0, steps));
  CHECK(steps == fusion.channels);
}

TEST_CASE("GMFSS splats: a pass that does not fit gives no channel", "[gpu][gmfss_stage]") {
  CHECK(stage_channels(1920 * 1088, 65, 24 * kMiB) == 0);
  CHECK(stage_channels(960 * 576, 65, 24 * kMiB) == 8);
  CHECK(stage_channels(960 * 576, 4, 24 * kMiB) == 4);
  CHECK(stage_channels(0, 4, 24 * kMiB) == 0);
}

}  // namespace
}  // namespace kirari::gpu::cuda::gmfss_splat
