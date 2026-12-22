// The bits of BackendInit::trials (backend.h, rife_trials.h, gmfss_trials.h): one bit each, never the same.
// kPoseField once shared a bit with another trial: the default warp turned on a second one.
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

#include <catch2/catch_test_macros.hpp>

#include "gpu/backend.h"
#include "gpu/gmfss_trials.h"
#include "gpu/rife_trials.h"

TEST_CASE("Backend trial bits: one bit each, all different", "[gpu][trials]") {
  using namespace kirari::gpu;
  constexpr std::array<std::uint32_t, 10> kBits{kStrictPrecision,
                                                kDisableSharp1Winograd,
                                                kTrialGmfssDirectSplats,
                                                kTrialPackedWarp,
                                                kPoseField,
                                                kTrialVkNoMatrix,
                                                kTrialVkAutotune,
                                                kReferenceKernels,
                                                kTrialVkWeightsColumns,
                                                kTrialVkCoopmatM8};
  std::uint32_t seen = 0;
  for (const std::uint32_t bit : kBits) {
    INFO("bit " << bit);
    CHECK(std::popcount(bit) == 1);
    CHECK((seen & bit) == 0);
    seen |= bit;
  }
  // The bits of removed trials are not reused (backend.h), except those the Vulkan trials took over (4; 6, 7
  // and 8 reserved again).
  constexpr std::uint32_t kRetired =
      (1U << 0U) | (1U << 2U) | (1U << 3U) | (1U << 5U) | (1U << 6U) | (1U << 7U) | (1U << 8U) | (1U << 9U) |
      (1U << 10U) | (1U << 11U) | (1U << 12U) | (1U << 14U) | (1U << 15U) | (1U << 17U) | (1U << 19U) |
      (1U << 20U) | (1U << 25U) | (1U << 26U) | (1U << 28U) | (1U << 29U) | (1U << 30U);
  CHECK((seen & kRetired) == 0);
}
