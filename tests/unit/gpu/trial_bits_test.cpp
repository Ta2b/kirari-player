// The bits of BackendInit::trials (backend.h): one bit each, never the same. Two trials once shared one: a
// default turned the other on.
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

#include <catch2/catch_test_macros.hpp>

#include "gpu/backend.h"

TEST_CASE("Backend trial bits: one bit each, all different", "[gpu][trials]") {
  using namespace kirari::gpu;
  constexpr std::array<std::uint32_t, 6> kBits{kStrictPrecision,  kDisableSharp1Winograd,
                                               kTrialVkNoMatrix,  kTrialVkAutotune,
                                               kReferenceKernels, kTrialVkWeightsColumns};
  std::uint32_t seen = 0;
  for (const std::uint32_t bit : kBits) {
    INFO("bit " << bit);
    CHECK(std::popcount(bit) == 1);
    CHECK((seen & bit) == 0);
    seen |= bit;
  }
  // The bits of removed trials are not reused (backend.h).
  constexpr std::uint32_t kRetired = (1U << 0U) | (1U << 2U) | (1U << 3U) | (1U << 4U) | (1U << 5U) |
                                     (1U << 6U) | (1U << 7U) | (1U << 8U) | (1U << 9U) | (1U << 10U) |
                                     (1U << 11U) | (1U << 12U) | (1U << 14U) | (1U << 15U) | (1U << 16U) |
                                     (1U << 17U) | (1U << 18U) | (1U << 19U) | (1U << 20U) | (1U << 21U) |
                                     (1U << 25U) | (1U << 26U) | (1U << 28U) | (1U << 29U) | (1U << 30U);
  CHECK((seen & kRetired) == 0);
}
