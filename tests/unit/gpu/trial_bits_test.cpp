// Les bits de BackendInit::trials (backend.h, rife_trials.h, gmfss_trials.h) : un bit chacun, jamais le même.
// kTrialPoseField a déjà partagé un bit avec un autre essai : le warp par défaut en allumait un second.
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

#include <catch2/catch_test_macros.hpp>

#include "gpu/backend.h"
#include "gpu/gmfss_trials.h"
#include "gpu/rife_trials.h"

TEST_CASE("Bits des essais du backend : un bit chacun, tous différents", "[gpu][trials]") {
  using namespace kirari::gpu;
  constexpr std::array<std::uint32_t, 20> kBits{
      kStrictPrecision,  kTrialGmfssFeatureReuse, kDisableSharp1Winograd, kTrialGmfssDirectSplats,
      kTrialPackedWarp,  kTrialPoseField,         kTrialVkNoMatrix,       kTrialVkAutotune,
      kReferenceKernels, kTrialVkInt8Dot4,        kTrialInterpolateFirst, kTrialVkFloatTwins,
      kTrialTfixTile48,  kTrialTfixConfFused,     kTrialSpanL2Discard,    kTrialVkWeightsColumns,
      kTrialVkCoopmatM8, kTrialVkTileWeights,     kTrialVkWinoCn,         kTrialVkStore16};
  std::uint32_t seen = 0;
  for (const std::uint32_t bit : kBits) {
    INFO("bit " << bit);
    CHECK(std::popcount(bit) == 1);
    CHECK((seen & bit) == 0);
    seen |= bit;
  }
  // Les bits des essais retirés ne sont pas repris (backend.h), sauf ceux que les essais de Vulkan ont repris
  // (4, 6, 7 et 8).
  constexpr std::uint32_t kRetired = (1U << 0U) | (1U << 2U) | (1U << 3U) | (1U << 5U) | (1U << 9U) |
                                     (1U << 10U) | (1U << 12U) | (1U << 14U) | (1U << 15U) | (1U << 17U) |
                                     (1U << 19U) | (1U << 20U);
  CHECK((seen & kRetired) == 0);
}
