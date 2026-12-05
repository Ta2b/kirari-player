// Les bits de BackendInit::trials (backend.h, rife_trials.h, gmfss_trials.h) : un bit chacun, jamais le même.
// kTrialPoseField a partagé le bit 20 avec kTrialTrtCacheOnly : le warp par défaut coupait le constructeur
// TensorRT, et un moteur manquant ne se construisait plus.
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
  constexpr std::array<std::uint32_t, 26> kBits{
      kStrictPrecision,       kTrialRifeHwc8,         kTrialSpanNative,          kTrialRifeNative,
      kTrialGmfssNative,      kTrialTfixNative,       kTrialSpanFp8NativeBlocks, kTrialGmfssFeatureReuse,
      kDisableSharp1Winograd, kDisableDrbaNativeTail, kDisableGmfssFoldedTail,   kTrialGmfssDirectSplats,
      kTrialPackedWarp,       kRifeCudaDirect,        kTrialTrtCacheOnly,        kTrialPoseField,
      kTrialVkNoMatrix,       kTrialVkAutotune,       kReferenceKernels,         kTrialVkInt8Dot4,
      kTrialInterpolateFirst, kTrialVkFloatTwins,     kTrialTfixTile48,          kTrialTfixConfFused,
      kTrialSpanL2Discard,    kTrialVkWeightsColumns};
  std::uint32_t seen = 0;
  for (const std::uint32_t bit : kBits) {
    INFO("bit " << bit);
    CHECK(std::popcount(bit) == 1);
    CHECK((seen & bit) == 0);
    seen |= bit;
  }
}
