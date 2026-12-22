// The kernels dedicated to fused DistilDRBA at 1920 × 1088 serve the measurement card only
// (src/gpu/nvidia/nets/drba/dedicated.h); every other card, and every other size, takes the common engine.
#include <catch2/catch_test_macros.hpp>

#include "gpu/nvidia/card_rules.h"
#include "gpu/nvidia/nets/drba/dedicated.h"

namespace kirari::gpu::cuda {
namespace {

DrbaFusedKey key_of(int width, int height, int tail) {
  DrbaFusedKey key{.height = height, .width = width};
  key.plan.tail = tail;
  return key;
}

TEST_CASE("DistilDRBA: the dedicated kernels only on the measurement card", "[gpu][drba_dedicated]") {
  const DrbaFusedKey full_hd = key_of(1920, 1088, 4);
  CHECK(drba_dedicated(full_hd, tuned_card(kMeasurementCard, 8, 9, 60)));
  // An RTX 4060 or 4090 (Ada, other SM counts), an Ampere card: not measured, the common engine.
  CHECK_FALSE(drba_dedicated(full_hd, tuned_card("NVIDIA GeForce RTX 4060", 8, 9, 24)));
  CHECK_FALSE(drba_dedicated(full_hd, tuned_card("NVIDIA GeForce RTX 4090", 8, 9, 128)));
  CHECK_FALSE(drba_dedicated(full_hd, tuned_card("NVIDIA GeForce RTX 3060", 8, 6, 28)));
  // Another size or downscale, even on the measurement card.
  CHECK_FALSE(drba_dedicated(key_of(1280, 736, 4), true));
  CHECK_FALSE(drba_dedicated(key_of(1920, 1088, 8), true));
}

}  // namespace
}  // namespace kirari::gpu::cuda
