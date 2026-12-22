// Which fused DistilDRBA engines take the CUDA kernels dedicated to 1920 × 1088 (nets/drba/net.h) rather
// than the common convolution engine: those kernels were designed and measured on the measurement card alone
// (card_rules.h, tuned_card; docs/engines.md, "Paths reserved for the reference card"). Pure, tested without
// a GPU (tests/unit/gpu/drba_dedicated_test.cpp).
#pragma once

#include "gpu/nvidia/verdict/keys.h"

namespace kirari::gpu::cuda {

// tuned: the card is the measurement card (tuned_card).
inline bool drba_dedicated(const DrbaFusedKey& key, bool tuned) {
  return tuned && key.width == 1920 && key.height == 1088 && key.plan.tail == 4;
}

}  // namespace kirari::gpu::cuda
