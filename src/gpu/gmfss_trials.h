#pragma once
// GMFSS options internal to the player and its backend, in BackendInit::trials.
#include <cstdint>

namespace kirari::gpu {

// Bit 12 (former fast GMFlow trial, now the default) is reserved. The splats written into the input of the
// native GridNet; reserved to the RTX 4070 Ti (chain/plan/reference_card.h).
inline constexpr std::uint32_t kTrialGmfssDirectSplats = 1U << 16U;

}  // namespace kirari::gpu
