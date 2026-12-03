#pragma once
// Options GMFSS internes au lecteur et à son backend, dans BackendInit::trials.
#include <cstdint>

namespace kirari::gpu {

// Le bit 12 (ancien essai GMFlow rapide, devenu le défaut) est réservé.
// Les splats écrits dans l'entrée du GridNet natif ; réservé à la RTX 4070 Ti (chain/plan/reference_card.h).
inline constexpr std::uint32_t kTrialGmfssDirectSplats = 1U << 16U;

}  // namespace kirari::gpu
