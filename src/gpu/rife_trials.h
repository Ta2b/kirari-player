#pragma once

#include <cstdint>

namespace kirari::gpu {

// Range les sources du warp cubique 4K par pixel ; réservé à la RTX 4070 Ti (chain/plan/reference_card.h).
inline constexpr std::uint32_t kTrialPackedWarp = 1U << 18U;
// Bit 19 : l'ancien RIFE CUDA direct, posé à chaque ouverture et lu par personne ; réservé.
// L'instant des poses gardées calculé à la résolution du flot, puis interpolé par le warp (warp.h,
// WarpBlendParams::pose_field) : plus rapide, l'image change un peu. Posé par le lecteur sous RIFE.
inline constexpr std::uint32_t kTrialPoseField = 1U << 21U;

}  // namespace kirari::gpu
