#pragma once

#include <cstdint>

namespace kirari::gpu {

// Range les sources du warp cubique 4K par pixel ; réservé à la RTX 4070 Ti (chain/plan/reference_card.h).
inline constexpr std::uint32_t kTrialPackedWarp = 1U << 18U;
inline constexpr std::uint32_t kRifeCudaDirect = 1U << 19U;
// L'instant des poses gardées calculé à la résolution du flot, puis interpolé par le warp (warp.h,
// WarpBlendParams::pose_field) : plus rapide, l'image change un peu.
// Bit 21 : le bit 20 est celui de kTrialTrtCacheOnly (backend.h) ; les deux s'y confondaient, et le warp par
// défaut coupait le constructeur TensorRT (trial_bits_test.cpp le garde).
inline constexpr std::uint32_t kTrialPoseField = 1U << 21U;

}  // namespace kirari::gpu
