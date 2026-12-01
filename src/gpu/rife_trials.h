#pragma once

#include <cstdint>

namespace kirari::gpu {

// Range les sources du warp cubique 4K par pixel sur les RTX 40 compatibles.
inline constexpr std::uint32_t kTrialPackedWarp = 1U << 18U;
inline constexpr std::uint32_t kRifeCudaDirect = 1U << 19U;
// L'instant des poses gardées calculé à la résolution du flot, puis interpolé par le warp (warp_kernels.h,
// WarpBlendParams::pose_field) : plus rapide, l'image change un peu.
inline constexpr std::uint32_t kTrialPoseField = 1U << 20U;

}  // namespace kirari::gpu
