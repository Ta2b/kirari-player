#pragma once

#include <cstdint>

namespace kirari::gpu {

// Stores the sources of the 4K cubic warp per pixel; reserved to the RTX 4070 Ti
// (chain/plan/reference_card.h; registry: trial_options.h, packed_warp).
inline constexpr std::uint32_t kTrialPackedWarp = 1U << 18U;
// Bit 19: the former direct CUDA RIFE, set at every opening and read by nobody; reserved. The instant of kept
// poses computed at the flow's resolution, then interpolated by the warp (warp.h,
// WarpBlendParams::pose_field): the default under RIFE, its gain and its loss measured in
// docs/interpolation.md; the fallback --exact-pose-time leaves it off (registry: trial_options.h,
// kTrialBits).
inline constexpr std::uint32_t kPoseField = 1U << 21U;

}  // namespace kirari::gpu
