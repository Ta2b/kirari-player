#pragma once

#include <cstdint>

namespace kirari::gpu {

// The instant of kept poses computed at the flow's resolution, then interpolated by the warp (warp.h,
// WarpBlendParams::pose_field): the default under RIFE, its gain and its loss measured in
// docs/interpolation.md; the fallback --exact-pose-time leaves it off (registry: trial_options.h,
// kTrialBits).
inline constexpr std::uint32_t kPoseField = 1U << 21U;

}  // namespace kirari::gpu
