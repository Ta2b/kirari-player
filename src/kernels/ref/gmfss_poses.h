// Reference of "keep poses" on GMFSS (spec/gmfss_poses.h): the ratios of a pair, then the motions that its
// splats read at an instant. Tests: tests/unit/kernels/gmfss_poses_test.cpp.
#pragma once

#include <array>

#include "kernels/image.h"
#include "kernels/ref/gmfss.h"
#include "kernels/spec/gmfss_poses.h"

namespace kirari::kernels::ref {

using GmfssRatios = std::array<PlaneF, kGmfssRatioPlanes>;

// before: motion1_1 of the previous pair, null if it was held; from_a, from_b: motion0_1 and motion1_1 of the
// pair. Refused: planes of different sizes.
Result<GmfssRatios> gmfss_pose_ratios(const SplatMotion* before, const SplatMotion& from_a,
                                      const SplatMotion& from_b);

// The motion of a side at a level, 1, 2 or 4 times smaller than the ratios. Refused: another size, a side
// other than 0 and 1, t outside ]0, 1[.
Result<SplatMotion> gmfss_pose_motion(const GmfssRatios& ratios, const SplatMotion& motion, int side,
                                      float t);

}  // namespace kirari::kernels::ref
