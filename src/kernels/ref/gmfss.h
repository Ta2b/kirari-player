// Reference of GMFSS Fortuna's softmax splatting (spec/gmfss.h), in source pixel order. Taken from
// vsgmfss_fortuna 1.0.0 softsplat.py (softsplat, softsplat_out). Tests: tests/unit/kernels/gmfss_test.cpp.
#pragma once

#include <array>
#include <vector>

#include "kernels/image.h"
#include "kernels/spec/gmfss.h"

namespace kirari::kernels::ref {

// The motion of one side at one level: flow fx, fy in level pixels, metric z (for t = 1).
struct SplatMotion {
  std::array<PlaneF, kGmfssMotionChannels> planes;
};

// The source planes splatted at the side's instant s. Refused: no plane, planes or motion of different sizes,
// s outside [0, 1].
Result<std::vector<PlaneF>> soft_splat(const std::vector<PlaneF>& source, const SplatMotion& motion, float s);

}  // namespace kirari::kernels::ref
