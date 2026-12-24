// Reference of RIFE's input contract: the 11-plane input tensor and the crop of the padded output
// (spec/rife.h). Tests: tests/unit/kernels/rife_test.cpp.
#pragma once

#include <array>
#include <vector>

#include "kernels/image.h"
#include "kernels/spec/rife.h"

namespace kirari::kernels::ref {

// The window (left, top, width, height) of a padded output.
Result<RgbImage> rife_crop(const RgbImage& padded, const RifeGeometry& geometry);

// The four constant planes 7 to 10: X grid, Y grid, 2 / (pw − 1), 2 / (ph − 1). Refused: dimensions that are
// not multiples of kRifeAlign.
Result<std::array<PlaneF, 4>> rife_constant_planes(int padded_width, int padded_height);

// The 11 planes of the input, in spec/rife.h order; a and b already prepared (pw × ph). Refused: different
// sizes or not multiples of kRifeAlign, t outside [0, 1].
Result<std::vector<PlaneF>> rife_input(const RgbImage& a, const RgbImage& b, float t);

}  // namespace kirari::kernels::ref
