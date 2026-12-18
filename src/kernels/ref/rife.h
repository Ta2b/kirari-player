// Reference of RIFE's input contract: centered mod-64 padding, RIFE's own conversion, 11-plane input tensor
// and inverse crop (spec/rife.h). Tests: tests/unit/kernels/rife_test.cpp.
//
// Only rife_crop (RGB), rife_input and rife_constants describe what the player does. rife_pad, rife_prepare,
// rife_finish and rife_crop (YUV) follow the original port (spec/rife.h): tests only.
#pragma once

#include <array>
#include <vector>

#include "kernels/image.h"
#include "kernels/spec/rife.h"

namespace kirari::kernels::ref {

// The image at the center of pw × ph, studio-black edges (rife_pad_luma, rife_pad_chroma).
Result<YuvImage> rife_pad(const YuvImage& frame);

// The window (left, top, width, height) of a padded output.
Result<RgbImage> rife_crop(const RgbImage& padded, const RifeGeometry& geometry);
Result<YuvImage> rife_crop(const YuvImage& padded, const RifeGeometry& geometry);

// Input: padding, then BT.709 conversion, bilinear chroma, left siting. pw × ph.
Result<RgbImage> rife_prepare(const YuvImage& frame, Range range);

// Output: padded RGB → padded YUV of the format (same conversion), then crop.
Result<YuvImage> rife_finish(const RgbImage& padded, Format format, Range range,
                             const RifeGeometry& geometry);

// The four constant planes 7 to 10: X grid, Y grid, 2 / (pw − 1), 2 / (ph − 1). Refused: dimensions that are
// not multiples of 64.
Result<std::array<PlaneF, 4>> rife_constant_planes(int padded_width, int padded_height);

// The 11 planes of the input, in spec/rife.h order; a and b already prepared (pw × ph). Refused: different
// sizes or not multiples of 64, t outside [0, 1].
Result<std::vector<PlaneF>> rife_input(const RgbImage& a, const RgbImage& b, float t);

}  // namespace kirari::kernels::ref
