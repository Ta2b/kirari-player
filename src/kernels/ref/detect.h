// Reference of the temporal decisions: scene-cut score and worst block of held drawings (spec/detect.h).
// Tests: tests/unit/kernels/detect_test.cpp.
#pragma once

#include <cstdint>
#include <vector>

#include "kernels/image.h"
#include "kernels/spec/detect.h"

namespace kirari::kernels::ref {

// Σ |a − b| × scene_norm(format) over two luma planes of the same size. Each term is computed in float as on
// the GPU; the sum is in double, independent of the order.
Result<double> scene_diff_sum(const PlaneU16& a, const PlaneU16& b, Format format);

// RIFE's score: the sum over the source luma (width × height of the geometry), divided by the padded area pw
// × ph. To compare with is_scene_cut.
Result<double> scene_score(const PlaneU16& a, const PlaneU16& b, Format format, const RifeGeometry& geometry);

// Worst mean deviation of a 16 × 16 block, in 1/256 of an 8-bit level. To compare with is_held.
Result<std::uint32_t> block_diff_max(const PlaneU16& a, const PlaneU16& b, Format format);

// What rgb_pair_diff.comp and pair_diff measure (spec/detect.h, "the measurement the player actually makes")
// on two ingested RGB images: scene-cut score, worst block, sum of each 16 × 16 block.
struct PairMeasure {
  double scene_score = 0.0;
  std::uint32_t worst_block = 0;
  double total = 0.0;
  std::vector<double> block_sums;  // one per block, row after row
};

Result<PairMeasure> pair_scores(const RgbImage& a, const RgbImage& b, float levels,
                                const RifeGeometry& geometry, float kr = coefficients(Matrix::Bt709).kr,
                                float kb = coefficients(Matrix::Bt709).kb);

}  // namespace kirari::kernels::ref
