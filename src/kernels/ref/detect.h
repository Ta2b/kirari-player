// Reference of the temporal decisions: scene-cut score and worst block of held drawings (spec/detect.h).
// Tests: tests/unit/kernels/detect_test.cpp.
#pragma once

#include <cstdint>
#include <vector>

#include "kernels/image.h"
#include "kernels/spec/detect.h"

namespace kirari::kernels::ref {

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
