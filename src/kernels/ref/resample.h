// Reference of separable resampling: weight tables and passes (spec/resample.h). Tests:
// tests/unit/kernels/resample_test.cpp.
#pragma once

#include <span>
#include <vector>

#include "kernels/image.h"
#include "kernels/spec/resample.h"

namespace kirari::kernels::ref {

struct Weights {
  int taps = 0;
  int src = 0;
  int dst = 0;
  std::vector<int> start;  // [dst]: first source index, before mirroring
  std::vector<float> w;    // [dst × taps]: normalized weights

  std::span<const float> row(int i) const;
};

// Table of dst outputs over src inputs. Refused: dimensions outside [1, kMaxDimension], offset not finite or
// outside [−1, 1], Area that would enlarge or shift.
Result<Weights> compute_weights(int src, int dst, double shift, Filter filter);

// One pass: horizontal (width src → dst) or vertical (height src → dst).
Result<PlaneF> resample_rows(const PlaneF& in, const Weights& wx);
Result<PlaneF> resample_columns(const PlaneF& in, const Weights& wy);

// Resampling of a chain image, without offset: horizontal pass then vertical. Even source and target
// dimensions.
Result<PlaneF> resize(const PlaneF& in, int width, int height, Filter filter);
Result<RgbImage> resize(const RgbImage& in, int width, int height, Filter filter);

}  // namespace kirari::kernels::ref
