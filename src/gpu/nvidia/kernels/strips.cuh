// The strips of a launch shared between its warps, for the kernels where each warp goes down an image on its
// own (kernels/conv/separable.cuh, kernels/conv/plain.cuh, the end of TemporalFix). C++20.
#pragma once

#include "gpu/nvidia/kernels/conv/residual_parts.cuh"

namespace kirari::gpu::cuda {

// Equal runs of rows, one strip after the other: a run may end a strip and begin the next one.
struct StripShares {
  int rows = 0;            // of a strip
  int each = 0, more = 0;  // rows of a warp; the first `more` have another one
  unsigned by_rows = 0;    // residual::inverse
};

inline StripShares share_strips(int strips, int rows, int warps) {
  const int all = strips * rows;
  return {.rows = rows, .each = all / warps, .more = all % warps, .by_rows = residual::inverse(rows)};
}

// Calls descend(strip, first, end) for the rows of the warp `rank`, a strip at a time.
template <class Descend>
__device__ __forceinline__ void each_strip(const StripShares& s, int rank, const Descend& descend) {
  int from = rank * s.each + min(rank, s.more), left = s.each + (rank < s.more ? 1 : 0);
#pragma unroll 1
  while (left > 0) {
    const int strip = residual::over(from, s.by_rows), first = from - strip * s.rows,
              rows = min(left, s.rows - first);
    descend(strip, first, first + rows);
    from += rows;
    left -= rows;
  }
}

}  // namespace kirari::gpu::cuda
