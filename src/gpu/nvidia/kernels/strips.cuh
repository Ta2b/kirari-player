// The strips of a launch shared between its warps, for the kernels where each warp goes down an image on its
// own (kernels/conv/separable.cuh, kernels/conv/plain.cuh, the end of TemporalFix). C++20.
#pragma once

#include "gpu/nvidia/kernels/conv/residual_parts.cuh"

namespace kirari::gpu::cuda {

// A run of rows per warp, one strip after the other. A launch lasts as long as its longest run: either they
// are all equal, and the one that ends a strip begins the next one, or each strip has its own, a little
// longer, and none begins twice.
struct StripShares {
  int rows = 0;            // of a strip
  int span = 0;            // of the runs of a strip: its own, then a few that do not exist
  int all = 0;             // of all the runs
  int each = 0, more = 0;  // rows of a run; the first `more` have another one
  unsigned by_span = 0;    // residual::inverse
};

// start: how many rows a warp would do in the time that it takes to begin.
inline StripShares share_strips(int strips, int rows, int warps, int start) {
  const int all = strips * rows;
  StripShares s{.rows = rows, .span = rows, .all = all, .each = all / warps, .more = all % warps};
  if (const int runs = warps / strips; runs > 0) {
    const int longest = (rows + runs - 1) / runs;
    if (longest < s.each + (s.more > 0 ? 1 : 0) + start)
      s = {.rows = rows, .span = runs * longest, .all = strips * runs * longest, .each = longest};
  }
  s.by_span = residual::inverse(s.span);
  return s;
}

// Calls descend(strip, first, end) for the rows of the warp `rank`, a strip at a time.
template <class Descend>
__device__ __forceinline__ void each_strip(const StripShares& s, int rank, const Descend& descend) {
  int from = rank * s.each + min(rank, s.more), left = min(s.each + (rank < s.more ? 1 : 0), s.all - from);
#pragma unroll 1
  while (left > 0) {
    const int strip = residual::over(from, s.by_span), first = from - strip * s.span,
              rows = min(left, s.span - first), end = min(first + rows, s.rows);
    if (first < end) descend(strip, first, end);
    from += rows;
    left -= rows;
  }
}

}  // namespace kirari::gpu::cuda
