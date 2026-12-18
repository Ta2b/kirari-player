#pragma once
// The schedule of the streaming shape of the native convolutions (kernels/conv/stream.cuh), without CUDA: the
// kernel and its tests (tests/unit/gpu/conv_stream_test.cpp) take the same functions.
//
// A block goes down a column 32 pixels wide, band after band (4 · rows output rows each), the whole input (a
// single slice of channels) in a ring of rows in shared memory. The window of a band, th + 2 input rows (edge
// included), occupies th + 2 slots there; the th others receive, through cp.async during the band's mma, the
// th new rows of the next one. The two edge rows are already there: no row is read twice. When its mma are
// finished, the first th rows of the window are no longer needed: the band's output is stored there (bias,
// FP16 rounding), then goes to global memory, before the load of the next band takes them back.
#include <algorithm>
#include <vector>

// The schedule functions also serve in the kernel: __host__ __device__ under nvcc, without relying on
// --expt-relaxed-constexpr, which not all targets pass.
#if defined(__CUDACC__)
#define KIRARI_STREAM_HD __host__ __device__
#else
#define KIRARI_STREAM_HD
#endif

namespace kirari::gpu::cuda::conv_stream {

inline constexpr int kWarps = 4;       // warps of a block, one output row each per row group
inline constexpr int kTW = 32;         // output columns of a block
inline constexpr int kCols = kTW + 2;  // columns of a ring row, edge included

// Output rows of a band for rows rows per warp; ring rows: the window (th + 2) and the new rows of the next
// band (th).
KIRARI_STREAM_HD constexpr int band_rows(int rows) {
  return kWarps * rows;
}
KIRARI_STREAM_HD constexpr int ring_rows(int th) {
  return 2 * th + 2;
}

// The slot of row row of the window of band band (row 0: the row above the band, row th + 1: the one below);
// row row of band band + 1 is row row + th of band band.
KIRARI_STREAM_HD constexpr int window_slot(int band, int row, int th) {
  return (band * th + row) % ring_rows(th);
}

// Shared memory bytes of the ring, for a slice of kc channels with pitch kc + 8 (that of the kernels of
// conv.cuh: ldmatrix without bank conflicts).
KIRARI_STREAM_HD constexpr int smem_bytes(int kc, int rows) {
  return ring_rows(band_rows(rows)) * kCols * (kc + 8) * 2;
}
// The output of a row (kTW pixels of ct channels, with pitch ct + 8) fits in a slot.
KIRARI_STREAM_HD constexpr bool stages_in_slot(int kc, int ct) {
  return kTW * (ct + 8) <= kCols * (kc + 8);
}

// The bands [first, first + count) of the block column by, when strips columns share tiles bands: count is
// zero for a surplus column.
struct Strip {
  int first = 0;
  int count = 0;
};
KIRARI_STREAM_HD constexpr Strip strip_of(int tiles, int strips, int by) {
  const int per = (tiles + strips - 1) / strips;
  const int first = by * per;
  const int left = tiles - first;  // without std::min or std::max, which are not __device__
  return {.first = first, .count = left <= 0 ? 0 : (per < left ? per : left)};
}
// The block columns (gridDim.y) for at most bands bands per block.
KIRARI_STREAM_HD constexpr int strips_for(int tiles, int bands) {
  return (tiles + bands - 1) / bands;
}

// The bands per block to try when tuning: one, two or four waves of two blocks per multiprocessor (the ring's
// shared memory leaves room for two, only one on sm_75: twice as many waves), over a grid of tiles_x ×
// tiles_y bands and z output tiles; at least two bands (a single one overlaps nothing).
inline std::vector<int> band_counts(int tiles_x, int tiles_y, int z, int sms) {
  std::vector<int> out;
  const long columns = static_cast<long>(tiles_x) * z;
  for (const int waves : {1, 2, 4}) {
    const long strips = std::max(1L, (2L * waves * sms + columns - 1) / columns);
    const int bands = std::max(2, static_cast<int>((tiles_y + strips - 1) / strips));
    if (bands <= tiles_y && std::ranges::find(out, bands) == out.end()) out.push_back(bands);
  }
  return out;
}

}  // namespace kirari::gpu::cuda::conv_stream
