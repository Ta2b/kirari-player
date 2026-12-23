// What a block of RIFE gives the ones after it, in tables that the assembly and the end of the network
// enlarge at the points they read (nets/rife/glue.h, nets/rife/finish.cu): its flow, its mask, its eight
// features. The flows of the blocks of a same reduction are added in one table: three at most, whatever the
// number of blocks.
#pragma once

#include <cuda_runtime_api.h>

namespace kirari::gpu::cuda::rife {

// The flow of the blocks of a reduction d, at 1 / d of the image: four halves per texel (x then y towards A,
// x then y towards B), in pixels of the table.
struct FlowTable {
  void* data = nullptr;
  int height = 0;
  int width = 0;
};

inline constexpr int kFlowTables = 3;
inline constexpr int kStoredChannels = 56;  // per pixel of the output of a block, 52 of which it fills
constexpr int table_scale(int j) {
  return 8 >> j;
}
constexpr int table_of(int scale) {
  return scale == 8 ? 0 : scale == 4 ? 1 : 2;
}

struct Tables {
  FlowTable flow[kFlowTables];  // NOLINT(modernize-avoid-c-arrays): std::array cannot be called from a kernel
  // Of the last block, at the size of its flow: eight halves per texel, one.
  void* features = nullptr;
  void* mask = nullptr;
};

// The output y of a block, whose pixels are four texels each: the channel 4c + 2 (row & 1) + (column & 1) of
// y is the channel c of the texel. Its flow adds to what the table holds, or takes its place.
struct TablesParams {
  const void* y = nullptr;
  int height = 0;  // of y
  int width = 0;
  void* flow = nullptr;
  bool add = false;
  void* features = nullptr;
  void* mask = nullptr;
};
cudaError_t launch_tables(const TablesParams& params, cudaStream_t stream);

}  // namespace kirari::gpu::cuda::rife
