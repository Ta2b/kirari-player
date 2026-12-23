// What a block of RIFE gives the ones after it, in tables that its head writes (nets/rife/head.h) and that
// the assembly and the last head enlarge at the points they read (nets/rife/glue.h): its flow, its mask, its
// eight features. The flows of the blocks of a same reduction are added in one table: three at most, whatever
// the number of blocks.
#pragma once

namespace kirari::gpu::cuda::rife {

// The flow of the blocks of a reduction d, at 1 / d of the image: four halves per texel (x then y towards A,
// x then y towards B), in pixels of the table.
struct FlowTable {
  void* data = nullptr;
  int height = 0;
  int width = 0;
};

inline constexpr int kFlowTables = 3;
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

}  // namespace kirari::gpu::cuda::rife
