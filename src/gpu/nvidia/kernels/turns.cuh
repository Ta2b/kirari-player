// A barrier that the warps of a block pass without stopping (docs/cuda-kernels.md).
//
// bar.sync holds every warp at the same place, and the tensor cores run dry until the last one comes. Here a
// warp counts itself in once it has done its part of a turn (its copies are in shared memory, it no longer
// reads what the turn replaces), goes on with its products, and waits for the others further on, where it
// needs their part: with enough products in between, they have all come and the wait costs a load.
//
// A thread waits for a turn before it does the next one. While one is still missing from the turn n, nobody
// has done the turn n + 1: the count cannot reach that of the turn n without it.
#pragma once

#include <cstdint>

namespace kirari::gpu::cuda {

template <unsigned kThreads>  // of the block
class Turns {
 public:
  // count: in shared memory, zero before the first turn, a barrier after it was set.
  __device__ __forceinline__ explicit Turns(std::uint32_t count) : count_(count) {}

  __device__ __forceinline__ void done() {
    asm volatile("{ .reg .u32 r; atom.release.cta.shared.add.u32 r, [%0], 1; }" ::"r"(count_) : "memory");
    all_ += kThreads;
  }
  // Reads the count a few products before wait(), which then holds the warp only for the threads that are
  // late, not for the time of a load.
  __device__ __forceinline__ void look() {
    asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(seen_) : "r"(count_) : "memory");
  }
  // Until every thread has done the turns that this one has done.
  __device__ __forceinline__ void wait() {
    while (seen_ < all_) look();
  }

 private:
  std::uint32_t count_, all_ = 0, seen_ = 0;
};

}  // namespace kirari::gpu::cuda
