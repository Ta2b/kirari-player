// A barrier that the warps of a block pass without stopping (docs/cuda-kernels.md).
//
// bar.sync holds every warp at the same place, and the tensor cores run dry until the last one comes. Here a
// warp counts itself in once it has done its part of a turn (its copies are in shared memory, it no longer
// reads what the turn replaces), goes on with its products, and waits for the others further on, where it
// needs their part: with enough products in between, they have all come and the wait costs a load.
//
// A thread waits for a turn before it does the next one. While one is still missing from the turn n, nobody
// has done the turn n + 1: the count cannot reach that of the turn n without it. Where a warp may go on while
// others are late by kLate turns, as many turns take a count each, or the ones ahead would make up for the
// ones behind.
#pragma once

#include <cstdint>

#include "gpu/nvidia/kernels/count.cuh"

namespace kirari::gpu::cuda {

template <unsigned kThreads, unsigned kLate = 0>  // of the block; the turns that a thread may lack
class Turns {
 public:
  // count: in shared memory, kLate + 1 words, zero before the first turn, a barrier after they were set.
  __device__ __forceinline__ explicit Turns(std::uint32_t count) : count_(count) {}

  __device__ __forceinline__ void done() {
    Count(count()).done();
    ++turns_;
  }
  // Reads the count a few products before wait(), which then holds the warp only for the threads that are
  // late, not for the time of a load.
  __device__ __forceinline__ void look() {
    asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(seen_) : "r"(count()) : "memory");
  }
  // After a look() since the last turn: until every thread has done the turns that this one has done, but the
  // kLate last ones.
  __device__ __forceinline__ void wait() {
    while (seen_ < turns_ / (kLate + 1) * kThreads) look();
  }

 private:
  // Of the next turn, and of the last one that is waited for.
  __device__ __forceinline__ std::uint32_t count() const { return count_ + turns_ % (kLate + 1) * 4; }

  std::uint32_t count_, turns_ = 0, seen_ = 0;
};

}  // namespace kirari::gpu::cuda
