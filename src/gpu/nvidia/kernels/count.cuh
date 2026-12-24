// How the warps of a block wait for each other without a bar.sync, which would hold the tensor cores until
// the last one comes (docs/cuda-kernels.md): a warp counts in shared memory what it is done with, and those
// who need it look at the count.
#pragma once

#include <cstdint>

namespace kirari::gpu::cuda {

// How many threads are done with a buffer, all its uses together. Nobody comes to a use before everybody is
// done with the one before it: a count cannot reach the next use's without the late ones.
//
// A warp counts whole, its 32 lanes together. From sm_80 on, one instruction adds for all of them, in 2
// cycles. An RTX 20 adds for one lane after the other: 32 cycles, in which the loads of the other warps take
// twice as long. There, one lane counts for its warp, in 2 cycles.
class Count {
 public:
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  static constexpr bool kOneLane = true;
#else
  static constexpr bool kOneLane = false;
#endif

  __device__ __forceinline__ explicit Count(std::uint32_t at) : at_(at) {}

  // What the warp has read and written so far comes before what it adds from here on, for those who look.
  __device__ __forceinline__ static void settle() {
    if (kOneLane) __syncwarp();  // the lane that counts answers for what the others did
    asm volatile("fence.acq_rel.cta;" ::: "memory");
  }
  // After a settle(), which may serve several counts.
  __device__ __forceinline__ void add() const {
    if constexpr (kOneLane)
      alone<32>();
    else
      asm volatile("{ .reg .u32 r; atom.relaxed.cta.shared.add.u32 r, [%0], 1; }" ::"r"(at_) : "memory");
  }
  // One less.
  __device__ __forceinline__ void owe() const {
    if constexpr (kOneLane)
      alone<-32>();
    else
      asm volatile("{ .reg .u32 r; atom.relaxed.cta.shared.add.s32 r, [%0], -1; }" ::"r"(at_) : "memory");
  }
  // Both, for a single count.
  __device__ __forceinline__ void done() const {
    if constexpr (kOneLane) {
      settle();
      add();
    } else {
      asm volatile("{ .reg .u32 r; atom.release.cta.shared.add.u32 r, [%0], 1; }" ::"r"(at_) : "memory");
    }
  }

  __device__ __forceinline__ int look() const {
    int seen;
    asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(seen) : "r"(at_) : "memory");
    return seen;
  }
  // seen: what an earlier look() saw.
  __device__ __forceinline__ void wait(int all, int seen) const {
    while (seen < all) seen = look();
  }
  __device__ __forceinline__ void wait(int all) const { wait(all, look()); }
  // The same with a pause between two looks, which leaves the scheduler and the shared memory to the warps
  // that have something to do. It helps some kernels and slows others: to be measured.
  __device__ __forceinline__ void doze(int all, int seen) const {
    while (seen < all) {
      __nanosleep(20);
      seen = look();
    }
  }
  __device__ __forceinline__ void doze(int all) const { doze(all, look()); }

 private:
  // The lane is left for ptxas to work out, from what the kernel has at hand: in C++, it would keep a
  // register that some kernels do not have.
  template <int kAll>
  __device__ __forceinline__ void alone() const {
    asm volatile(
        "{ .reg .u32 l, r; .reg .pred p; and.b32 l, %2, 31; setp.eq.u32 p, l, 0;\n"
        "@p atom.relaxed.cta.shared.add.s32 r, [%0], %1; }" ::"r"(at_),
        "n"(kAll), "r"(threadIdx.x)
        : "memory");
  }

  std::uint32_t at_;
};

}  // namespace kirari::gpu::cuda
