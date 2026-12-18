// The fixed-order sum of the partial block sums (bench trial KIRARI_AB_ORDERED_REDUCTIONS): instead of one
// atomic addition per block, whose order follows the block scheduling and changes the last bit from one run
// to the next, each block writes its share and a single block then adds them, always in the same order (each
// thread a fixed sequence of shares, in double, then a fixed tree in shared memory). Same principle as
// reduce_kernel of the K split (kernels/conv/conv.cuh) and as GMFlow's statistics (nets/gmflow/backbone.cuh).
#pragma once

namespace kirari::gpu::cuda {

// The sum of values[i · stride] for i from 0 to count − 1, over a block of Threads threads (one dimension);
// the result holds in all threads. Each thread of the block must call it.
template <unsigned Threads>
__device__ double ordered_sum(const float* values, unsigned count, unsigned stride) {
  static_assert((Threads & (Threads - 1U)) == 0U);
  __shared__ double lanes[Threads];
  double sum = 0.0;
  for (unsigned i = threadIdx.x; i < count; i += Threads) sum += static_cast<double>(values[i * stride]);
  lanes[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned half = Threads / 2U; half > 0U; half >>= 1U) {
    if (threadIdx.x < half) lanes[threadIdx.x] += lanes[threadIdx.x + half];
    __syncthreads();
  }
  return lanes[0];
}

}  // namespace kirari::gpu::cuda
