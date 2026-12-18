// CUDA kernels of the analysis of a frame for the grade (kernels/spec/frame_stats.h): the port of
// frame_stats.comp, one grid point per thread over several blocks (one pass for the frame, one for the
// counts), which writes kernels::FrameCounts at the start of counts (reset at launch). Reference:
// kernels/ref/frame_stats.cpp.
#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>

namespace kirari::gpu::cuda {

struct FrameStatsParams {
  const void* rgb = nullptr;  // 1 × 3 × height × width
  bool fp16 = true;           // FP32 otherwise
  int width = 0;
  int height = 0;
  int transfer = 0;        // kernels::FrameTransfer: 0 SDR, 1 PQ, 2 HLG
  void* counts = nullptr;  // kernels::FrameCounts, then the working memory: frame_stats_device_bytes()
  // KIRARI_AB_ORDERED_REDUCTIONS: the floating sums of each block kept apart, then added in a fixed order
  // (io/ordered_sum.cuh); otherwise through atomicAdd, in block order. The integer counts are exact in both
  // cases.
  bool ordered = false;
};

// The size of the device buffer of counts: the counts and the working memory of both passes.
std::size_t frame_stats_device_bytes();

cudaError_t launch_frame_stats(const FrameStatsParams& params, cudaStream_t stream);

}  // namespace kirari::gpu::cuda
