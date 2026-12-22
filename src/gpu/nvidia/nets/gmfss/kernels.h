// CUDA kernels of GMFSS Fortuna's softmax splatting (kernels/spec/gmfss.h), between the two graphs: reset of
// the FP32 sums, bilinear addition through atomicAdd, then normalization to the FP16 that the "fusion" graph
// reads. The port of softsplat.py (CuPy). The splats of one instant go in a single batch: one memset, one
// addition and one normalization for all, instead of three launches per splat waiting on each other; the
// normalization also fills the instant of the fusion.

#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>

namespace kirari::gpu::cuda {

struct SoftSplatParams {
  const void* source = nullptr;  // 1 × channels × height × width, FP16
  const void* motion = nullptr;  // 1 × 3 × height × width, FP16: fx, fy, z for t = 1
  int width = 0;
  int height = 0;
  int channels = 0;
  float s = 0.5F;              // instant of the side, in [0, 1]
  float* sums = nullptr;       // (channels + 1) FP32 planes, the last for the weights
  void* out = nullptr;         // 1 × channels × height × width, FP16
  int pairs = 0;               // filled by launch_soft_splat_all: normalization in half2
  int weight_planes = 0;       // 0: the weights follow channels planes; otherwise after weight_planes
  bool reuse_weights = false;  // the first batch of the same job already accumulated them
  int out_pitch = 0;           // 0: planes; > 0: HWC; < 0: C8 groups, out points to the start of the side
  int out_first = 0;           // C8: channel of the first sum of this step within the side
};

inline constexpr int kMaxSplatJobs = 8;
inline constexpr int kMaxIndexedSplatChannels = 192;

// A batch of splats: each its own tensors and sums, all in one buffer that the batch resets with a single
// memset. fill, if not null: fill_count FP16 elements set to fill_value by the normalization launch (the
// instant t of the fusion).
struct SoftSplatBatch {
  SoftSplatParams jobs[kMaxSplatJobs];
  int count = 0;
  void* fill = nullptr;
  std::size_t fill_count = 0;
  float fill_value = 0.0F;
};

// Bytes of the sums of a splat.
std::size_t soft_splat_sums_bytes(int width, int height, int channels);

// The three steps for all the jobs of batch (1 to kMaxSplatJobs, their sums in [sums, sums + sums_bytes[),
// queued on stream. cudaErrorInvalidValue outside that count.
cudaError_t launch_soft_splat_all(SoftSplatBatch& batch, void* sums, std::size_t sums_bytes,
                                  cudaStream_t stream);

// Memory of the contribution index, per grid. Zero for grids outside the indexed path.
std::size_t indexed_splat_bytes(int width, int height);
// Each job is finished before the next. Their outputs must overlap none of their inputs.
cudaError_t launch_indexed_splats(const SoftSplatBatch& batch, void* scratch, std::size_t bytes,
                                  cudaStream_t stream);

}  // namespace kirari::gpu::cuda
