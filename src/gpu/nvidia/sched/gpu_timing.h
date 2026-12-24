// GPU time of a stage, measured by pairs of CUDA events on the backend's stream and read back without a host
// wait: a pair is only read once its second event has passed. profile() sums up all measurements since
// creation (end-of-playback profile).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <string>

#include "core/sample_reservoir.h"
#include "gpu/gpu_profile.h"

namespace kirari::gpu::cuda {

class GpuTiming {
 public:
  static constexpr std::size_t kPairs = 16;

  explicit GpuTiming(std::string label);
  ~GpuTiming();
  GpuTiming(const GpuTiming&) = delete;
  GpuTiming& operator=(const GpuTiming&) = delete;

  void begin(cudaStream_t stream);
  void end(cudaStream_t stream);
  // Reads back the finished pairs without waiting.
  GpuStageSummary profile();

 private:
  void collect();

  std::string label_;
  std::array<cudaEvent_t, kPairs> start_{};
  std::array<cudaEvent_t, kPairs> stop_{};
  cudaStream_t open_stream_ = nullptr;  // the queue of the start of the open pair
  std::size_t begun_ = 0;               // pairs started
  std::size_t ended_ = 0;               // pairs finished (second event recorded)
  std::size_t read_ = 0;                // pairs read back
  static constexpr std::size_t kMaxAll = 1 << 18;
  // All counted, a uniform sample kept beyond kMaxAll.
  core::SampleReservoir<float> all_{kMaxAll};
};

}  // namespace kirari::gpu::cuda
