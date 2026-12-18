// GPU time of a stage, measured by pairs of CUDA events on the backend's stream and read back without a host
// wait: a pair is only read once its second event has passed. With a reporter, every kReport measurements,
// the median and the 95th percentile go to the backend log; summary() sums up all measurements since creation
// (end-of-playback profile).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "core/sample_reservoir.h"
#include "gpu/gpu_profile.h"

namespace kirari::gpu::cuda {

class GpuTiming {
 public:
  static constexpr std::size_t kPairs = 16;
  static constexpr std::size_t kReport = 240;
  using Report = std::function<void(std::string_view)>;

  GpuTiming(std::string label, Report report);
  ~GpuTiming();
  GpuTiming(const GpuTiming&) = delete;
  GpuTiming& operator=(const GpuTiming&) = delete;

  void begin(cudaStream_t stream);
  void end(cudaStream_t stream);
  // "label: median 4.37 ms, p95 5.10 ms (1234 measurements)", or nothing without a measurement. Reads back
  // the finished pairs without waiting.
  std::string summary();
  // The summary of all measurements since creation.
  GpuStageSummary profile();
  const std::string& label() const { return label_; }

 private:
  void collect();

  std::string label_;
  Report report_;
  std::array<cudaEvent_t, kPairs> start_{};
  std::array<cudaEvent_t, kPairs> stop_{};
  cudaStream_t open_stream_ = nullptr;  // the queue of the start of the open pair
  std::size_t begun_ = 0;               // pairs started
  std::size_t ended_ = 0;               // pairs finished (second event recorded)
  std::size_t read_ = 0;                // pairs read back
  std::vector<float> samples_;
  static constexpr std::size_t kMaxAll = 1 << 18;
  // All measurements, for summary(): all counted, a uniform sample beyond kMaxAll.
  core::SampleReservoir<float> all_{kMaxAll};
};

// The latency of a source, from its ingestion to the end of its SPAN: the two ends are matched by a key (the
// address of the ingested tensor, which SPAN reads), on queues that may differ (lanes); the events of the
// same card compare from one queue to another. At most kOpen sources in flight: the oldest one not yet
// finished is forgotten.
class GpuSpan {
 public:
  static constexpr std::size_t kOpen = 16;
  explicit GpuSpan(std::string label);
  ~GpuSpan();
  GpuSpan(const GpuSpan&) = delete;
  GpuSpan& operator=(const GpuSpan&) = delete;

  void start(std::uintptr_t key, cudaStream_t stream);
  void finish(std::uintptr_t key, cudaStream_t stream);
  std::string summary();
  GpuStageSummary profile();

 private:
  struct Pair {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    std::uintptr_t key = 0;
    enum class State : unsigned char { Free, Started, Finished } state = State::Free;
  };
  void collect();

  std::string label_;
  std::array<Pair, kOpen> pairs_{};
  std::size_t next_ = 0;  // the next pair to take (rotates)
  static constexpr std::size_t kMaxAll = 1 << 18;
  core::SampleReservoir<float> all_{kMaxAll};
};

}  // namespace kirari::gpu::cuda
