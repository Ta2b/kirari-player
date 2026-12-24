#include "gpu/nvidia/sched/gpu_timing.h"

#include <utility>

#include "gpu/nvidia/cuda_warn.h"

namespace kirari::gpu::cuda {

GpuTiming::GpuTiming(std::string label) : label_(std::move(label)) {
  for (std::size_t i = 0; i < kPairs; ++i) {
    cuda_warn(cudaEventCreate(&start_[i]), "cudaEventCreate");
    cuda_warn(cudaEventCreate(&stop_[i]), "cudaEventCreate");
  }
}

GpuTiming::~GpuTiming() {
  for (std::size_t i = 0; i < kPairs; ++i) {
    if (start_[i] != nullptr) cudaEventDestroy(start_[i]);
    if (stop_[i] != nullptr) cudaEventDestroy(stop_[i]);
  }
}

void GpuTiming::begin(cudaStream_t stream) {
  collect();
  // A pair left open (the previous step exited with an error between begin and end) is abandoned: closing it
  // here would measure from the start of the previous frame to the end of this one, a false peak in the
  // profile.
  if (begun_ != ended_) --begun_;
  if (begun_ - read_ >= kPairs) return;  // all in flight: skip
  cuda_warn(cudaEventRecord(start_[begun_ % kPairs], stream), "cudaEventRecord");
  open_stream_ = stream;
  ++begun_;
}

void GpuTiming::end(cudaStream_t stream) {
  if (ended_ == begun_) return;
  if (stream != open_stream_) {
    // End on another queue than the start (another lane, without a guaranteed dependency): the pair would
    // measure nothing correct, it is abandoned.
    --begun_;
    return;
  }
  cuda_warn(cudaEventRecord(stop_[ended_ % kPairs], stream), "cudaEventRecord");
  ++ended_;
}

void GpuTiming::collect() {
  while (read_ < ended_ && cudaEventQuery(stop_[read_ % kPairs]) == cudaSuccess) {
    float ms = 0.0F;
    if (cudaEventElapsedTime(&ms, start_[read_ % kPairs], stop_[read_ % kPairs]) == cudaSuccess) all_.add(ms);
    ++read_;
  }
}

GpuStageSummary GpuTiming::profile() {
  collect();
  // Percentiles of the sample, count and total of all measurements.
  GpuStageSummary out = summarize(label_, all_.kept());
  out.count = static_cast<std::size_t>(all_.seen());
  out.total_ms = all_.total();
  return out;
}

}  // namespace kirari::gpu::cuda
