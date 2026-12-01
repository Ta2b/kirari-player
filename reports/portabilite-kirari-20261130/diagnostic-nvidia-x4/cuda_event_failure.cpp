// Exerce le profil GPU avec un runtime CUDA factice, sans charger de pilote.
#include "gpu/cuda/backend/gpu_timing.h"

#include <iostream>
#include <memory>
#include <utility>

#include "core/log.h"

struct CUevent_st {
  float stamp = 0.0F;
  bool recorded = false;
};

namespace {

float clock_ms = 0.0F;
bool fail_next_record = false;

}  // namespace

cudaError_t cudaEventCreate(cudaEvent_t* event) {
  *event = new CUevent_st;
  return cudaSuccess;
}

cudaError_t cudaEventDestroy(cudaEvent_t event) {
  delete event;
  return cudaSuccess;
}

cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t) {
  clock_ms += 1.0F;
  // Un échec laisse la dernière estampille de cet événement inchangée.
  if (std::exchange(fail_next_record, false)) return cudaErrorInvalidResourceHandle;
  event->stamp = clock_ms;
  event->recorded = true;
  return cudaSuccess;
}

cudaError_t cudaEventQuery(cudaEvent_t) {
  return cudaSuccess;
}

cudaError_t cudaEventElapsedTime(float* result, cudaEvent_t start, cudaEvent_t stop) {
  if (!start->recorded || !stop->recorded) return cudaErrorInvalidResourceHandle;
  *result = stop->stamp - start->stamp;
  return cudaSuccess;
}

cudaError_t cudaGetLastError() {
  return cudaSuccess;
}

const char* cudaGetErrorName(cudaError_t) {
  return "cudaErrorInvalidResourceHandle";
}

const char* cudaGetErrorString(cudaError_t) {
  return "échec d'enregistrement injecté";
}

std::shared_ptr<spdlog::logger> kirari::log_channel(std::string_view) {
  static const auto logger = std::make_shared<spdlog::logger>("cuda-event-fake");
  return logger;
}

int main() {
  using kirari::gpu::cuda::GpuTiming;
  GpuTiming profile("warp et mélange", {});
  const auto measure = [&](bool start_fails, bool stop_fails) {
    fail_next_record = start_fails;
    profile.begin(nullptr);
    fail_next_record = stop_fails;
    profile.end(nullptr);
    fail_next_record = false;
  };
  for (std::size_t sample = 0; sample < GpuTiming::kPairs; ++sample) measure(false, false);
  measure(true, false);
  measure(false, true);
  measure(false, false);
  const auto result = profile.profile();
  std::cout << "mesures=" << result.count << " total=" << result.total_ms
            << " médiane=" << result.median_ms << " p95=" << result.p95_ms << '\n';
  return result.count == GpuTiming::kPairs + 1 &&
                 result.total_ms == static_cast<double>(GpuTiming::kPairs + 1) &&
                 result.median_ms == 1.0 && result.p95_ms == 1.0
             ? 0
             : 1;
}
