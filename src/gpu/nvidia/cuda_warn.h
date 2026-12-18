// The CUDA calls whose failure stops nothing (release, destruction, measurement, versions): logged on the
// "cuda" channel and the pending error cleared, instead of being silently ignored. A sticky error stays: the
// next checked call returns it as DeviceLost. For .cpp files only (core/log.h does not go into nvcc).
#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <string_view>

#include "core/log.h"
#include "gpu/nvidia/cuda_status.h"

namespace kirari::gpu::cuda {

inline void cuda_warn(cudaError_t error, std::string_view call) noexcept {
  if (error == cudaSuccess) return;
  static_cast<void>(clear_error());
  try {
    log_channel("cuda")->warn("{} : {} ({})", call, cudaGetErrorName(error), cudaGetErrorString(error));
  } catch (...) {  // NOLINT(bugprone-empty-catch): the log itself failed, nothing else to do
  }
}

inline void cuda_warn(CUresult result, std::string_view call) noexcept {
  if (result == CUDA_SUCCESS) return;
  const char* label = nullptr;
  if (cuGetErrorName(result, &label) != CUDA_SUCCESS || label == nullptr) label = "CUresult inconnu";
  try {
    log_channel("cuda")->warn("{} : {}", call, label);
  } catch (...) {  // NOLINT(bugprone-empty-catch): the log itself failed, nothing else to do
  }
}

}  // namespace kirari::gpu::cuda
