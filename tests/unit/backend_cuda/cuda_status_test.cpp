#include "gpu/nvidia/cuda_status.h"

#include <catch2/catch_test_macros.hpp>

namespace kirari::gpu::cuda {

TEST_CASE("CUDA: a sticky error is a lost device, the others a refused call",
          "[backend_cuda][cuda][no_gpu]") {
  CHECK(sticky(cudaErrorIllegalAddress));
  CHECK(sticky(cudaErrorLaunchFailure));
  CHECK(sticky(cudaErrorLaunchTimeout));
  // Windows TDR, Xid 79.
  CHECK(sticky(cudaErrorUnknown));
  CHECK(sticky(cudaErrorDevicesUnavailable));
  CHECK(sticky(cudaErrorExternalDevice));
  CHECK(cuda_refusal(cudaErrorUnknown, "cudaStreamQuery").code == RefusalCode::DeviceLost);
  CHECK(lost_refusal(cudaErrorInvalidValue, "cudaStreamQuery").code == RefusalCode::DeviceLost);
  // Full video memory has its own sentence.
  CHECK(cuda_refusal(cudaErrorMemoryAllocation, "cudaMalloc").code == RefusalCode::GpuMemoryExhausted);
  CHECK_FALSE(sticky(cudaSuccess));
  CHECK_FALSE(sticky(cudaErrorMemoryAllocation));
  CHECK_FALSE(sticky(cudaErrorInvalidValue));
  CHECK(cuda_refusal(cudaErrorIllegalAddress, "cudaGraphLaunch").code == RefusalCode::DeviceLost);
  CHECK(cuda_refusal(cudaErrorInvalidValue, "cudaGraphLaunch").code == RefusalCode::VendorCallFailed);
}

// Without a driver, cudaGetLastError may return the runtime's initialization failure: this case stays on CUDA
// machines.
TEST_CASE("CUDA: no pending error in a fresh process", "[backend_cuda][cuda]") {
  CHECK(clear_error() == cudaSuccess);
}

// D01-01: a refused call does not leave its code to the next launcher, which reads cudaGetLastError().
TEST_CASE("CUDA: a refused allocation leaves no pending error", "[backend_cuda][cuda]") {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) SKIP("no NVIDIA GPU");
  void* huge = nullptr;
  const auto refused = cuda_check(cudaMalloc(&huge, std::size_t{1} << 50), "cudaMalloc");
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::GpuMemoryExhausted);
  CHECK(cudaGetLastError() == cudaSuccess);
}

TEST_CASE("CUDA: the sticky error of the trial is kept without runtime state or stream",
          "[backend_cuda][cuda][no_gpu]") {
  CHECK(trial_cuda_refusal(cudaErrorIllegalAddress, "trial").code == RefusalCode::DeviceLost);
  CHECK(trial_cuda_refusal(cudaErrorLaunchTimeout, "trial").code == RefusalCode::DeviceLost);
  CHECK(drain_trial(nullptr, "no stream"));
  const auto lost = trial_drain_result(cudaErrorIllegalAddress, "end not proven");
  REQUIRE_FALSE(lost);
  CHECK(lost.error().code == RefusalCode::DeviceLost);
  const auto unproven = trial_drain_result(cudaErrorInvalidValue, "end not proven");
  REQUIRE_FALSE(unproven);
  CHECK(unproven.error().code == RefusalCode::DeviceLost);
}

}  // namespace kirari::gpu::cuda
