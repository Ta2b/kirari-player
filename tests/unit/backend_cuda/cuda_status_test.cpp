#include "gpu/nvidia/cuda_status.h"

#include <catch2/catch_test_macros.hpp>

namespace kirari::gpu::cuda {

TEST_CASE("CUDA : une erreur collante est un appareil perdu, les autres un appel refusé",
          "[backend_cuda][cuda][sans_gpu]") {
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
TEST_CASE("CUDA : aucune erreur en attente dans un processus neuf", "[backend_cuda][cuda]") {
  CHECK(clear_error() == cudaSuccess);
}

TEST_CASE("CUDA : l'erreur collante de l'essai est conservée sans état runtime ni flux",
          "[backend_cuda][cuda][sans_gpu]") {
  CHECK(trial_cuda_refusal(cudaErrorIllegalAddress, "essai").code == RefusalCode::DeviceLost);
  CHECK(trial_cuda_refusal(cudaErrorLaunchTimeout, "essai").code == RefusalCode::DeviceLost);
  CHECK(drain_trial(nullptr, "aucun flux"));
  const auto lost = trial_drain_result(cudaErrorIllegalAddress, "fin non prouvée");
  REQUIRE_FALSE(lost);
  CHECK(lost.error().code == RefusalCode::DeviceLost);
  const auto unproven = trial_drain_result(cudaErrorInvalidValue, "fin non prouvée");
  REQUIRE_FALSE(unproven);
  CHECK(unproven.error().code == RefusalCode::DeviceLost);
}

}  // namespace kirari::gpu::cuda
