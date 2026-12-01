// Injection de copies/drain CUDA dans la garde produit exacte ; aucun contexte ni lib CUDA réelle.
#include <array>
#include <cstring>
#include <iostream>

#include "candidate-full-f32-reviewed/src/gpu/cuda/backend/gmfss_split_guard.cpp"

namespace {
cudaError_t copy_result = cudaSuccess, drain_result = cudaSuccess;
cudaStream_t expected_stream = nullptr;
const void* queued_source = nullptr;
void* queued_target = nullptr;
std::size_t queued_size = 0;
int copy_calls = 0, drain_calls = 0;
}  // namespace
extern "C" cudaError_t CUDARTAPI cudaMemcpyAsync(void* to, const void* from, std::size_t bytes,
                                                 cudaMemcpyKind, cudaStream_t stream) {
  if (stream != expected_stream) return cudaErrorInvalidValue;
  ++copy_calls;
  if (copy_result == cudaSuccess) {
    queued_source = from;
    queued_target = to;
    queued_size = bytes;
  }
  return copy_result;
}
extern "C" cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t stream) {
  if (stream != expected_stream) return cudaErrorInvalidValue;
  ++drain_calls;
  // Le DMA simulé ne s'effectue qu'au drainage, pas au retour de cudaMemcpyAsync.
  if (drain_result == cudaSuccess && queued_source) std::memcpy(queued_target, queued_source, queued_size);
  queued_source = nullptr;
  return drain_result;
}
extern "C" cudaError_t CUDARTAPI cudaGetLastError() {
  return cudaSuccess;
}
extern "C" const char* CUDARTAPI cudaGetErrorName(cudaError_t) {
  return "cudaErrorInjected";
}
extern "C" const char* CUDARTAPI cudaGetErrorString(cudaError_t) {
  return "erreur injectée";
}

int main() {
  using namespace kirari;
  using namespace kirari::gpu::cuda;
  expected_stream = reinterpret_cast<cudaStream_t>(std::uintptr_t{1});
  std::array<std::uint16_t, 3> source{1, 2, 3}, dest{};
  auto run = [&] {
    return guard_copy(dest.data(), source.data(), sizeof(source), cudaMemcpyHostToDevice, expected_stream,
                      "garde injectée");
  };
  if (!run() || dest != source || copy_calls != 1 || drain_calls != 1) return 1;
  copy_result = cudaErrorInvalidValue;
  auto copy_bad = run();
  if (copy_bad || copy_bad.error().code != RefusalCode::VendorCallFailed ||
      !fused_trial::may_fallback(copy_bad.error().code, true) || drain_calls != 2)
    return 2;
  copy_result = cudaSuccess;
  drain_result = cudaErrorInvalidValue;
  auto drain_bad = run();
  if (drain_bad || drain_bad.error().code != RefusalCode::DeviceLost ||
      !fused_trial::fatal(drain_bad.error().code) || fused_trial::may_fallback(drain_bad.error().code, false))
    return 3;
  copy_result = cudaErrorInvalidValue;
  auto both_bad = run();
  if (both_bad || both_bad.error().code != RefusalCode::DeviceLost || drain_calls != 4) return 4;
  std::cout << "DMA sur le flux correct, drain prouvé, erreur nonsticky de drainage fatalement refusée\n";
}
