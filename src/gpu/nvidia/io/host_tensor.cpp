// Copies hôte des tenseurs pour le verdict des noyaux natifs (gpu/kernel_ops.h, write_tensor et read_tensor) :
// hors de la lecture, une copie attendue sur la voie courante suffit.
#include <cstddef>
#include <cuda_runtime_api.h>
#include <format>
#include <span>

#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/tensorrt_backend.h"

namespace kirari::gpu::cuda {

namespace {

std::expected<void, Refusal> same_size(const Tensor& tensor, std::size_t bytes) {
  const std::uint64_t dense = dense_tensor_bytes(tensor.type, tensor.shape);
  if (tensor.handle == 0 || dense == 0 || dense != bytes)
    return std::unexpected(Refusal{RefusalCode::InputMismatch,
                                   std::format("copie hôte : {} octets pour un tenseur de {}", bytes, dense)});
  return {};
}

}  // namespace

std::expected<void, Refusal> TensorRtBackend::write_tensor(const Tensor& tensor, std::span<const std::byte> bytes) {
  if (auto ok = same_size(tensor, bytes.size()); !ok) return ok;
  if (auto ok = bind(); !ok) return ok;
  auto* device = reinterpret_cast<std::byte*>(tensor.handle) + tensor.offset;
  if (auto ok = cuda_check(cudaMemcpyAsync(device, bytes.data(), bytes.size(), cudaMemcpyHostToDevice, stream_),
                           "cudaMemcpyAsync (verdict)");
      !ok)
    return ok;
  return cuda_check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize (verdict)");
}

std::expected<void, Refusal> TensorRtBackend::read_tensor(const Tensor& tensor, std::span<std::byte> bytes) {
  if (auto ok = same_size(tensor, bytes.size()); !ok) return ok;
  if (auto ok = bind(); !ok) return ok;
  // Un réseau peut finir sur une autre voie que la courante : tout l'appareil est attendu.
  if (auto ok = cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize (verdict)"); !ok) return ok;
  const auto* device = reinterpret_cast<const std::byte*>(tensor.handle) + tensor.offset;
  if (auto ok = cuda_check(cudaMemcpyAsync(bytes.data(), device, bytes.size(), cudaMemcpyDeviceToHost, stream_),
                           "cudaMemcpyAsync (verdict)");
      !ok)
    return ok;
  return cuda_check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize (verdict)");
}

}  // namespace kirari::gpu::cuda
