#pragma once
// Mémoire d'appareil possédée par un moteur natif ou par le banc des convolutions : poids, biais et tables
// rangés au chargement, tampons du banc. 256 octets au moins : un tampon vide garde une adresse valide.
#include <cstddef>
#include <cuda_runtime_api.h>
#include <utility>

namespace kirari::gpu::cuda {

class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept : ptr_(std::exchange(other.ptr_, nullptr)) {}
  DeviceBuffer& operator=(DeviceBuffer&&) = delete;
  ~DeviceBuffer() { release(); }

  // Remplace l'allocation précédente.
  cudaError_t allocate(std::size_t bytes) {
    release();
    const cudaError_t error = cudaMalloc(&ptr_, bytes < 256 ? 256 : bytes);
    if (error != cudaSuccess) ptr_ = nullptr;
    return error;
  }
  // Copie synchrone. Depuis la mémoire paginée, elle rend la main dès les octets copiés vers la zone de
  // transfert (documentation du runtime, « API synchronization behavior ») : une voie non bloquante ne la
  // suit pas, l'autre forme sert quand une telle voie lit aussitôt le tampon.
  cudaError_t upload(const void* host, std::size_t bytes) {
    if (const cudaError_t error = allocate(bytes); error != cudaSuccess) return error;
    return cudaMemcpy(ptr_, host, bytes, cudaMemcpyHostToDevice);
  }
  // Sur la voie stream, que suivent les noyaux qui liront le tampon.
  cudaError_t upload(const void* host, std::size_t bytes, cudaStream_t stream) {
    if (const cudaError_t error = allocate(bytes); error != cudaSuccess) return error;
    return cudaMemcpyAsync(ptr_, host, bytes, cudaMemcpyHostToDevice, stream);
  }
  template <class T>
  T* as() const {
    return static_cast<T*>(ptr_);
  }
  void release() {
    if (ptr_ != nullptr) static_cast<void>(cudaFree(std::exchange(ptr_, nullptr)));
  }

 private:
  void* ptr_ = nullptr;
};

}  // namespace kirari::gpu::cuda
