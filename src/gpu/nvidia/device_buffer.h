#pragma once
// Device memory owned by a native engine or by the convolution bench: weights, biases and tables stored at
// load time, bench buffers. At least 256 bytes: an empty buffer keeps a valid address.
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

  // Replaces the previous allocation.
  cudaError_t allocate(std::size_t bytes) {
    release();
    const cudaError_t error = cudaMalloc(&ptr_, bytes < 256 ? 256 : bytes);
    if (error != cudaSuccess) ptr_ = nullptr;
    return error;
  }
  // Synchronous copy. From pageable memory, it returns as soon as the bytes are copied to the staging area
  // (runtime documentation, "API synchronization behavior"): a non-blocking lane does not follow it, the
  // other form serves when such a lane reads the buffer right away.
  cudaError_t upload(const void* host, std::size_t bytes) {
    if (const cudaError_t error = allocate(bytes); error != cudaSuccess) return error;
    return cudaMemcpy(ptr_, host, bytes, cudaMemcpyHostToDevice);
  }
  // On the stream lane, which the kernels that will read the buffer follow.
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
