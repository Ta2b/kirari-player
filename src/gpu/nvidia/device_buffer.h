#pragma once
// Device memory: how it is taken, and the buffer that owns it.
#include <cstddef>
#include <cuda_runtime_api.h>
#include <utility>

namespace kirari::gpu::cuda {

// What the pool no longer lends, given back to the driver.
inline cudaError_t trim_pool() {
  int device = 0;
  cudaMemPool_t pool = nullptr;
  if (const cudaError_t e = cudaGetDevice(&device); e != cudaSuccess) return e;
  if (const cudaError_t e = cudaDeviceGetMemPool(&pool, device); e != cudaSuccess) return e;
  return cudaMemPoolTrimTo(pool, 0);
}

// take(), and again when CUDA refuses. Memory freed behind work in flight (cudaFreeAsync) goes neither to
// cudaMalloc nor to another queue before that work ends: when one engine replaces another on a card nearly
// full, CUDA refuses at once what the next milliseconds give back. The second attempt therefore waits for the
// device. The third trims the pool, which the Linux driver does by itself (Windows: not measured).
template <typename Take>
cudaError_t take_memory(const Take& take) {
  cudaError_t error = take();
  for (int attempt = 1; attempt < 3 && error == cudaErrorMemoryAllocation; ++attempt) {
    static_cast<void>(cudaGetLastError());
    error = attempt == 1 ? cudaDeviceSynchronize() : trim_pool();
    if (error == cudaSuccess) error = take();
  }
  return error;
}

inline cudaError_t device_malloc(void** memory, std::size_t bytes) {
  return take_memory([&] { return cudaMalloc(memory, bytes); });
}

// Memory of a native engine or of the convolution bench: weights, biases and tables stored at load time,
// bench buffers. At least 256 bytes: an empty buffer keeps a valid address.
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
    const cudaError_t error = device_malloc(&ptr_, bytes < 256 ? 256 : bytes);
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
