// The CUDA backend loaded by its path (dlopen, LoadLibrary), as the player loads it, and the round trip of
// FP16 tensors with the host: shared by the backend tests.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cuda_runtime_api.h>
#include <filesystem>
#include <type_traits>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "gpu/backend.h"
#include "kernels/ref/half.h"

namespace kirari::test {

// A KIRARI_AB_ bench variable set for the duration of a test (the backend reads it at its creation), then
// removed.
struct BenchVariable {
  const char* name;
  BenchVariable(const char* variable, const char* value) : name(variable) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
  }
  BenchVariable(const BenchVariable&) = delete;
  BenchVariable& operator=(const BenchVariable&) = delete;
  ~BenchVariable() {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
  }
};

// In backend_fixture.cpp: <windows.h> stays there, its macros (small, near, far…) out of the tests. path: the
// library to load, the CUDA module by default (the Vulkan module for the cross parity).
void* open_backend_library(const char* path = KIRARI_BACKEND_CUDA);
void close_backend_library(void* handle);
void* backend_symbol(void* handle, const char* name);

struct Library {
  void* handle = nullptr;
  explicit Library(const char* path = KIRARI_BACKEND_CUDA) : handle(open_backend_library(path)) {}
  Library(const Library&) = delete;
  Library& operator=(const Library&) = delete;
  Library(Library&&) = delete;
  Library& operator=(Library&&) = delete;
  ~Library() { close_backend_library(handle); }
  template <class F>
  F* symbol(const char* name) const {
    return reinterpret_cast<F*>(backend_symbol(handle, name));
  }
};

inline bool has_cuda() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return false;
  // A direct kernel test may initialize the context before the first engine.
  REQUIRE(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync) == cudaSuccess);
  return true;
}

struct Loaded {
  Library library;
  gpu::Backend* backend = nullptr;
  Refusal refusal{};
  std::filesystem::path cache;

  // trials: BackendInit::trials; dir: the folder of the engines and verdicts (a new folder redoes the native
  // kernels' tuning); module: the backend's library.
  explicit Loaded(std::uint32_t trials = 0,
                  std::filesystem::path dir = std::filesystem::path(KIRARI_TEST_CACHE_DIR),
                  const char* module = KIRARI_BACKEND_CUDA)
      : library(module), cache(std::move(dir)) {
    REQUIRE(library.handle != nullptr);
    std::filesystem::create_directories(cache);
    const gpu::BackendInit init{.cache_dir = cache, .trials = trials, .refusal = &refusal};
    backend = library.symbol<std::remove_pointer_t<gpu::BackendCreateFn>>("kirari_backend_create")(
        gpu::kBackendAbi, &init);
  }
  ~Loaded() {
    if (backend != nullptr) {
      library.symbol<std::remove_pointer_t<gpu::BackendDestroyFn>>("kirari_backend_destroy")(backend);
    }
  }
};

// RGB FP16 planes of the tensor, read back on the host.
inline std::vector<float> download(const gpu::Tensor& tensor) {
  std::size_t count = 1;
  for (const auto d : tensor.shape.dims) count *= static_cast<std::size_t>(d);
  std::vector<std::uint16_t> half(count);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  REQUIRE(cudaMemcpy(half.data(), reinterpret_cast<const void*>(tensor.handle), count * 2,
                     cudaMemcpyDeviceToHost) == cudaSuccess);
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; ++i) out[i] = kernels::ref::half_to_float(half[i]);
  return out;
}

// An FP16 tensor filled from the host, plane after plane. From pageable memory, cudaMemcpy returns as soon as
// the copy to the staging buffer is done, before the DMA ends; the backend's non-blocking stream does not
// wait for it: without the synchronization, its next kernel may read the old content (probable cause of the
// warp's 0.06 difference with --warp-l2, at the first instant after uploading the previous pair's flow).
inline void upload(const gpu::Tensor& tensor, const std::vector<float>& values) {
  std::vector<std::uint16_t> half(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) half[i] = kernels::ref::float_to_half(values[i]);
  REQUIRE(cudaMemcpy(reinterpret_cast<void*>(tensor.handle), half.data(), half.size() * 2,
                     cudaMemcpyHostToDevice) == cudaSuccess);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
}

// The flow of a motion under CUDA (gpu/kernel_ops.h, Motion::flow): the four values of a point side by side.
// From its four planes, and back.
template <typename T>
std::vector<T> flow_by_point(const std::vector<T>& planes) {
  const std::size_t points = planes.size() / 4;
  std::vector<T> out(planes.size());
  for (std::size_t i = 0; i < points; ++i)
    for (std::size_t c = 0; c < 4; ++c) out[4 * i + c] = planes[c * points + i];
  return out;
}
template <typename T>
std::vector<T> flow_in_planes(const std::vector<T>& by_point) {
  const std::size_t points = by_point.size() / 4;
  std::vector<T> out(by_point.size());
  for (std::size_t i = 0; i < points; ++i)
    for (std::size_t c = 0; c < 4; ++c) out[c * points + i] = by_point[4 * i + c];
  return out;
}

}  // namespace kirari::test
