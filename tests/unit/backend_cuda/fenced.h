// Values on the card between two pages of NaN: a kernel that reads outside the tensor it is given shows it
// in its output, one that writes there breaks the fence.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <limits>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "gpu/nvidia/device_buffer.h"

namespace kirari::test {

// T: halves (as their bits) or floats.
template <typename T>
class Fenced {
 public:
  explicit Fenced(std::span<const float> values) : count_(values.size()) {
    std::vector<T> all(count_ + 2 * kFence, kNan);
    std::ranges::transform(values, all.begin() + kFence, [](float v) {
      if constexpr (sizeof(T) == 2)
        return kernels::ref::float_to_half(v);
      else
        return v;
    });
    REQUIRE(buffer_.upload(all.data(), all.size() * sizeof(T)) == cudaSuccess);
  }
  // Nothing written yet.
  explicit Fenced(std::size_t count) : Fenced(std::vector<float>(count, 0.F)) {}

  T* get() const { return buffer_.template as<T>() + kFence; }
  std::vector<T> read() const {
    std::vector<T> all(count_ + 2 * kFence);
    REQUIRE(cudaMemcpy(all.data(), buffer_.template as<T>(), all.size() * sizeof(T),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    const auto nan = [](T v) {
      if constexpr (sizeof(T) == 2)
        return v == kNan;
      else
        return v != v;
    };
    REQUIRE(std::all_of(all.begin(), all.begin() + kFence, nan));
    REQUIRE(std::all_of(all.end() - kFence, all.end(), nan));
    return {all.begin() + kFence, all.end() - kFence};
  }

 private:
  static constexpr std::ptrdiff_t kFence = 4096;
  static constexpr T kNan = sizeof(T) == 2 ? T(0x7e00) : std::numeric_limits<T>::quiet_NaN();
  std::size_t count_;
  gpu::cuda::DeviceBuffer buffer_;
};
using FencedHalves = Fenced<std::uint16_t>;
using FencedFloats = Fenced<float>;

}  // namespace kirari::test
