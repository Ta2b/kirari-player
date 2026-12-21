// The owned device memory and events, and the bench that tunes the shape of a native convolution at load time
// (kernels/conv/bench.cu), shared by the native networks. Read by nvcc only (C++20).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <utility>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/sums.h"

namespace kirari::gpu::cuda::conv_native {

constexpr std::int64_t align256(std::int64_t bytes) {
  return (bytes + 255) / 256 * 256;
}

class Event {
 public:
  Event() {
    if (cudaEventCreate(&event_) != cudaSuccess) event_ = nullptr;
  }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
  ~Event() {
    if (event_ != nullptr) static_cast<void>(cudaEventDestroy(event_));
  }
  cudaEvent_t get() const { return event_; }

 private:
  cudaEvent_t event_ = nullptr;
};

// The tuning bench, on the stream lane: an input of varied values between -1 and 1 (a layout defect does not
// go unnoticed, as it would on a uniform input) and an output at the size of the largest layer seen, the
// output of the reference shape, the partial sums. It tunes the layers of the native RIFE network
// (nets/rife/net.cu) for DistilDRBA's generic path, and for RIFE under the KIRARI_AB_RIFE_TUNE trial; GMFSS's
// IFNet keeps the reference shape. A shape is a launch to it (Shot).
class Bench {
 public:
  struct Timing {
    float ms = std::numeric_limits<float>::infinity();  // infinite: the shape does not launch (resources)
    bool differs = false;  // its output differs from the reference by one bit: rejected, not timed
  };
  // A shape of a layer: the bytes it reads (in also serves as the residual), writes and partially sums (K
  // split), and its launch from in to out on the given lane. A kept shape returns the FP16 bits of the
  // reference: the tuning chooses the speed, never the image.
  struct Shot {
    std::int64_t in_bytes = 0;
    std::int64_t out_bytes = 0;
    std::int64_t partial_bytes = 0;
    std::function<void(cudaStream_t, const __half* in, __half* out, float* partial)> enqueue;
  };
  explicit Bench(cudaStream_t stream) : stream_(stream) {}
  bool ready() const { return start_.get() != nullptr && stop_.get() != nullptr; }
  // The output of the shape: the reference of the following shapes.
  bool reference(const Shot& shot, std::string& error);
  // The time of the shape, in milliseconds: three launches captured in a graph, as in playback (a direct
  // launch would penalize the split of K, two kernels per layer), the best of three replays after one
  // warm-up; before that, a launch on an output filled with NaN, compared with the reference (an unwritten
  // value does not pass), and a shape that differs is returned without being timed. Nothing, and error
  // filled, on a CUDA error.
  std::optional<Timing> time(const Shot& shot, std::string& error);

 private:
  bool reserve(const Shot& shot, std::string& error);
  cudaError_t poison(const DeviceBuffer& out, const Shot& shot);
  // Does the output of the last launch differ from the reference? Nothing on a CUDA error.
  std::optional<bool> differs(const Shot& shot, std::string& error);
  static bool failed(const char* what, cudaError_t result, std::string& error);

  cudaStream_t stream_;
  DeviceBuffer in_, out_, ref_, partial_, stats_;
  std::int64_t in_bytes_ = 0, out_bytes_ = 0, partial_bytes_ = 0;
  Event start_, stop_;
};

}  // namespace kirari::gpu::cuda::conv_native
