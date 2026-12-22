// The bench of the native convolution tuning (kernels/conv/bench.h): each shape of a layer is launched on a
// varied input, its output compared bit for bit with that of the reference shape, then, if equal, timed in a
// graph.
#include <algorithm>
#include <cmath>
#include <cstdint>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/bench.h"

namespace kirari::gpu::cuda::conv_native {
namespace {

// Values between -1 and 1, from a hash of the index: each pixel and each channel differ.
__global__ void fill_kernel(__half* p, long n) {
  for (long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<long>(gridDim.x) * blockDim.x) {
    auto x = static_cast<std::uint32_t>(i) * 2654435761U;
    x ^= x >> 15U;
    x *= 2246822519U;
    x ^= x >> 13U;
    p[i] = __float2half(static_cast<float>(x & 0xFFFFU) / 32768.F - 1.F);
  }
}

// *flag: nonzero when a value differs from the reference by one bit, or is not finite.
__global__ void compare_kernel(const __half* want, const __half* got, long n, unsigned* flag) {
  unsigned off = 0;
  for (long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<long>(gridDim.x) * blockDim.x) {
    const float d = __half2float(got[i]) - __half2float(want[i]);
    if (!isfinite(d) || __half_as_ushort(want[i]) != __half_as_ushort(got[i])) off = 1;
  }
  off = __any_sync(0xFFFFFFFFU, off != 0) ? 1U : 0U;
  if ((threadIdx.x & 31U) == 0 && off != 0) atomicOr(flag, 1U);
}

unsigned blocks_for(long n) {
  return static_cast<unsigned>(std::clamp((n + 255) / 256, 1L, 1024L));
}

}  // namespace

bool Bench::failed(const char* what, cudaError_t result, std::string& error) {
  static_cast<void>(cudaGetLastError());  // a sticky error remains, for the caller
  error = std::string("bench of the native tuning (") + what + "): " + cudaGetErrorString(result);
  return false;
}

bool Bench::reserve(const Shot& shot, std::string& error) {
  // The size is kept only once allocated: after a refusal, a smaller shot does not take a null buffer for a
  // ready one.
  const auto grow = [&](DeviceBuffer& buffer, std::int64_t& have, std::int64_t want) {
    if (want <= have) return cudaSuccess;
    const cudaError_t allocated = buffer.allocate(static_cast<std::size_t>(want));
    if (allocated == cudaSuccess) have = want;
    return allocated;
  };
  const std::int64_t had = in_bytes_;
  cudaError_t result = grow(in_, in_bytes_, shot.in_bytes);
  if (result == cudaSuccess && in_bytes_ != had) {
    const long n = static_cast<long>(in_bytes_ / 2);
    fill_kernel<<<blocks_for(n), 256, 0, stream_>>>(in_.as<__half>(), n);
    result = cudaGetLastError();
  }
  if (result == cudaSuccess && shot.out_bytes > out_bytes_) {
    result = out_.allocate(static_cast<std::size_t>(shot.out_bytes));
    if (result == cudaSuccess) result = ref_.allocate(static_cast<std::size_t>(shot.out_bytes));
    if (result == cudaSuccess) out_bytes_ = shot.out_bytes;
  }
  if (result == cudaSuccess)
    result = grow(partial_, partial_bytes_, std::max<std::int64_t>(shot.partial_bytes, 256));
  if (result == cudaSuccess && stats_.as<void>() == nullptr) result = stats_.allocate(sizeof(unsigned));
  return result == cudaSuccess || failed("memory", result, error);
}

// The outputs start from NaN (0xFFFF in FP16): a value a shape does not write fails the comparison.
cudaError_t Bench::poison(const DeviceBuffer& out, const Shot& shot) {
  return cudaMemsetAsync(out.as<void>(), 0xFF, static_cast<std::size_t>(shot.out_bytes), stream_);
}

bool Bench::reference(const Shot& shot, std::string& error) {
  if (!reserve(shot, error)) return false;
  cudaError_t result = poison(ref_, shot);
  if (result == cudaSuccess) {
    shot.enqueue(stream_, in_.as<const __half>(), ref_.as<__half>(), partial_.as<float>());
    result = cudaGetLastError();
  }
  return result == cudaSuccess || failed("reference shape", result, error);
}

std::optional<bool> Bench::differs(const Shot& shot, std::string& error) {
  const long n = static_cast<long>(shot.out_bytes / 2);
  unsigned flag = 0;
  cudaError_t result = cudaMemsetAsync(stats_.as<void>(), 0, sizeof(flag), stream_);
  if (result == cudaSuccess) {
    compare_kernel<<<blocks_for(n), 256, 0, stream_>>>(ref_.as<const __half>(), out_.as<const __half>(), n,
                                                       stats_.as<unsigned>());
    result = cudaGetLastError();
  }
  if (result == cudaSuccess)
    result = cudaMemcpyAsync(&flag, stats_.as<void>(), sizeof(flag), cudaMemcpyDeviceToHost, stream_);
  if (result == cudaSuccess) result = cudaStreamSynchronize(stream_);
  if (result != cudaSuccess) {
    failed("comparison", result, error);
    return std::nullopt;
  }
  return flag != 0;
}

std::optional<Bench::Timing> Bench::time(const Shot& shot, std::string& error) {
  constexpr int kBatch = 3;
  if (!reserve(shot, error)) return std::nullopt;
  const auto run = [&] {
    shot.enqueue(stream_, in_.as<const __half>(), out_.as<__half>(), partial_.as<float>());
  };
  if (const cudaError_t result = poison(out_, shot); result != cudaSuccess) {
    failed("output", result, error);
    return std::nullopt;
  }
  run();
  if (const cudaError_t launched = cudaGetLastError(); launched != cudaSuccess) {
    // A shape whose registers or shared memory the card lacks does not launch: set aside. Any other refusal
    // (a shape sized wrong, a lost context) is an error, not a slow shape.
    if (launched == cudaErrorLaunchOutOfResources || launched == cudaErrorInvalidConfiguration)
      return Timing{};
    failed("launch", launched, error);
    return std::nullopt;
  }
  Timing timing;
  const std::optional<bool> off = differs(shot, error);
  if (!off) return std::nullopt;
  timing.differs = *off;
  if (timing.differs) return timing;  // rejected whatever its time: not timed
  cudaGraph_t graph = nullptr;
  cudaError_t result = cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal);
  if (result == cudaSuccess) {
    for (int i = 0; i < kBatch; ++i) run();
    result = cudaStreamEndCapture(stream_, &graph);
  }
  cudaGraphExec_t exec = nullptr;
  if (result == cudaSuccess) result = cudaGraphInstantiate(&exec, graph, 0);
  if (graph != nullptr) static_cast<void>(cudaGraphDestroy(graph));
  for (int batch = 0; batch <= 3 && result == cudaSuccess; ++batch) {
    result = cudaEventRecord(start_.get(), stream_);
    if (result == cudaSuccess) result = cudaGraphLaunch(exec, stream_);
    if (result == cudaSuccess) result = cudaEventRecord(stop_.get(), stream_);
    if (result == cudaSuccess) result = cudaEventSynchronize(stop_.get());
    float ms = 0.F;
    if (result == cudaSuccess) result = cudaEventElapsedTime(&ms, start_.get(), stop_.get());
    if (batch > 0) timing.ms = std::min(timing.ms, ms / kBatch);  // batch 0 warms up
  }
  if (exec != nullptr) static_cast<void>(cudaGraphExecDestroy(exec));
  if (result != cudaSuccess) {
    failed("chrono", result, error);
    return std::nullopt;
  }
  return timing;
}

}  // namespace kirari::gpu::cuda::conv_native
