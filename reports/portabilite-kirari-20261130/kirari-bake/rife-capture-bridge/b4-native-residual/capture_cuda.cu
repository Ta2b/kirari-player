#include <array>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cuda.h>
#include <mutex>

#include "gpu/cuda/backend/rife_fused_kernels.h"
#include "gpu/cuda/backend/rife_native_kernels.cuh"

extern "C" cudaError_t __real___cudaLaunchKernel(cudaKernel_t, dim3, dim3, void**, std::size_t, cudaStream_t);

namespace {
using kirari::gpu::cuda::FusedFinishParams;
using kirari::gpu::cuda::rife_native::Params;
constexpr const char* kBody =
    "_ZN6kirari3gpu4cuda11rife_native8resident24resident_residual_kernelILi1ELNS2_3AccE0EEEvNS2_6ParamsE";
constexpr const char* kHead =
    "_ZN6kirari3gpu4cuda11rife_native54_GLOBAL__N__6b349bfe_21_rife_native_finish_cu_f5358feb18"
    "finish_conv_kernelILi32ELi2ELNS2_3AccE0EEEvNS2_6ParamsENS1_17FusedFinishParamsE";
constexpr unsigned kLayers = 8;
constexpr std::size_t kActivation = 272 * 480 * 32 * 2;
constexpr std::size_t kWeights = 9 * 32 * 32 * 2;
constexpr std::size_t kChannels = 32 * sizeof(float);
constexpr std::array<std::size_t, 4> kSizes{
    kActivation, kLayers * kActivation, kLayers * kWeights, kLayers * 2 * kChannels};

struct Capture {
  std::byte* snapshot = nullptr;
  const void* input = nullptr;
  const void* flow = nullptr;
  const void* mask = nullptr;
  const void* last = nullptr;
  cudaStream_t stream = nullptr;
  unsigned seen = 0;
  unsigned heads = 0;
  bool bad = false;

  std::byte* slot(unsigned index) const {
    auto* out = snapshot;
    for (unsigned i = 0; i < index; ++i) out += kSizes[i];
    return out;
  }

  void copy(void* to, const void* from, std::size_t bytes) {
    if (cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) bad = true;
  }
};

Capture capture;
std::mutex mutex;
std::atomic<bool> armed{false};

bool matches(const Params& p) {
  return p.in && p.out && p.w && p.bias && p.slope && p.ih == 272 && p.iw == 480 &&
         p.oh == 272 && p.ow == 480 && p.in_ld == 32 && p.out_ld == 32 && p.in != p.out &&
         p.cin == 32 && p.out_ch == 32 && p.tiles == 1 && p.ksplit == 1 && p.in_slope == 1.F;
}

cudaError_t body(cudaKernel_t kernel, dim3 grid, dim3 block, void** args,
                 std::size_t shared, cudaStream_t stream) {
  const auto& p = *static_cast<const Params*>(args[0]);
  const unsigned layer = capture.seen++;
  cudaStreamCaptureStatus status{};
  if (layer >= kLayers || !matches(p) ||
      (layer != 0 && (capture.stream != stream || capture.last != p.in)) ||
      cudaStreamIsCapturing(stream, &status) != cudaSuccess || status != cudaStreamCaptureStatusNone) {
    capture.bad = true;
  }
  if (!capture.bad) {
    capture.stream = stream;
    if (layer == 0) capture.copy(capture.slot(0), p.in, kActivation);
    capture.copy(capture.slot(2) + layer * kWeights, p.w, kWeights);
    capture.copy(capture.slot(3) + layer * 2 * kChannels, p.bias, kChannels);
    capture.copy(capture.slot(3) + layer * 2 * kChannels + kChannels, p.slope, kChannels);
  }
  const auto result = __real___cudaLaunchKernel(kernel, grid, block, args, shared, stream);
  if (result != cudaSuccess) capture.bad = true;
  if (!capture.bad) {
    capture.copy(capture.slot(1) + layer * kActivation, p.out, kActivation);
    capture.last = p.out;
  }
  return result;
}

void head(void** args, cudaStream_t stream) {
  const auto& p = *static_cast<const Params*>(args[0]);
  const auto& f = *static_cast<const FusedFinishParams*>(args[1]);
  if (f.input != capture.input || f.flow != capture.flow || f.mask != capture.mask || f.image) return;
  ++capture.heads;
  if (f.width != 1920 || f.height != 1088 || p.in != capture.last || stream != capture.stream)
    capture.bad = true;
}
}  // namespace

extern "C" __attribute__((visibility("default"))) int kirari_probe_b4_arm(const void* input, const void* flow,
                                                                          const void* mask) {
  const std::lock_guard lock(mutex);
  if (capture.snapshot || !input || !flow || !mask) return 1;
  void* memory = nullptr;
  const auto result = cudaMallocHost(&memory, kSizes[0] + kSizes[1] + kSizes[2] + kSizes[3]);
  if (result != cudaSuccess) return static_cast<int>(result);
  capture = {.snapshot = static_cast<std::byte*>(memory), .input = input, .flow = flow, .mask = mask};
  armed.store(true, std::memory_order_release);
  return 0;
}

extern "C" __attribute__((visibility("default"))) int kirari_probe_b4_read(unsigned index, const void** data,
                                                                           std::size_t* bytes) {
  const std::lock_guard lock(mutex);
  if (!data || !bytes || index >= kSizes.size() || capture.bad || capture.seen != kLayers || capture.heads != 1) {
    std::fprintf(stderr, "capture CUDA B4 résident : couches=%u tête=%u erreur=%d\n",
                 capture.seen, capture.heads, capture.bad);
    return 1;
  }
  *data = capture.slot(index);
  *bytes = kSizes[index];
  return 0;
}

extern "C" __attribute__((visibility("default"))) void kirari_probe_b4_disarm() {
  const std::lock_guard lock(mutex);
  armed.store(false, std::memory_order_release);
  if (capture.stream) static_cast<void>(cudaStreamSynchronize(capture.stream));
  if (capture.snapshot) static_cast<void>(cudaFreeHost(capture.snapshot));
  capture = {};
}

extern "C" cudaError_t __wrap___cudaLaunchKernel(cudaKernel_t kernel, dim3 grid, dim3 block, void** args,
                                                 std::size_t shared, cudaStream_t stream) {
  if (armed.load(std::memory_order_acquire) && args && args[0] && grid.x == 15 &&
      block.x == 128 && block.y == 1 && block.z == 1) {
    const std::lock_guard lock(mutex);
    const char* name = nullptr;
    if (capture.snapshot && cuKernelGetName(&name, kernel) == CUDA_SUCCESS && name) {
      if (grid.y == 68 && grid.z == 1 && shared == 16320U && std::strcmp(name, kBody) == 0)
        return body(kernel, grid, block, args, shared, stream);
      if (grid.y == 34 && grid.z == 4 && shared == 23760U && std::strcmp(name, kHead) == 0 && args[1])
        head(args, stream);
    }
  }
  return __real___cudaLaunchKernel(kernel, grid, block, args, shared, stream);
}
