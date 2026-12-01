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
using kirari::gpu::cuda::FusedGlueParams;
using kirari::gpu::cuda::rife_native::Params;
constexpr const char* kGlue =
    "_ZN6kirari3gpu4cuda11rife_native52_GLOBAL__N__7a14204d_19_rife_native_glue_cu_4031f57511glue"
    "_stagedILi4ELb1ELb1ELi1ELNS2_3AccE0EEEvNS2_6ParamsENS1_15FusedGlueParamsE";
constexpr const char* kStride =
    "_ZN6kirari3gpu4cuda11rife_native11conv_kernelILi16ELi32ELi3ELi2ELi1ELNS2_2InE0ELNS2_3OutE0ELNS2"
    "_3AccE0ELb0ELb0EEEvNSt11conditionalIXT8_ENS2_11BatchParamsENS2_6ParamsEE4typeE";
constexpr const char* kResidual =
    "_ZN6kirari3gpu4cuda11rife_native8resident24resident_residual_kernelILi1ELNS2_3AccE0EEEvNS2_6ParamsE";
constexpr std::array<std::size_t, 4> kSizes{544 * 960 * 16 * 2, 272 * 480 * 32 * 2, 9 * 16 * 32 * 2,
                                            2 * 32 * sizeof(float)};

struct Capture {
  std::byte* snapshot = nullptr;
  const void* input = nullptr;
  cudaStream_t stream = nullptr;
  const void* glue = nullptr;
  const void* conv = nullptr;
  unsigned bodies = 0;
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

void glue(void** args, cudaStream_t stream) {
  const auto& p = *static_cast<const Params*>(args[0]);
  const auto& g = *static_cast<const FusedGlueParams*>(args[1]);
  if (g.input != capture.input) return;
  if (capture.glue || g.flows != 4 || g.reduce != 1 || g.x_pitch != 4 || g.height != 1088 ||
      g.width != 1920 || g.out_height != 1088 || g.out_width != 1920 ||
      !p.out || p.out_ld != 16 || p.oh != 544 || p.ow != 960) {
    capture.bad = true;
    return;
  }
  capture.stream = stream;
  capture.glue = p.out;
}

bool stride_shape(const Params& p) {
  return p.in && p.out && p.w && p.bias && p.slope && !p.skip && p.in != p.out &&
         p.ih == 544 && p.iw == 960 && p.in_ld == 16 && p.cin == 16 && p.in_slope == 1.F &&
         p.oh == 272 && p.ow == 480 && p.out_ld == 32 && p.out_ch == 32 && p.tiles == 1 && p.ksplit == 1;
}

cudaError_t stride(cudaKernel_t kernel, dim3 grid, dim3 block, void** args,
                   std::size_t shared, cudaStream_t stream) {
  const auto& p = *static_cast<const Params*>(args[0]);
  cudaStreamCaptureStatus status{};
  if (!capture.glue || capture.glue != p.in || capture.stream != stream || capture.conv || !stride_shape(p) ||
      cudaStreamIsCapturing(stream, &status) != cudaSuccess || status != cudaStreamCaptureStatusNone)
    capture.bad = true;
  if (!capture.bad) {
    capture.copy(capture.slot(0), p.in, kSizes[0]);
    capture.copy(capture.slot(2), p.w, kSizes[2]);
    capture.copy(capture.slot(3), p.bias, kSizes[3] / 2);
    capture.copy(capture.slot(3) + kSizes[3] / 2, p.slope, kSizes[3] / 2);
  }
  const auto result = __real___cudaLaunchKernel(kernel, grid, block, args, shared, stream);
  if (result != cudaSuccess) capture.bad = true;
  if (!capture.bad) {
    capture.copy(capture.slot(1), p.out, kSizes[1]);
    capture.conv = p.out;
  }
  return result;
}
}  // namespace

extern "C" __attribute__((visibility("default"))) int kirari_probe_b4_arm(const void* input, const void* flow,
                                                                          const void* mask) {
  const std::lock_guard lock(mutex);
  if (capture.snapshot || !input || !flow || !mask) return 1;
  void* memory = nullptr;
  const auto result = cudaMallocHost(&memory, kSizes[0] + kSizes[1] + kSizes[2] + kSizes[3]);
  if (result != cudaSuccess) return static_cast<int>(result);
  capture = {.snapshot = static_cast<std::byte*>(memory), .input = input};
  armed.store(true, std::memory_order_release);
  return 0;
}

extern "C" __attribute__((visibility("default"))) int kirari_probe_b4_read(unsigned index, const void** data,
                                                                           std::size_t* bytes) {
  const std::lock_guard lock(mutex);
  if (!data || !bytes || index >= kSizes.size() || capture.bad || !capture.conv || capture.bodies != 8) {
    std::fprintf(stderr, "capture CUDA B4 conv pas 2 : colle=%d conv=%d résiduels=%u erreur=%d\n",
                 capture.glue != nullptr, capture.conv != nullptr, capture.bodies, capture.bad);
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
  if (armed.load(std::memory_order_acquire) && args && args[0] && grid.z == 1 &&
      block.x == 128 && block.y == 1 && block.z == 1) {
    const std::lock_guard lock(mutex);
    const char* name = nullptr;
    if (capture.snapshot && cuKernelGetName(&name, kernel) == CUDA_SUCCESS && name) {
      if (grid.x == 60 && grid.y == 136 && shared == 19824U && std::strcmp(name, kGlue) == 0 && args[1])
        glue(args, stream);
      if (grid.x == 15 && grid.y == 68 && capture.glue) {
        if (shared == 28080U && std::strcmp(name, kStride) == 0)
          return stride(kernel, grid, block, args, shared, stream);
        if (shared == 16320U && std::strcmp(name, kResidual) == 0) {
          const auto& p = *static_cast<const Params*>(args[0]);
          if (capture.bodies++ == 0 && (p.in != capture.conv || stream != capture.stream))
            capture.bad = true;
        }
      }
    }
  }
  return __real___cudaLaunchKernel(kernel, grid, block, args, shared, stream);
}
