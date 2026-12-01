#include <array>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cuda.h>
#include <mutex>

#include "capture_layout.h"
#include "gpu/cuda/backend/rife_fused_kernels.h"
#include "gpu/cuda/backend/rife_native_kernels.cuh"

extern "C" cudaError_t __real___cudaLaunchKernel(cudaKernel_t, dim3, dim3, void**, std::size_t, cudaStream_t);

namespace {
using kirari::gpu::cuda::FusedFinishParams;
using kirari::gpu::cuda::FusedGlueParams;
using kirari::gpu::cuda::rife_native::Params;
using namespace glue65;
constexpr const char* kGlue =
    "_ZN6kirari3gpu4cuda11rife_native52_GLOBAL__N__7a14204d_19_rife_native_glue_cu_4031f57511glue"
    "_stagedILi4ELb1ELb1ELi1ELNS2_3AccE0EEEvNS2_6ParamsENS1_15FusedGlueParamsE";
constexpr const char* kStride =
    "_ZN6kirari3gpu4cuda11rife_native11conv_kernelILi16ELi32ELi3ELi2ELi1ELNS2_2InE0ELNS2_3OutE0ELNS2"
    "_3AccE0ELb0ELb0EEEvNSt11conditionalIXT8_ENS2_11BatchParamsENS2_6ParamsEE4typeE";
constexpr const char* kHead =
    "_ZN6kirari3gpu4cuda11rife_native54_GLOBAL__N__6b349bfe_21_rife_native_finish_cu_f5358feb18"
    "finish_conv_kernelILi32ELi2ELNS2_3AccE0EEEvNS2_6ParamsENS1_17FusedFinishParamsE";

struct Capture {
  std::byte* snapshot = nullptr;
  const void* input = nullptr;
  const void* flow = nullptr;
  const void* mask = nullptr;
  const void* activation = nullptr;
  const void* compact = nullptr;
  cudaStream_t stream = nullptr;
  unsigned glue = 0;
  unsigned conv = 0;
  unsigned head = 0;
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

bool matches(const Params& p, const FusedGlueParams& g) {
  if (!g.encode || !g.encode_b || !g.x || g.flows != 4 || g.reduce != 1 || g.x_pitch != 4 || !g.encode_hwc4 ||
      g.height != kH || g.width != kW || g.out_height != kH || g.out_width != kW ||
      !p.out || !p.w || !p.bias || !p.slope || p.skip || p.in_slope != 1.F || p.cin != 32 || p.tiles != 1 ||
      p.ksplit != 1 || p.out_ld != 16 || p.out_ch != 16 || p.oh != kH / 2 || p.ow != kW / 2)
    return false;
  for (unsigned i = 0; i < kScales.size(); ++i) {
    const auto& source = g.source[i];
    if (!source.y || source.scale != kScales[i] || source.pitch != 56 ||
        source.width != kW / (2 * source.scale) || source.height != kH / (2 * source.scale))
      return false;
  }
  return true;
}

cudaError_t record(cudaKernel_t kernel, dim3 grid, dim3 block, void** args,
                  std::size_t shared, cudaStream_t stream) {
  const auto& p = *static_cast<const Params*>(args[0]);
  const auto& g = *static_cast<const FusedGlueParams*>(args[1]);
  if (g.input != capture.input) return __real___cudaLaunchKernel(kernel, grid, block, args, shared, stream);
  cudaStreamCaptureStatus status{};
  if (++capture.glue != 1 || !matches(p, g) ||
      cudaStreamIsCapturing(stream, &status) != cudaSuccess || status != cudaStreamCaptureStatusNone)
    capture.bad = true;
  if (!capture.bad) {
    capture.stream = stream;
    capture.activation = p.out;
    capture.compact = g.x;
    const std::array sources{g.input, g.encode, g.encode_b, g.source[0].y, g.source[1].y, g.source[2].y, g.source[3].y};
    auto* dest = capture.slot(0);
    for (unsigned i = 0; i < sources.size(); ++i) {
      const auto bytes = static_cast<std::size_t>(2 * kSources[i]);
      capture.copy(dest, sources[i], bytes);
      dest += bytes;
    }
    capture.copy(capture.slot(2), p.w, kSizes[2]);
    capture.copy(capture.slot(3), p.bias, 2 * kEpilogue);
    capture.copy(capture.slot(3) + 2 * kEpilogue, p.slope, 2 * kEpilogue);
  }
  const auto result = __real___cudaLaunchKernel(kernel, grid, block, args, shared, stream);
  if (result != cudaSuccess) capture.bad = true;
  if (!capture.bad) {
    capture.copy(capture.slot(1), p.out, kSizes[1]);
    capture.copy(capture.slot(3) + 4 * kEpilogue, g.x, 2 * kCompact);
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
  capture = {.snapshot = static_cast<std::byte*>(memory), .input = input, .flow = flow, .mask = mask};
  armed.store(true, std::memory_order_release);
  return 0;
}

extern "C" __attribute__((visibility("default"))) int kirari_probe_b4_read(unsigned index, const void** data,
                                                                           std::size_t* bytes) {
  const std::lock_guard lock(mutex);
  if (!data || !bytes || index >= kSizes.size() || capture.bad || capture.glue != 1 || capture.conv != 1 ||
      capture.head != 1) {
    std::fprintf(stderr, "capture CUDA B4 nœud 65 : colle=%u conv=%u tête=%u erreur=%d\n",
                 capture.glue, capture.conv, capture.head, capture.bad);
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
  if (armed.load(std::memory_order_acquire) && args && args[0] &&
      block.x == 128 && block.y == 1 && block.z == 1) {
    const std::lock_guard lock(mutex);
    const char* name = nullptr;
    if (capture.snapshot && cuKernelGetName(&name, kernel) == CUDA_SUCCESS && name) {
      if (grid.x == 60 && grid.y == 136 && grid.z == 1 && shared == 19824U && std::strcmp(name, kGlue) == 0 &&
          args[1])
        return record(kernel, grid, block, args, shared, stream);
      if (grid.x == 15 && grid.y == 68 && grid.z == 1 && shared == 28080U && std::strcmp(name, kStride) == 0) {
        const auto& p = *static_cast<const Params*>(args[0]);
        if (p.in == capture.activation && stream == capture.stream) ++capture.conv;
      }
      if (grid.x == 15 && grid.y == 34 && grid.z == 4 && shared == 23760U && std::strcmp(name, kHead) == 0 &&
          args[1]) {
        const auto& f = *static_cast<const FusedFinishParams*>(args[1]);
        if (f.input == capture.input && f.flow == capture.flow && f.mask == capture.mask && !f.image &&
            f.x_last == capture.compact && f.x_pitch == 4 && stream == capture.stream)
          ++capture.head;
      }
    }
  }
  return __real___cudaLaunchKernel(kernel, grid, block, args, shared, stream);
}
