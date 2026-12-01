#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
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

constexpr const char* kSymbol =
    "_ZN6kirari3gpu4cuda11rife_native54_GLOBAL__N__6b349bfe_21_rife_native_finish_cu_f5358feb18"
    "finish_conv_kernelILi32ELi2ELNS2_3AccE0EEEvNS2_6ParamsENS1_17FusedFinishParamsE";
constexpr std::array<std::size_t, 4> kSizes{272 * 480 * 32 * 2, 1088 * 1920 * 4 * 2, 16384 * 4, 4 * 64 * 4};
constexpr std::size_t kBytes = kSizes[0] + kSizes[1] + kSizes[2] + kSizes[3];

struct Capture {
  std::byte* snapshot = nullptr;
  const void* input = nullptr;
  const void* flow = nullptr;
  const void* mask = nullptr;
  cudaStream_t stream = nullptr;
  unsigned seen = 0;
  bool ready = false;
};

std::mutex g_mutex;
std::atomic<bool> g_armed{false};
Capture g_capture;

bool matches_shape(const Params& p, const FusedFinishParams& f) {
  return p.in && p.w && p.bias && p.ih == 272 && p.iw == 480 && p.oh == 272 && p.ow == 480 && p.in_ld == 32 &&
         p.cin == 32 && p.tiles == 2 && p.ksplit == 1 && p.in_slope == 1.F && f.x_last && f.width == 1920 &&
         f.height == 1088 && f.x_pitch == 4 && f.y_width == 960 && f.y_height == 544 &&
         f.input == g_capture.input && f.flow == g_capture.flow && f.mask == g_capture.mask &&
         f.image == nullptr;
}

void record_inputs(void** args, cudaStream_t stream) {
  g_capture.seen++;
  if (g_capture.seen != 1 || !args || !args[0] || !args[1]) return;
  const auto& p = *static_cast<const Params*>(args[0]);
  const auto& f = *static_cast<const FusedFinishParams*>(args[1]);
  if (!matches_shape(p, f)) return;
  cudaStreamCaptureStatus status{};
  if (cudaStreamIsCapturing(stream, &status) != cudaSuccess || status != cudaStreamCaptureStatusNone) return;
  g_capture.stream = stream;
  const std::array<const void*, 4> sources{p.in, f.x_last, p.w, p.bias};
  auto* dst = g_capture.snapshot;
  for (std::size_t i = 0; i < sources.size(); ++i) {
    if (cudaMemcpyAsync(dst, sources[i], kSizes[i], cudaMemcpyDeviceToHost, stream) != cudaSuccess) return;
    dst += kSizes[i];
  }
  g_capture.ready = true;
}

bool finite_halves(const std::byte* data, std::size_t bytes) {
  for (std::size_t i = 0; i < bytes; i += sizeof(std::uint16_t)) {
    std::uint16_t value = 0;
    std::memcpy(&value, data + i, sizeof(value));
    if ((value & 0x7c00U) == 0x7c00U) return false;
  }
  return true;
}

}  // namespace

extern "C" __attribute__((visibility("default"))) int kirari_probe_b4_arm(const void* input, const void* flow,
                                                                          const void* mask) {
  const std::lock_guard lock(g_mutex);
  if (g_capture.snapshot || !input || !flow || !mask) return 1;
  void* memory = nullptr;
  const auto result = cudaMallocHost(&memory, kBytes);
  if (result != cudaSuccess) return static_cast<int>(result);
  g_capture = {.snapshot = static_cast<std::byte*>(memory), .input = input, .flow = flow, .mask = mask};
  std::memset(g_capture.snapshot, 0x7e, kBytes);
  g_armed.store(true, std::memory_order_release);
  return 0;
}

extern "C" __attribute__((visibility("default"))) int kirari_probe_b4_read(unsigned index, const void** data,
                                                                           std::size_t* bytes) {
  const std::lock_guard lock(g_mutex);
  if (!data || !bytes || index >= kSizes.size() || !g_capture.ready || g_capture.seen != 1) {
    std::fprintf(stderr, "capture CUDA B4 : cible(s)=%u instantané=%d\n", g_capture.seen, g_capture.ready);
    return 1;
  }
  const auto* address = g_capture.snapshot;
  for (unsigned i = 0; i < index; ++i) address += kSizes[i];
  // La sonde appelante a drainé le moteur et synchronisé le contexte avant la lecture.
  if (index < 2 && !finite_halves(address, kSizes[index])) return 2;
  *data = address;
  *bytes = kSizes[index];
  return 0;
}

extern "C" __attribute__((visibility("default"))) void kirari_probe_b4_disarm() {
  const std::lock_guard lock(g_mutex);
  g_armed.store(false, std::memory_order_release);
  if (g_capture.stream) static_cast<void>(cudaStreamSynchronize(g_capture.stream));
  if (g_capture.snapshot) static_cast<void>(cudaFreeHost(g_capture.snapshot));
  g_capture = {};
}

extern "C" cudaError_t __wrap___cudaLaunchKernel(cudaKernel_t kernel, dim3 grid, dim3 block, void** args,
                                                 std::size_t shared, cudaStream_t stream) {
  if (g_armed.load(std::memory_order_acquire) && grid.x == 15 && grid.y == 34 && grid.z == 4 &&
      block.x == 128 && block.y == 1 && block.z == 1 && shared == 23760U) {
    const std::lock_guard lock(g_mutex);
    const char* name = nullptr;
    if (g_capture.snapshot && cuKernelGetName(&name, kernel) == CUDA_SUCCESS && name &&
        std::strcmp(name, kSymbol) == 0)
      record_inputs(args, stream);
  }
  return __real___cudaLaunchKernel(kernel, grid, block, args, shared, stream);
}
