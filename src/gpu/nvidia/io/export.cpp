// Export through the CUDA sink of the CUDA backend (KernelOps::write_yuv, export_kernels.h): the chain's
// output written as NV12 or P010 into the image of NVENC's pool, on the current lane, then the image declared
// finished by a host callback of the stream.
#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda.h>
#include <format>
#include <new>
#include <span>
#include <string>

#include "gpu/nvidia/backend.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/cuda_warn.h"
#include "gpu/nvidia/io/export_kernels.h"
#include "gpu/nvidia/tensor_access.h"
#include "kernels/ref/resample.h"
#include "kernels/spec/color.h"

namespace kirari::gpu::cuda {
namespace {

void* device_pointer(std::uintptr_t address) {
  return reinterpret_cast<void*>(address);  // NOLINT(performance-no-int-to-ptr)
}

// YuvTarget's signal, carried up to the host callback that stores it then frees it.
struct DoneSignal {
  std::atomic<std::uint64_t>* done = nullptr;
  std::uint64_t value = 0;
};

void signal_done(void* opaque) {
  auto* signal = static_cast<DoneSignal*>(opaque);
  signal->done->store(signal->value, std::memory_order_release);
  delete signal;  // NOLINT(cppcoreguidelines-owning-memory): allocated by write_yuv for this callback
}

// A weight table copied to the device: start of each output and weights, in a row. On the lane's stream, in
// the pool: neither cudaMalloc nor cudaMemcpy, which wait for the whole device; the stream is waited for
// before returning, the host tables die on return.
std::expected<void, Refusal> upload(const kernels::ref::Weights& table, int*& start, float*& weights,
                                    cudaStream_t stream) {
  const std::size_t starts = table.start.size() * sizeof(int);
  const std::size_t taps = table.w.size() * sizeof(float);
  if (auto ok =
          cuda_check(cudaMallocAsync(reinterpret_cast<void**>(&start), starts, stream), "cudaMallocAsync");
      !ok)
    return ok;
  if (auto ok =
          cuda_check(cudaMallocAsync(reinterpret_cast<void**>(&weights), taps, stream), "cudaMallocAsync");
      !ok)
    return ok;
  if (auto ok = cuda_check(cudaMemcpyAsync(start, table.start.data(), starts, cudaMemcpyHostToDevice, stream),
                           "cudaMemcpyAsync");
      !ok) {
    return ok;
  }
  if (auto ok = cuda_check(cudaMemcpyAsync(weights, table.w.data(), taps, cudaMemcpyHostToDevice, stream),
                           "cudaMemcpyAsync");
      !ok) {
    return ok;
  }
  return cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
}

}  // namespace

void CudaBackend::release_yuv_tables(bool behind_lanes) {
  // The writes that read these tables may be in flight: in playback, returned behind all lanes
  // (free_after_lanes); at destruction, cudaFree waits for the end of everything the device runs.
  for (void* p : {static_cast<void*>(yuv_.x_start), static_cast<void*>(yuv_.x_weights),
                  static_cast<void*>(yuv_.y_start), static_cast<void*>(yuv_.y_weights), yuv_.rows}) {
    if (p == nullptr) continue;
    if (behind_lanes) {
      free_after_lanes(p);
    } else {
      cuda_warn(cudaFree(p), "cudaFree");
    }
  }
  yuv_ = YuvTables{};
}

std::expected<void, Refusal> CudaBackend::yuv_tables(int width, int height, kernels::Siting siting) {
  if (yuv_.rows != nullptr && yuv_.width == width && yuv_.height == height && yuv_.siting == siting)
    return {};
  release_yuv_tables(true);
  const kernels::ChromaShift shift = kernels::chroma_shift_down(siting);
  const auto wx = kernels::ref::compute_weights(width, width / 2, shift.x, kernels::kChainChromaFilter);
  const auto wy = kernels::ref::compute_weights(height, height / 2, shift.y, kernels::kChainChromaFilter);
  if (!wx || !wy) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("write_yuv: chroma table {}", wx ? wy.error().detail : wx.error().detail));
  }
  if (wx->taps > kMaxYuvTaps || wy->taps > kMaxYuvTaps) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("write_yuv: {} and {} taps, {} at most", wx->taps, wy->taps, kMaxYuvTaps));
  }
  if (auto ok = upload(*wx, yuv_.x_start, yuv_.x_weights, stream_); !ok) return ok;
  if (auto ok = upload(*wy, yuv_.y_start, yuv_.y_weights, stream_); !ok) return ok;
  if (auto ok =
          cuda_check(cudaMallocAsync(&yuv_.rows, yuv_rows_bytes(width, height), stream_), "cudaMallocAsync");
      !ok)
    return ok;
  yuv_.width = width;
  yuv_.height = height;
  yuv_.siting = siting;
  yuv_.x_taps = wx->taps;
  yuv_.y_taps = wy->taps;
  return {};
}

std::expected<void, Refusal> CudaBackend::write_yuv(const Tensor& rgb, const YuvTarget& target) {
  const bool ten_bit = target.format == kernels::Format::P010;
  if (!ten_bit && target.format != kernels::Format::Nv12)
    return refuse(RefusalCode::FormatUnsupported, "write_yuv: NV12 or P010 target expected");
  if (!kernels::valid_frame_dimension(target.width) || !kernels::valid_frame_dimension(target.height)) {
    return refuse(RefusalCode::ShapeInvalid, std::format("write_yuv: target {}x{}, even dimensions expected",
                                                         target.width, target.height));
  }
  if (!rgb_tensor(rgb, target.width, target.height)) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("write_yuv: FP16 tensor 1×3×{}×{} expected", target.height, target.width));
  }
  if (target.luma == 0 || target.chroma == 0 || target.done == nullptr)
    return refuse(RefusalCode::FieldOutOfRange, "write_yuv: target planes or signal missing");
  // Two samples per write: addresses and strides aligned on their pair.
  const std::size_t pair = ten_bit ? 4 : 2;
  const std::size_t row = static_cast<std::size_t>(target.width) * pair / 2;
  if (target.luma_pitch < row || target.chroma_pitch < row || target.luma % pair != 0 ||
      target.chroma % pair != 0 || target.luma_pitch % pair != 0 || target.chroma_pitch % pair != 0) {
    return refuse(RefusalCode::ShapeInvalid, "write_yuv: target planes too narrow or misaligned");
  }
  if (auto ok = bind(); !ok) return ok;
  if (auto ok = yuv_tables(target.width, target.height, target.siting); !ok) return ok;
  // The reduced rows are shared by all writes: only one at a time, all lanes.
  if (auto ok = order({rgb.handle}, {reinterpret_cast<std::uintptr_t>(&yuv_)}); !ok) return ok;

  const kernels::Coefficients k = kernels::coefficients(target.matrix);
  const kernels::YuvScale scale = kernels::yuv_scale(target.format, target.range);
  const kernels::Quantizer q = kernels::quantizer(target.format);
  const YuvWriteParams params{.rgb = tensor_address(rgb),
                              .width = target.width,
                              .height = target.height,
                              .luma = device_pointer(target.luma),
                              .chroma = device_pointer(target.chroma),
                              .luma_pitch = target.luma_pitch,
                              .chroma_pitch = target.chroma_pitch,
                              .ten_bit = ten_bit,
                              .dither = target.dither == kernels::Dither::Bayer8,
                              .kr = k.kr,
                              .kb = k.kb,
                              .yoff = scale.yoff,
                              .yscale = scale.yscale,
                              .coff = scale.coff,
                              .cscale = scale.cscale,
                              .qdiv = q.qdiv,
                              .qmax = q.qmax,
                              .x_start = yuv_.x_start,
                              .x_weights = yuv_.x_weights,
                              .x_taps = yuv_.x_taps,
                              .y_start = yuv_.y_start,
                              .y_weights = yuv_.y_weights,
                              .y_taps = yuv_.y_taps,
                              .rows = static_cast<float2*>(yuv_.rows)};
  GpuTiming& timing = stage("export YUV write");
  timing.begin(stream_);
  if (auto ok = cuda_check(launch_write_yuv(params, stream_), "write_yuv<<<>>>"); !ok) return ok;
  timing.end(stream_);
  // The signal written by the GPU behind the kernels (memory barrier included): neither host callback nor
  // driver thread to wake up, and a lost context does not leave a callback pending.
  if (const std::uintptr_t device = mapped_fence(target.done); device != 0) {
    const CUresult r =
        cuStreamWriteValue64(stream_, static_cast<CUdeviceptr>(device),
                             static_cast<cuuint64_t>(target.done_value), CU_STREAM_WRITE_VALUE_DEFAULT);
    if (r == CUDA_SUCCESS) {
      // WDDM: the launch batch leaves at once, signal included; otherwise it would wait for the next call
      // that forces the submission, one frame later.
      push_launches();
      return {};
    }
    // Refused: the host callback, as without a registered block.
  }
  auto* signal = new (std::nothrow) DoneSignal{.done = target.done, .value = target.done_value};
  if (signal == nullptr) return refuse(RefusalCode::GpuMemoryExhausted, "write_yuv: signal: memory");
  if (auto ok = cuda_check(cudaLaunchHostFunc(stream_, signal_done, signal), "cudaLaunchHostFunc"); !ok) {
    delete signal;  // NOLINT(cppcoreguidelines-owning-memory): the callback will not come
    return ok;
  }
  push_launches();  // WDDM: the callback leaves with this batch, not with the next frame
  return {};
}

std::uintptr_t CudaBackend::mapped_fence(const void* done) const {
  const auto* at = static_cast<const std::byte*>(done);
  for (const MappedFences& block : mapped_fences_) {
    if (at >= block.host && at + sizeof(std::uint64_t) <= block.host + block.bytes)
      return block.device + static_cast<std::uintptr_t>(at - block.host);
  }
  return 0;
}

bool CudaBackend::map_fences(std::span<std::byte> block) {
  if (block.empty() || !bind()) return false;
  if (mapped_fence(block.data()) != 0) return true;
  if (cudaHostRegister(block.data(), block.size(), cudaHostRegisterMapped | cudaHostRegisterPortable) !=
      cudaSuccess) {
    static_cast<void>(clear_error());
    return false;
  }
  void* device = nullptr;
  const auto give_up = [&] {
    static_cast<void>(clear_error());
    cuda_warn(cudaHostUnregister(block.data()), "cudaHostUnregister");
    return false;
  };
  if (cudaHostGetDevicePointer(&device, block.data(), 0) != cudaSuccess) return give_up();
  // A trial: rewrite the value already there. A device or a driver without 64-bit stream memory operations
  // refuses it, the backend then keeps the host callback.
  std::uint64_t current = 0;
  std::memcpy(&current, block.data(), sizeof(current));
  if (cuStreamWriteValue64(stream_, static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(device)),
                           current, CU_STREAM_WRITE_VALUE_DEFAULT) != CUDA_SUCCESS ||
      cudaStreamSynchronize(stream_) != cudaSuccess) {
    return give_up();
  }
  mapped_fences_.push_back(
      {.host = block.data(), .bytes = block.size(), .device = reinterpret_cast<std::uintptr_t>(device)});
  return true;
}

void CudaBackend::unmap_fences(std::span<std::byte> block) {
  const auto it =
      std::ranges::find_if(mapped_fences_, [&](const MappedFences& m) { return m.host == block.data(); });
  if (it == mapped_fences_.end()) return;
  if (bind()) {
    // The signal writes still in flight target this block: waited for on each lane.
    for (cudaStream_t stream : streams_) {
      if (stream != nullptr) cuda_warn(cudaStreamSynchronize(stream), "cudaStreamSynchronize (signals)");
    }
  }
  cuda_warn(cudaHostUnregister(it->host), "cudaHostUnregister");
  mapped_fences_.erase(it);
}

std::expected<void, Refusal> CudaBackend::health() {
  if (auto ok = bind(); !ok) return ok;
  // The lanes, and the uploads of software decoding, whose copy fails outside any lane.
  std::array<cudaStream_t, kLanes + 1> queues{};
  std::ranges::copy(streams_, queues.begin());
  if (uploads_) queues.back() = uploads_->transfer();
  for (cudaStream_t stream : queues) {
    if (stream == nullptr) continue;
    const cudaError_t state = cudaStreamQuery(stream);
    if (state == cudaSuccess || state == cudaErrorNotReady) continue;
    if (sticky(state)) return std::unexpected(cuda_refusal(state, "device state (cudaStreamQuery)"));
    // A past call error is cleared; one that survives its read is a lost context.
    if (const cudaError_t kept = clear_error(); kept != cudaSuccess)
      return std::unexpected(lost_refusal(kept, "device state (cudaStreamQuery)"));
  }
  return {};
}

}  // namespace kirari::gpu::cuda
