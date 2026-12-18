// The analysis of a frame for the grade (gpu/kernel_ops.h, frame_stats_start) in the CUDA backend: the
// frame_stats kernel (io/stats_kernels.h) on the current lane, its counts copied into pinned host memory,
// then turned into measurements by kernels/ref/frame_stats.h once the copy's event has passed; the readback
// never waits.
#include <cstring>
#include <format>
#include <string>
#include <utility>

#include "gpu/nvidia/backend.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/io/stats_kernels.h"
#include "kernels/ref/frame_stats.h"

namespace kirari::gpu::cuda {
namespace {

constexpr std::size_t kCountsBytes = sizeof(kernels::FrameCounts);

}  // namespace

std::expected<std::uint64_t, Refusal> CudaBackend::frame_stats_start(const Tensor& rgb,
                                                                     kernels::FrameTransfer transfer) {
  if ((rgb.type != TensorType::F16 && rgb.type != TensorType::F32) || rgb.handle == 0 ||
      rgb.shape.dims[0] != 1 || rgb.shape.dims[1] != 3 || rgb.shape.dims[2] <= 0 || rgb.shape.dims[3] <= 0) {
    return refuse(RefusalCode::ShapeInvalid,
                  "frame_stats_start : image RGB 1 × 3 × H × W FP16 ou FP32 attendue");
  }
  const std::uint64_t ticket = stats_tickets_ + 1;
  StatsRead& slot = stats_reads_[ticket % stats_reads_.size()];
  std::expected<void, Refusal> ready = bind();
  // The device buffer also holds the kernel's working memory; only the counts come back.
  if (ready) ready = reserve_readback(slot, frame_stats_device_bytes());
  if (ready) ready = order({rgb.handle}, {reinterpret_cast<std::uintptr_t>(slot.device)});
  if (ready) {
    const FrameStatsParams params{
        .rgb = reinterpret_cast<const void*>(rgb.handle + rgb.offset),  // NOLINT(performance-no-int-to-ptr)
        .fp16 = rgb.type == TensorType::F16,
        .width = static_cast<int>(rgb.shape.dims[3]),
        .height = static_cast<int>(rgb.shape.dims[2]),
        .transfer = static_cast<int>(transfer),
        .counts = slot.device,
        .ordered = ordered_reductions_};
    role(Role::Measure).begin(stream_);
    ready = cuda_check(launch_frame_stats(params, stream_), "frame_stats<<<>>>");
    role(Role::Measure).end(stream_);
  }
  if (ready) {
    ready = cuda_check(cudaMemcpyAsync(slot.host, slot.device, kCountsBytes, cudaMemcpyDeviceToHost, stream_),
                       "cudaMemcpyAsync");
  }
  if (ready) ready = cuda_check(cudaEventRecord(slot.done, stream_), "cudaEventRecord");
  if (!ready) return std::unexpected(std::move(ready.error()));
  stats_tickets_ = ticket;
  slot.ticket = ticket;
  return ticket;
}

std::expected<std::optional<kernels::FrameStats>, Refusal> CudaBackend::frame_stats_take(
    std::uint64_t ticket) {
  StatsRead& slot = stats_reads_[ticket % stats_reads_.size()];
  if (ticket == 0 || slot.ticket != ticket || slot.host == nullptr)
    return refuse(RefusalCode::SequenceOrder, std::format("frame_stats_take : ticket {} périmé", ticket));
  // Never a wait: the grade takes a frame's analysis as soon as it is finished.
  const cudaError_t state = cudaEventQuery(slot.done);
  if (state == cudaErrorNotReady) return std::optional<kernels::FrameStats>{};
  if (auto ok = cuda_check(state, "cudaEventQuery"); !ok) return std::unexpected(std::move(ok.error()));
  slot.ticket = 0;
  kernels::FrameCounts counts;
  std::memcpy(&counts, slot.host, sizeof(counts));
  return std::optional(kernels::ref::frame_stats_of(counts));
}

}  // namespace kirari::gpu::cuda
