#include "gpu/nvidia/io/host_upload.h"

#include <cstring>
#include <format>

#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/sched/gpu_timing.h"

namespace kirari::gpu::cuda {
namespace {

std::size_t pitch_of(std::size_t row_bytes) {
  return (row_bytes + HostUploads::kPitchAlign - 1) / HostUploads::kPitchAlign * HostUploads::kPitchAlign;
}

}  // namespace

std::optional<HostUploads::Layout> HostUploads::layout(PixelFormat format, int width, int height) {
  if (width < 1 || height < 1) return std::nullopt;
  const auto w = static_cast<std::size_t>(width);
  const auto h = static_cast<std::size_t>(height);
  const std::size_t cw = (w + 1) / 2;
  const std::size_t ch = (h + 1) / 2;
  switch (format) {
    case PixelFormat::Nv12:
      return Layout{.planes = 2, .row_bytes = {w, 2 * cw, 0}, .rows = {h, ch, 0}};
    case PixelFormat::P010:
    case PixelFormat::P016:
      return Layout{.planes = 2, .row_bytes = {2 * w, 4 * cw, 0}, .rows = {h, ch, 0}};
    case PixelFormat::Yuv420p:
      return Layout{.planes = 3, .row_bytes = {w, cw, cw}, .rows = {h, ch, ch}};
    case PixelFormat::Yuv420p10:
      return Layout{.planes = 3, .row_bytes = {2 * w, 2 * cw, 2 * cw}, .rows = {h, ch, ch}};
    case PixelFormat::Yuv422p16:
      return Layout{.planes = 3, .row_bytes = {2 * w, 2 * cw, 2 * cw}, .rows = {h, h, h}};
    case PixelFormat::Yuv444p16:
      return Layout{.planes = 3, .row_bytes = {2 * w, 2 * w, 2 * w}, .rows = {h, h, h}};
    default:
      return std::nullopt;
  }
}

HostUploads::~HostUploads() {
  if (transfer_ != nullptr) cudaStreamSynchronize(transfer_);
  for (const Slot& slot : slots_) {
    if (slot.read != nullptr) {
      cudaEventSynchronize(slot.read);  // the ingestion that still reads device
      cudaEventDestroy(slot.read);
    }
    if (slot.copied != nullptr) cudaEventDestroy(slot.copied);
    if (slot.device != nullptr) cudaFree(slot.device);
    if (slot.host != nullptr) cudaFreeHost(slot.host);
  }
  for (std::byte* host : outgrown_) cudaFreeHost(host);
  if (transfer_ != nullptr) cudaStreamDestroy(transfer_);
}

std::expected<void, Refusal> HostUploads::reserve(Slot& slot, std::size_t bytes) {
  // Each event on its own: one refused creation is retried at the next frame, never left null for the
  // session.
  for (cudaEvent_t* event : {&slot.copied, &slot.read}) {
    if (*event != nullptr) continue;
    if (auto ok = cuda_check(cudaEventCreateWithFlags(event, cudaEventDisableTiming), "cudaEventCreate");
        !ok) {
      *event = nullptr;
      return ok;
    }
  }
  if (bytes <= slot.bytes) return {};
  // Larger image: cudaFree and cudaFreeHost would synchronize the whole device in the middle of playback. The
  // old device buffer goes back to the pool behind the read that may still read it, on the upload stream; the
  // old pinned buffer (the upload that read it is finished, upload waited for it) stays until destruction:
  // there is only one per enlargement, rare (source size change).
  if (slot.device != nullptr) {
    if (slot.used) {
      if (auto ok = cuda_check(cudaStreamWaitEvent(transfer_, slot.read, 0), "cudaStreamWaitEvent"); !ok)
        return ok;
    }
    if (auto ok = cuda_check(cudaFreeAsync(slot.device, transfer_), "cudaFreeAsync"); !ok) return ok;
  }
  slot.device = nullptr;
  slot.bytes = 0;
  // A pinned buffer left by a refused device allocation is large enough already: kept, so that each retry
  // does not set aside one more frame of pinned memory until destruction.
  if (slot.host != nullptr && slot.host_bytes < bytes) {
    outgrown_.push_back(slot.host);
    slot.host = nullptr;
    slot.host_bytes = 0;
  }
  if (slot.host == nullptr) {
    void* host = nullptr;
    if (auto ok = cuda_check(cudaHostAlloc(&host, bytes, cudaHostAllocWriteCombined), "cudaHostAlloc"); !ok)
      return ok;
    slot.host = static_cast<std::byte*>(host);
    slot.host_bytes = bytes;
  }
  if (auto ok = cuda_check(cudaMallocAsync(&slot.device, bytes, transfer_), "cudaMallocAsync"); !ok)
    return ok;
  slot.bytes = bytes;
  return {};
}

bool HostUploads::reusable(const Source& source, const Layout& layout) const {
  return last_ && pending_ == nullptr && last_->source == source && last_->layout.planes == layout.planes &&
         last_->layout.row_bytes == layout.row_bytes && last_->layout.rows == layout.rows;
}

std::expected<HostUploads::Planes, Refusal> HostUploads::reuse(cudaStream_t consumer) {
  if (!last_) return refuse(RefusalCode::VendorCallFailed, "upload resumed without a previous upload");
  Last& last = *last_;
  Slot& slot = *last.slot;
  // The upload first; then, on another stream, the previous read: the read event that consumed() will set
  // again on this stream then covers both reads, and the upload stream only overwrites the buffer after them.
  if (auto ok = cuda_check(cudaStreamWaitEvent(consumer, slot.copied, 0), "cudaStreamWaitEvent"); !ok)
    return std::unexpected(ok.error());
  if (last.reader != nullptr && last.reader != consumer) {
    if (auto ok = cuda_check(cudaStreamWaitEvent(consumer, slot.read, 0), "cudaStreamWaitEvent"); !ok)
      return std::unexpected(ok.error());
  }
  pending_ = &slot;
  last.reader = consumer;
  return last.planes;
}

std::expected<HostUploads::Planes, Refusal> HostUploads::upload(const DecodedFrame& frame,
                                                                const Layout& layout, cudaStream_t consumer,
                                                                GpuTiming& timing) {
  const FrameData& data = *frame.data;
  const Source identity{.id = frame.id, .epoch = frame.epoch, .data = frame.data.get()};
  // Only the most recent upload is taken back: with kDepth uploads in turn, its buffer is not rewritten
  // before two other uploads. Its previous read is already marked (consumed follows each ingestion).
  if (reusable(identity, layout)) return reuse(consumer);
  last_.reset();
  if (layout.planes < 2 || layout.planes > 3 || data.plane_count() < layout.planes) {
    return std::unexpected(
        Refusal{RefusalCode::ShapeInvalid,
                std::format("host ingestion: {} planes for {} expected", data.plane_count(), layout.planes)});
  }
  std::array<std::size_t, 3> pitch{};
  std::array<std::size_t, 3> offset{};
  std::size_t bytes = 0;
  for (int p = 0; p < layout.planes; ++p) {
    const auto i = static_cast<std::size_t>(p);
    const std::span<const std::byte> plane = data.host_plane(p);
    const std::size_t stride = data.host_stride(p);
    if (stride < layout.row_bytes[i] || plane.size() < (layout.rows[i] - 1) * stride + layout.row_bytes[i]) {
      return std::unexpected(
          Refusal{RefusalCode::ShapeInvalid, std::format("host ingestion: plane {} too short", p)});
    }
    pitch[i] = pitch_of(layout.row_bytes[i]);
    offset[i] = bytes;
    bytes += pitch[i] * layout.rows[i];
  }
  if (transfer_ == nullptr) {
    if (auto ok =
            cuda_check(cudaStreamCreateWithFlags(&transfer_, cudaStreamNonBlocking), "cudaStreamCreate");
        !ok)
      return std::unexpected(ok.error());
  }
  Slot& slot = slots_[next_];
  next_ = (next_ + 1) % kDepth;
  if (slot.used) {
    // The upload from kDepth frames ago may still be reading the pinned buffer.
    if (auto ok = cuda_check(cudaEventSynchronize(slot.copied), "cudaEventSynchronize"); !ok)
      return std::unexpected(ok.error());
  }
  if (auto ok = reserve(slot, bytes); !ok) return std::unexpected(ok.error());
  for (int p = 0; p < layout.planes; ++p) {
    const auto i = static_cast<std::size_t>(p);
    const std::byte* source = data.host_plane(p).data();
    const std::size_t stride = data.host_stride(p);
    std::byte* target = slot.host + offset[i];
    if (stride == pitch[i]) {
      std::memcpy(target, source, (layout.rows[i] - 1) * stride + layout.row_bytes[i]);
      continue;
    }
    for (std::size_t y = 0; y < layout.rows[i]; ++y)
      std::memcpy(target + y * pitch[i], source + y * stride, layout.row_bytes[i]);
  }
  // The device buffer is rewritten after the read of the previous ingestion that used it.
  if (slot.used) {
    if (auto ok = cuda_check(cudaStreamWaitEvent(transfer_, slot.read, 0), "cudaStreamWaitEvent"); !ok)
      return std::unexpected(ok.error());
  }
  timing.begin(transfer_);
  if (auto ok = cuda_check(cudaMemcpyAsync(slot.device, slot.host, bytes, cudaMemcpyHostToDevice, transfer_),
                           "cudaMemcpyAsync");
      !ok)
    return std::unexpected(ok.error());
  timing.end(transfer_);
  if (auto ok = cuda_check(cudaEventRecord(slot.copied, transfer_), "cudaEventRecord"); !ok)
    return std::unexpected(ok.error());
  slot.used = true;
  if (auto ok = cuda_check(cudaStreamWaitEvent(consumer, slot.copied, 0), "cudaStreamWaitEvent"); !ok)
    return std::unexpected(ok.error());
  pending_ = &slot;
  const auto* device = static_cast<const std::byte*>(slot.device);
  const Planes planes{.luma = device + offset[0],
                      .chroma = device + offset[1],
                      .chroma_v = layout.planes == 3 ? device + offset[2] : nullptr,
                      .luma_pitch = pitch[0],
                      .chroma_pitch = pitch[1]};
  last_ = Last{.source = identity, .layout = layout, .slot = &slot, .planes = planes, .reader = consumer};
  return planes;
}

std::expected<void, Refusal> HostUploads::consumed(cudaStream_t consumer) {
  if (pending_ == nullptr) return {};
  const Slot& slot = *pending_;
  pending_ = nullptr;
  return cuda_check(cudaEventRecord(slot.read, consumer), "cudaEventRecord");
}

}  // namespace kirari::gpu::cuda
