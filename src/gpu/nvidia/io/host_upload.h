// Ingestion of frames decoded into host memory under CUDA: software decoding takes over from NVDEC for what
// it does not decode (10-bit H.264 of fansubs, 4:4:4 H.264, VP9 profiles 1 and 3, and any 4:2:2 or 4:4:4
// track, which the chain keeps whole). The planes are copied into a pinned host buffer, uploaded to the
// device on a transfer queue, then read by the usual ingestion kernel (slice_kernels.h).
//
// kDepth uploads in turn: the copy of the next frame goes on while the chain processes the previous one. The
// host only waits for an upload if it is kDepth frames ahead of the copy, and the transfer queue only
// overwrites a device buffer after the ingestion that used it has read it.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <expected>
#include <optional>
#include <vector>

#include "core/frame.h"
#include "core/types.h"

namespace kirari::gpu::cuda {

class GpuTiming;

class HostUploads {
 public:
  static constexpr std::size_t kDepth = 3;
  // Row pitch of the uploaded planes: a multiple of kPitchAlign bytes.
  static constexpr std::size_t kPitchAlign = 256;

  // The planes of a frame in a format the ingestion can read: NV12, P010, P016 (interleaved chroma, two
  // planes), 8- and 10-bit planar YUV 4:2:0, or 16-bit 4:2:2 and 4:4:4 (three planes).
  struct Layout {
    int planes = 0;
    std::array<std::size_t, 3> row_bytes{};
    std::array<std::size_t, 3> rows{};
  };
  static std::optional<Layout> layout(PixelFormat format, int width, int height);

  // The planes on the device: luma, chroma (interleaved CbCr, or Cb alone), Cr alone or null.
  struct Planes {
    const void* luma = nullptr;
    const void* chroma = nullptr;
    const void* chroma_v = nullptr;
    std::size_t luma_pitch = 0;
    std::size_t chroma_pitch = 0;
  };

  HostUploads() = default;
  ~HostUploads();
  HostUploads(const HostUploads&) = delete;
  HostUploads& operator=(const HostUploads&) = delete;

  // Uploads the planes of frame (host memory, in layout's format); consumer waits for the end of the upload
  // before what is queued there next. The pixels can be given back to the decoder on return. The same source
  // as the previous upload (rgb_ then small_ ingesting it one after the other) reuses its planes on the
  // device: no extra host copy or upload. Refusal: ShapeInvalid (plane too short or row pitch too small),
  // VendorCallFailed.
  std::expected<Planes, Refusal> upload(const DecodedFrame& frame, const Layout& layout,
                                        cudaStream_t consumer, GpuTiming& timing);
  // After the read of the planes queued on consumer: their device buffer is reused when it is finished.
  std::expected<void, Refusal> consumed(cudaStream_t consumer);
  // The queue of the uploads, for the device state (CudaBackend::health); nullptr before the first one.
  cudaStream_t transfer() const { return transfer_; }

 private:
  struct Slot {
    std::byte* host = nullptr;  // pinned, write-combined: the host reads nothing back from it
    void* device = nullptr;
    std::size_t bytes = 0;         // of both buffers once both are allocated
    std::size_t host_bytes = 0;    // of host alone, kept after a refused device allocation
    cudaEvent_t copied = nullptr;  // the upload finished: host is rewritten
    cudaEvent_t read = nullptr;    // the ingestion finished: device is rewritten
    bool used = false;
  };
  std::expected<void, Refusal> reserve(Slot& slot, std::size_t bytes);
  std::expected<Planes, Refusal> reuse(cudaStream_t consumer);

  cudaStream_t transfer_ = nullptr;
  std::array<Slot, kDepth> slots_{};
  std::size_t next_ = 0;
  Slot* pending_ = nullptr;  // the upload whose read is still to be marked
  // The uploaded frame: its identity (the pool recycles addresses, the SourceId values restart after a seek).
  struct Source {
    SourceId id;
    std::uint32_t epoch = 0;
    const FrameData* data = nullptr;
    friend bool operator==(const Source&, const Source&) = default;
  };
  // The last upload: its source, its planes, the queue that read it last (reuse).
  struct Last {
    Source source;
    Layout layout;
    Slot* slot = nullptr;
    Planes planes;
    cudaStream_t reader = nullptr;
  };
  std::optional<Last> last_;
  bool reusable(const Source& source, const Layout& layout) const;
  // The pinned buffers replaced by a larger one, given back at destruction (cudaFreeHost synchronizes the
  // device).
  std::vector<std::byte*> outgrown_;
};

}  // namespace kirari::gpu::cuda
