// Export through the CUDA sink: under CUDA, when the encoder reads CUDA memory (NVENC) and the file has the
// size of the chain's output, the gpu stage writes each frame in dithered NV12 or P010 (KernelOps::write_yuv)
// directly into a frame of the encoder's pool: no Vulkan ring, no libplacebo render, no copy, and the export
// does not depend on the screen.
//
// Each slot of the stage holds an encoder frame. The slot protocol stays the ring's (core/ring.h): the stage
// writes the slot then posts its RingFrame; main waits for the GPU to finish (ready, signalled by the
// backend), takes the slot's frame for writing and puts a new one in its place (take), then returns the slot.
// The slot thus never waits for the encoder: the entrusted frame belongs to it, and goes back to the pool
// when it releases it.
//
// The sink fills the whole picture: at the first frame whose pixel shape is no longer the file's
// (frame_area.h), the export starts again without it (export_run.cpp).
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "app/play/export/export_job.h"
#include "app/play/player/links.h"
#include "chain/run/upscale_stage.h"
#include "core/frame.h"
#include "core/ring.h"
#include "core/types.h"
#include "export/encoder_choice.h"
#include "export/owned_frame.h"
#include "kernels/spec/color.h"

struct AVBufferRef;
struct AVFrame;

namespace kirari::app::play {

// A new encoder frame, or the pool's refusal.
using FrameSource = std::function<std::expected<exporter::OwnedFrame, Refusal>()>;

// The frames of the encoder's CUDA frames context (ExportWriter::cuda_frames(), borrowed).
FrameSource pool_frames(AVBufferRef* frames);

struct ExportSinkSetup {
  FrameSource frames;
  int width = 0;  // the encoded size, that of the chain's output
  int height = 0;
  kernels::Format format = kernels::Format::P010;  // Nv12 or P010: the encoder's layout
  kernels::Matrix matrix = kernels::Matrix::Bt709;
  kernels::Range range = kernels::Range::Limited;
  kernels::Siting siting = kernels::kOutputSiting;
  std::uint32_t slots = 4;
  std::uint32_t generation = 1;
};

// What libplacebo applies at render time and the sink, which writes the ring as is, cannot: the anime HDR
// grade, AV1 grain to put back (without libplacebo, the decoder would keep the grain under the networks, and
// the Grain setting would be ignored), sharpening, the Debanding box (the engine may not deband before
// SPAN: libplacebo then does it at render, as on screen), Anime4K, which restores the lines even when the
// file has the size of the work image, and the black bars of a frame that does not fill the picture.
struct RenderPasses {
  bool graded = false;
  bool anime4k = false;
  bool av1_grain = false;
  bool sharpened = false;
  bool deband = false;
  bool placed = false;  // frames of another pixel shape than the file's (frame_area.h)
};

// What prevents the sink for this export, or nothing: a render pass (RenderPasses), a backend without
// write_yuv, an encoder that does not read CUDA memory, a layout other than P010 or NV12, a stream tagged
// RGB, or an encoded size other than the chain's output (the libplacebo render scales it).
std::optional<std::string> sink_blocker(bool yuv_targets, bool cuda_frames, exporter::Layout layout,
                                        ColorMatrix matrix, ExportSize size, ExportSize chain,
                                        const RenderPasses& passes = {});

// The sink's setting for a stream tagged color, in layout layout (P010 or NV12).
ExportSinkSetup sink_setup(FrameSource frames, ExportSize size, exporter::Layout layout,
                           const ColorInfo& color, std::uint32_t slots);

class ExportSink final : public YuvSlots {
 public:
  // A write promised to the GPU and signalled by none for this long: the GPU is stuck. The time runs from the
  // last signal, never from the start of the wait: a pair of the heaviest chain (GMFSS then SPAN to 4K on a
  // modest card) takes seconds without anything being broken. A lost CUDA context is seen sooner, by the gpu
  // stage (KernelOps::health, DeviceLost), and lose_writes() then skips this wait.
  static constexpr std::int64_t kStallTimeoutUs = 30'000'000;

  // One frame taken per slot. Refusals: FieldOutOfRange (1 to kMaxRingSlots slots), ShapeInvalid (odd size or
  // planes too narrow), FormatUnsupported (neither NV12 nor P010), those of frames.
  static std::expected<std::shared_ptr<ExportSink>, Refusal> open(ExportSinkSetup setup);
  ~ExportSink() override;
  ExportSink(const ExportSink&) = delete;
  ExportSink& operator=(const ExportSink&) = delete;

  // The stage's slots: index, generation and size, neither frame nor semaphore.
  const std::vector<RingSlotDesc>& slots() const { return descs_; }
  // Gpu thread: the slot's frame and its signal.
  gpu::YuvTarget target(std::uint32_t slot, std::uint64_t done_value) const override;
  // The signals, on a page of their own: the backend has the GPU write them.
  std::span<std::byte> fence_block() const override {
    return {reinterpret_cast<std::byte*>(fences_.get()), sizeof(Fences)};
  }

  // Main thread. The frame's write finished on the GPU side.
  bool ready(const RingFrame& frame) const;
  // The slot's finished frame, to entrust to writing (Picture::frame, returned by it), a new one taken in its
  // place: the slot can go back to the stage. Refusals: those of frames, the slot keeping its frame.
  std::expected<exporter::OwnedFrame, Refusal> take(std::uint32_t slot);
  // Sum of the signals received: it grows each time the GPU finishes a write (pump_sink's stall clock).
  std::uint64_t signalled() const;
  // The backend's context is lost: its signals will not come. The destructor does not wait for them, and
  // leaves their frames and signals unreturned (the GPU could still write to them).
  void lose_writes() { lost_.store(true, std::memory_order_relaxed); }

 private:
  static constexpr std::size_t kPage = 4096;
  struct alignas(kPage) Fences {
    std::array<std::atomic<std::uint64_t>, kMaxRingSlots> done{};
  };
  static_assert(sizeof(Fences) % kPage == 0);
  explicit ExportSink(ExportSinkSetup setup);
  std::expected<void, Refusal> check(const AVFrame& frame) const;

  ExportSinkSetup setup_;
  std::vector<RingSlotDesc> descs_;
  std::unique_ptr<Fences> fences_ = std::make_unique<Fences>();
  mutable std::mutex mutex_;
  std::vector<exporter::OwnedFrame> frames_;   // under mutex_: each slot's frame
  mutable std::vector<std::uint64_t> issued_;  // under mutex_: last value promised per slot
  std::atomic<bool> lost_{false};
};

}  // namespace kirari::app::play
